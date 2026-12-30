"""Opt-in single-precision evolution with double-precision CCS readouts."""

import autoray as ar
import numpy as np
import pytest

from pepsy.backends import backend_numpy, build_backend
from pepsy.operators import ClusterLattice
from pepsy.optimizers import CoherentCoreSimulator
from pepsy.optimizers.ccs import _batch_schedule

SCHEDULE = [(0, 1.2, 0.31), (0.1, 0.8, 0.7), (0.2, 0.2, 0.9)]
OPTIONS = dict(
    lattice=ClusterLattice(6, tuple((i, (i + 1) % 6) for i in range(6))),
    core_size=3,
    regions=[(0, 1, 2), (1, 2, 3), (2, 3, 4), (3, 4, 5)],
    hamiltonian=[0.56, -0.46, 0.95, -0.75, 0.68, -0.62],
)


@pytest.fixture(
    params=[
        "numpy",
        pytest.param("cpu", marks=pytest.mark.optional),
        pytest.param("cuda", marks=pytest.mark.optional),
    ]
)
def backend(request):
    if request.param == "numpy":
        return backend_numpy(dtype=np.complex64)
    torch = pytest.importorskip("torch")
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("No CUDA")
    return build_backend(request.param, torch.complex64, set_default=False)


def _compare(actual, reference, atol):
    assert actual.matrices.keys() == reference.matrices.keys()
    assert actual.failures.keys() == reference.failures.keys()
    for a, b in [(actual.z, reference.z)] + [
        (v, reference.matrices[k]) for k, v in actual.matrices.items()
    ]:
        assert ar.get_dtype_name(a) == "float64"
        np.testing.assert_allclose(ar.to_numpy(a), b, rtol=0, atol=atol)


@pytest.mark.parametrize("spin_flip", [False, True])
def test_size_threshold_applies_to_physical_qubits_and_retains_readout_precision(
    backend, spin_flip, monkeypatch
):
    opts = dict(**OPTIONS, bath="conditional", spin_flip_symmetry=spin_flip)
    ref = CoherentCoreSimulator(**opts, to_backend=backend_numpy(np.complex128))
    sim = CoherentCoreSimulator(
        **opts,
        to_backend=backend,
        precision="mixed",
        mixed_precision_min_size=3,
    )
    assert sim.precision == "mixed"
    assert sim.statevector_bytes * 2 == ref.statevector_bytes
    plan = sim.execution_plan(readouts=3)
    assert plan["propagation_dtypes"] == {2: "complex128", 3: "complex64"}
    assert plan["readout_dtype"] == "float64"
    # Use the same backend for memory accounting. Torch and SciPy have
    # different ground-state solver workspaces.
    double = CoherentCoreSimulator(
        **opts, to_backend=backend, precision="mixed", mixed_precision_min_size=4
    ).execution_plan(readouts=3)
    assert set(double["propagation_dtypes"].values()) == {"complex128"}
    assert plan["estimated_peak_bytes"] < double["estimated_peak_bytes"]
    seen = {}
    original = _batch_schedule._transverse

    def check(state, angles, phase, *args, **kwargs):
        q = angles.shape[1]
        assert state.shape[1] == 1 << (q - int(spin_flip))
        seen[q] = ar.get_dtype_name(state)
        assert ar.get_dtype_name(angles) == ar.get_dtype_name(state.real)
        if phase is not None:
            assert ar.get_dtype_name(phase) == ar.get_dtype_name(angles)
        result = original(state, angles, phase, *args, **kwargs)
        assert result.dtype == state.dtype
        return result

    steps = [0, 4, 10]
    expected = ref.run_trajectory(SCHEDULE, 0.02, read_steps=steps)
    monkeypatch.setattr(_batch_schedule, "_transverse", check)
    data = sim.run_trajectory(SCHEDULE, 0.02, read_steps=steps)
    assert seen == plan["propagation_dtypes"]
    for i in steps:
        _compare(data[i], expected[i], 2e-12 if i == 0 else 8e-6)
        assert data[i].info["max_norm_error"] < 5e-6
        assert data[i].info["execution_plan"]["propagation_dtypes"] == seen


@pytest.mark.parametrize("bath", ["mean-field", "self-consistent", "conditional"])
@pytest.mark.parametrize("batch_size", [1, 8])
def test_mixed_tilted_spins_and_fields_match_double_precision(backend, bath, batch_size):
    x = np.linspace(0.47, 0.95, 6)
    kets = np.stack([np.cos(x), np.sin(x) * 1j], axis=1)
    opts = dict(**OPTIONS, initial_state=kets, bath=bath)
    reference = CoherentCoreSimulator(**opts, to_backend=backend_numpy(np.complex128))
    sim = CoherentCoreSimulator(
        **opts, precision="mixed", batch_size=batch_size, cuda_fusion=False, to_backend=backend
    )
    assert not sim.spin_flip_symmetry
    _compare(sim.run(SCHEDULE, 0.02), reference.run(SCHEDULE, 0.02), 1e-5)


def test_mixed_ordered_three_neighbor_bath():
    opts = dict(
        lattice=ClusterLattice(4, ((0, 3), (1, 3), (2, 3), (0, 1))),
        core_size=3,
        regions=[(0, 1, 2), (3,)],
        bath="conditional",
        hamiltonian=[0.13, -0.86, 0.55, -0.32],
    )
    sim = CoherentCoreSimulator(**opts, precision="mixed")
    ref = CoherentCoreSimulator(**opts, spin_flip_symmetry=False)
    assert sim.execution_plan()["ordered_regions"] == 1
    _compare(sim.run(SCHEDULE, 0.02), ref.run(SCHEDULE, 0.02), 1e-5)


@pytest.mark.optional
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_mixed_even_sector_autograd_survives_casts(device):
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("No CUDA")
    convert = build_backend(device, torch.complex128, set_default=False)

    def run(precision):
        values = torch.tensor(
            OPTIONS["hamiltonian"], dtype=torch.float64, device=device, requires_grad=True
        )
        sim = CoherentCoreSimulator(
            **(OPTIONS | dict(hamiltonian=values)),
            precision=precision,
            bath="conditional",
            to_backend=convert,
        )
        result = sim.run(SCHEDULE, 0.02)
        assert result.info["execution_plan"]["fused_layers"] == 0
        assert result.z_sq.device.type == device
        return torch.autograd.grad(result.z_sq, values)[0]

    expected = run("native")
    assert expected.norm() > 0.01
    torch.testing.assert_close(run("mixed"), expected, rtol=3e-5, atol=1e-6)


@pytest.mark.parametrize(
    "settings",
    [
        dict(precision="single"),
        dict(precision="mixed", mixed_precision_min_size=0),
        dict(mixed_precision_min_size=2),
        dict(mixed_precision_min_size=True),
        dict(spin_flip_symmetry=1),
        dict(spin_flip_symmetry="yes"),
    ],
)
def test_invalid_precision_or_symmetry_options(settings):
    with pytest.raises(ValueError):
        CoherentCoreSimulator(**OPTIONS, **settings)


def test_mixed_precision_is_specific_to_schedules():
    with pytest.raises(ValueError, match="Ising schedule"):
        CoherentCoreSimulator("plus", lattice=OPTIONS["lattice"], core_size=2, precision="mixed")


@pytest.mark.parametrize("batch_size", [1, 4])
def test_no_rounding_if_only_diagonal_gates_follow_preparation(batch_size):
    tilted = np.array([[np.cos(0.412), np.sin(0.412)]] * 6)
    sim = CoherentCoreSimulator(tilted, **OPTIONS, precision="mixed", batch_size=batch_size)
    trajectory = sim.run_trajectory([(0, 0, 1), (0.1, 0, 2)], 0.02, read_steps=[0, 5])
    np.testing.assert_array_equal(trajectory[0].z, trajectory[5].z)
    np.testing.assert_array_equal(
        trajectory[0].matrices["linear"], trajectory[5].matrices["linear"]
    )


def test_large_numpy_complement_and_memory_budget():
    # This size also exercises NumPy's optional compiled pair updates.
    opts = dict(
        lattice=ClusterLattice(11, tuple((i, i + 1) for i in range(10))),
        hamiltonian=np.linspace(-0.71, 0.84, 10),
        core_size=10,
        bath="conditional",
    )
    full = CoherentCoreSimulator(**opts, spin_flip_symmetry=False, batch_size=1)
    sim = CoherentCoreSimulator(**opts, batch_size=2)
    _compare(sim.run(SCHEDULE, 0.02), full.run(SCHEDULE, 0.02), 1e-12)
    mixed = CoherentCoreSimulator(**opts, precision="mixed", batch_size=1)
    assert mixed.statevector_bytes * 4 == full.statevector_bytes
    limit = mixed.execution_plan(schedule_steps=10)["estimated_peak_bytes"]
    mixed.memory_budget = limit
    full.memory_budget = limit
    with pytest.raises(MemoryError):
        full.execution_plan()
    _compare(mixed.run(SCHEDULE, 0.02), sim.run(SCHEDULE, 0.02), 1e-5)
