"""Placement, precision and exact-batch contracts for coherent cores."""

import autoray as ar
import numpy as np
import pytest

from pepsy.backends import (
    backend_numpy,
    build_backend,
    get_default_array_backend,
    set_default_array_backend,
)
from pepsy.operators import ClusterLattice, rx, rzz
from pepsy.optimizers import CoherentCoreSimulator, MpsOptimizer
from pepsy.tensors import ps_to_mps


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    torch = pytest.importorskip("torch")
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return request.param


@pytest.mark.parametrize("bath", ["isolated", "mean-field", "self-consistent", "conditional"])
def test_numpy_complex64_keeps_precision_through_schedule_and_replay(bath):
    initial = np.array([[0.6, 0.8], [0.8j, 0.6], [0.6, -0.8]], np.complex64)
    args = dict(core_size=2, bath=bath, reconstruction="linear")
    model = CoherentCoreSimulator(initial, hamiltonian=-1, **args)
    schedule = [(0, 0.7, 0.21), (0.2, 0.3, 1.0)]
    result = model.run(schedule, 0.1)
    assert model.backend_dtype == "complex64"
    assert model.statevector_bytes == 4 * 8
    assert result.z.dtype == np.float32
    assert all(m.dtype == np.float32 for m in result.matrices.values())
    if bath != "conditional":
        sim = CoherentCoreSimulator(initial, model.ising_gates(schedule, 0.1), **args)
        out = sim.run()
        assert all(v.dtype == np.complex64 for v in sim.state.values())
        assert all(m.dtype == np.float32 for m in out.matrices.values())
        np.testing.assert_allclose(out.correlation_matrix, result.correlation_matrix, atol=3e-6)


@pytest.mark.optional
@pytest.mark.parametrize("precision", ["complex64", "complex128"])
def test_full_core_uses_same_dense_backend_as_mps(device, precision):
    torch = pytest.importorskip("torch")
    dtype = getattr(torch, precision)
    backend = build_backend(device, dtype, set_default=False)
    psi = ps_to_mps(5, theta=0.37)
    psi.apply_to_arrays(backend)
    original = psi.to_dense().clone()
    gates = [("ry", 0.61, 4), ("CNOT", 4, 0), ("rzz", 0.74, 1, 4), ("rx", 0.38, 1)]
    sim = CoherentCoreSimulator(psi, gates, core_size=5, to_backend=backend)
    reference = MpsOptimizer(psi, gates, chi=1, mode="exact-batch", to_backend=backend)
    assert sim.backend_info() == reference.backend_info()
    assert sim.statevector_bytes == 32 * original.element_size()
    for _ in range(2):
        reference.run()
        result = sim.run()
        torch.testing.assert_close(sim.state[tuple(range(5))], reference.to_dense().ravel())
        assert result.z.device == original.device and result.z.dtype == original.real.dtype
        assert result.z_sq.device == result.z_mag.device == original.device
        assert all(v.device == original.device for v in result.matrices.values())
        assert all(g.dtype == dtype and g.device == original.device for g, _ in sim.gate_stream)
    torch.testing.assert_close(psi.to_dense(), original)
    snapshot = sim.state[tuple(range(5))]
    snapshot.zero_()
    assert sim.measure().info["max_norm_error"] < 1e-5


@pytest.mark.optional
def test_default_converter_state_inference_and_transactional_gate_checks(device):
    torch = pytest.importorskip("torch")
    graph = ClusterLattice(2, ((0, 1),))
    previous = get_default_array_backend()
    try:
        convert = build_backend(device, torch.complex128)
        sim = CoherentCoreSimulator("plus", [("X", 1)], lattice=graph, core_size=2)
        assert sim.backend == "torch" and sim.backend_device.startswith(device)
        host = CoherentCoreSimulator(
            "plus", lattice=graph, core_size=2, to_backend=backend_numpy(np.complex128)
        )
        assert host.backend == "numpy"
    finally:
        set_default_array_backend(previous)
    kets = np.array([[0.8, 0.6]] * 2, dtype=np.complex64)
    assert (
        CoherentCoreSimulator(kets, core_size=2, to_backend=convert).backend_dtype == "complex128"
    )
    inferred = CoherentCoreSimulator(
        convert(kets.astype(complex) / np.linalg.norm(kets[0].astype(complex))), core_size=2
    )
    assert inferred.backend_info() == sim.backend_info()
    gate = sim.to_backend(rx(0.6))
    sim.add_gates([(gate, 1)])
    gate.zero_()
    sim.gate_stream[0][0].zero_()
    assert sim.run().info["gates"] == 2
    for bad in (np.eye(2), torch.eye(2, device=device, dtype=torch.complex64)):
        with pytest.raises(TypeError, match="backend"):
            sim.set_gates([(bad, 0)])
    if device == "cuda":
        with pytest.raises(TypeError, match="backend"):
            sim.add_gates([(torch.eye(2, dtype=torch.complex128), 0)])
    with pytest.raises(TypeError, match="backend"):
        host.set_gates([("rx", torch.tensor(0.2, device=device, requires_grad=True), 0)])
    assert len(sim.gate_stream) == 2
    assert sim.run().info["gates"] == 4


@pytest.mark.optional
@pytest.mark.parametrize("bath", ["isolated", "conditional", "mean-field", "self-consistent"])
def test_native_anneal_ground_state_and_shared_bath(device, bath):
    torch = pytest.importorskip("torch")
    converter = build_backend(device, torch.complex128, set_default=False)
    # A shared neighbor with three core bonds makes flip angles state dependent.
    opts = dict(
        lattice=ClusterLattice(4, ((0, 1), (1, 2), (2, 0), (3, 0), (3, 1), (3, 2))),
        core_size=3,
        regions=[(0, 1, 2), (3,)],
        hamiltonian=[1, -0.85, 0.21, 0.41, 0.13, -0.7],
        bath=bath,
        diagnostics=True,
    )
    schedule = [(0, 0.12, 1.3), (0.2, 0.7, 0.31)]
    expected = CoherentCoreSimulator(**opts).run(schedule, 0.04)
    native = CoherentCoreSimulator(**opts, to_backend=converter).run(schedule, 0.04)
    assert native.info["device"].startswith(device)
    for name, matrix in expected.matrices.items():
        assert native.matrices[name].device.type == device
        np.testing.assert_allclose(ar.to_numpy(native.matrices[name]), matrix, atol=2e-12, rtol=0)


@pytest.mark.optional
def test_dense_boundary_phase_has_native_gradient(device):
    torch = pytest.importorskip("torch")
    theta = torch.tensor(0.76, device=device, dtype=torch.float64, requires_grad=True)
    phase = torch.tensor([1, -1, -1, 1], device=device)
    gate = torch.diag(torch.exp(-0.5j * theta * phase.to(torch.float64)))
    sim = CoherentCoreSimulator(
        [[1, 0], [2**-0.5, 2**-0.5]],
        [(gate, (0, 1)), ("rx", np.pi / 2, 1)],
        core_size=1,
        bath="self-consistent",
        to_backend=build_backend(device, torch.complex128, set_default=False),
    )
    (derivative,) = torch.autograd.grad(sim.run().z[1], theta)
    torch.testing.assert_close(derivative, theta.cos())


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_mixed_numpy_precision_keeps_state_dtype(dtype):
    source = np.complex128 if dtype == np.complex64 else np.complex64
    sim = CoherentCoreSimulator(
        np.array([[0.8, 0.6]] * 2, dtype=dtype),
        [(np.asarray(rzz(0.67), dtype=source), (1, 0))],
        core_size=1,
        bath="mean-field",
    )
    sim.run()
    assert all(ket.dtype == dtype for ket in sim.state.values())
    model = CoherentCoreSimulator(
        np.array([[0.8, 0.6]] * 2, dtype=dtype), hamiltonian=-1, core_size=2
    )
    result = model.run(np.array([(0, 0.4, 0.3), (0.3, 0.5, 1)], dtype=np.float32), 0.1)
    assert result.info["step"] == 3


@pytest.mark.optional
def test_large_torch_ground_preparation_against_coupled_pair(device):
    torch = pytest.importorskip("torch")
    # Only one pair interacts. Its exact ground-state ZZ is the derivative
    # of -sqrt(J**2 + 4*Gamma**2). The other eight spins stay in +X.
    sim = CoherentCoreSimulator(
        lattice=ClusterLattice(10, ((1, 8),)),
        regions=[range(10)],
        core_size=10,
        hamiltonian=1.1,
        reconstruction="linear",
        to_backend=build_backend(device, torch.complex128, set_default=False),
    )
    initial = sim.run_trajectory([(0, 0.5, 1), (1, 0.2, 1)], 1, read_steps=[0])[0]
    assert initial.correlation_matrix[1, 8].item() == pytest.approx(
        -1.1 / np.hypot(1.1, 1), abs=2e-12
    )
    assert abs(initial.correlation_matrix[0, 1].item()) < 2e-12


@pytest.mark.optional
def test_repeated_eigenvalues_have_finite_spectral_derivatives(device):
    torch = pytest.importorskip("torch")
    # At theta=0 the local and assembled ZZ kernels are the identity.
    # Differentiate all reconstructions without differentiating eigenvectors.
    angle = torch.tensor(0.0, dtype=torch.float64, device=device, requires_grad=True)
    sim = CoherentCoreSimulator(
        "plus",
        [("rzz", angle, 0, 1), ("rx", 0.5, 0)],
        lattice=ClusterLattice(2, ((0, 1),)),
        core_size=2,
        to_backend=build_backend(device, torch.complex128, set_default=False),
    )
    result = sim.run()
    assert set(result.matrices) == {"inverse", "log", "linear"}
    for matrix in result.matrices.values():
        (grad,) = torch.autograd.grad(matrix.mean(), angle, retain_graph=True)
        assert grad.item() == pytest.approx(np.sin(0.5) / 2, abs=1e-12)


@pytest.mark.optional
def test_trainable_float32_rotation_into_double_state(device):
    torch = pytest.importorskip("torch")
    angle = torch.tensor(0.3, device=device, requires_grad=True)
    sim = CoherentCoreSimulator(
        [[1, 0], [1, 0]],
        [("rx", angle, 1)],
        core_size=2,
        to_backend=build_backend(device, torch.complex128, set_default=False),
    )
    assert sim.gate_stream[0][0].dtype == torch.complex128
    (grad,) = torch.autograd.grad(sim.run().z[1], angle)
    torch.testing.assert_close(grad, -angle.sin())


def test_exact_batch_stops_at_bath_interaction(monkeypatch):
    from pepsy.optimizers.ccs import _replay
    from pepsy.optimizers.mps import _exact_batch

    segments = []

    def track(gates, locations, *args, **kwargs):
        segments.append((tuple(locations), kwargs["backend"]))
        yield from _exact_batch.iter_exact_batches(gates, locations, *args, **kwargs)

    monkeypatch.setattr(_replay, "iter_exact_batches", track)
    gates = [("ry", 0.9, 0), ("rx", -0.6, 1), ("rzz", 0.5, 0, 2), ("rx", 0.62, 1)]
    sim = CoherentCoreSimulator(
        ps_to_mps(3), gates, core_size=2, regions=[(0, 1), (2,)], bath="self-consistent"
    )
    sim.run(steps=3)
    assert segments == [(((0,), (1,)), "numpy"), (((1,),), "numpy")]
