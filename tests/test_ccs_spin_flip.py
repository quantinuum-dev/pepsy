"""Full-space and analytic references for the even spin-flip sector."""

import numpy as np
import pytest

from pepsy.backends import backend_numpy, build_backend
from pepsy.operators import ClusterLattice
from pepsy.optimizers import CoherentCoreSimulator


PAIR = ClusterLattice(2, ((0, 1),))


@pytest.mark.parametrize("initial", ["plus", "ground"])
@pytest.mark.parametrize("bath", ["isolated", "conditional", "mean-field", "self-consistent"])
def test_even_sector_matches_full_mixed_cover(initial, bath):
    # Exterior spin 3 sees all of (0, 1, 2), so the conditional run includes
    # ordered flips of the reference bit. Other triples and pairs can batch.
    graph = ClusterLattice(7, tuple((i, i + 1) for i in range(6)) + ((0, 3), (1, 3)))
    options = dict(
        lattice=graph,
        hamiltonian=np.linspace(-0.76, 0.62, len(graph.edges)),
        regions=((0, 1, 2), (2, 3, 4), (3, 4, 5), (4, 5, 6)),
        core_size=3,
        bath=bath,
        diagnostics=True,
        to_backend=backend_numpy(dtype=np.complex128),
    )
    reduced = CoherentCoreSimulator(initial, **options)
    full = CoherentCoreSimulator(
        initial, **options, spin_flip_symmetry=False, batch_size=1, cuda_fusion=False
    )
    plan = reduced.execution_plan()
    assert plan["spin_flip_symmetry"] is True
    assert full.execution_plan()["spin_flip_symmetry"] is False
    assert plan["ordered_regions"] == int(bath == "conditional")
    assert plan["max_batch_size"] > 1
    assert set(plan["batches_by_size"]) == {1, 2, 3}
    assert reduced.statevector_bytes * 2 == full.statevector_bytes == 16 * 2**3
    assert reduced.region_weights == full.region_weights
    assert reduced.region_weights[(2,)] == -1

    schedule = [(0, 0.93, 0.23), (0.08, 0.3, 0.77), (0.16, -0.4, 0.6), (0.24, 0, 0.52)]
    reads = [0, 1, 3, 6]
    reference = full.run_trajectory(schedule, 0.04, read_steps=reads)
    actual = reduced.run_trajectory(schedule, 0.04, read_steps=reads)
    for step in reads:
        a, b = actual[step], reference[step]
        assert a.info["execution_plan"]["spin_flip_symmetry"] is True
        assert a.info["statevector_bytes"] == reduced.statevector_bytes
        np.testing.assert_allclose(a.z, 0, atol=1e-14)
        np.testing.assert_allclose(a.z, b.z, atol=2e-12, rtol=0)
        assert a.matrices.keys() == b.matrices.keys() == {"linear", "inverse", "log"}
        assert not a.failures and not b.failures
        for key in a.matrices:
            np.testing.assert_allclose(a.matrices[key], b.matrices[key], atol=2e-12, rtol=0)
        assert a.info["max_norm_error"] < 2e-12
        assert a.info["max_overlap_disagreement"] == pytest.approx(
            b.info["max_overlap_disagreement"], abs=2e-12
        )


@pytest.mark.parametrize(
    "initial, options",
    [
        ("plus", dict(hamiltonian=1, bath="mean-field", bath_magnetization=0.4)),
        (np.tile([np.cos(0.3), np.sin(0.3)], (2, 1)), dict(hamiltonian=1)),
        ("plus", dict(gates=[("H", 0)])),
    ],
)
def test_ineligible_preparation_or_replay_requires_full_space(initial, options):
    sim = CoherentCoreSimulator(initial, lattice=PAIR, core_size=1, **options)
    assert sim.execution_plan()["spin_flip_symmetry"] is False
    result = sim.run() if "gates" in options else sim.run([(0, 1, 1), (0.1, 1, 1)], 0.1)
    assert abs(result.z[0]) > 0.1
    with pytest.raises(ValueError, match="spin_flip_symmetry"):
        CoherentCoreSimulator(
            initial, lattice=PAIR, core_size=1, spin_flip_symmetry=True, **options
        ).execution_plan()


@pytest.mark.optional
def test_fixed_and_trainable_exact_plus_kets_take_different_paths():
    torch = pytest.importorskip("torch")
    kets = torch.full((2, 2), 2**-0.5, dtype=torch.complex128)
    kets[1] *= 1j
    fixed = CoherentCoreSimulator(kets, core_size=2, hamiltonian=-1)
    assert fixed.spin_flip_symmetry is True
    kets.requires_grad_()
    live = CoherentCoreSimulator(kets, core_size=2, hamiltonian=-1)
    assert live.spin_flip_symmetry is False
    schedule = [(0, 1, 1), (0.1, 1, 1)]
    path = live.run_trajectory(schedule, 0.1, read_steps=(0, 1))
    torch.testing.assert_close(path[1].z, fixed.run(schedule, 0.1).z)
    # A tangent away from +X changes the odd observable at first order.
    derivative = torch.autograd.grad(path[0].z[0], kets)[0]
    torch.testing.assert_close(derivative[0], 2 * kets[0] * torch.tensor([1, -1]))


@pytest.mark.optional
def test_even_sector_bond_gradient_and_symmetry_breaking_zero_bias_response():
    torch = pytest.importorskip("torch")
    convert = build_backend("cpu", torch.complex128, set_default=False)
    dt, gamma, scale = 0.09, 0.51, 0.7
    schedule = [(0, gamma, scale), (dt, gamma, scale)]
    j = torch.tensor(0.68, dtype=torch.float64, requires_grad=True)
    pair = CoherentCoreSimulator(
        "plus",
        lattice=PAIR,
        core_size=2,
        hamiltonian=j,
        spin_flip_symmetry=True,
        to_backend=convert,
    )
    assert pair.execution_plan()["spin_flip_symmetry"] is True
    zz = pair.run(schedule, dt).matrices["linear"][0, 1]
    # One split step from |++> gives ZZ = -sin(4 pi dt Gamma) sin(4 pi dt B J).
    phase = 4 * np.pi * dt * scale
    expected = -phase * np.sin(4 * np.pi * dt * gamma) * np.cos(phase * j.item())
    assert torch.autograd.grad(zz, j)[0].item() == pytest.approx(expected, abs=1e-12)

    bias = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    single = CoherentCoreSimulator(
        "plus",
        lattice=PAIR,
        core_size=1,
        hamiltonian=j.item(),
        bath="mean-field",
        bath_magnetization=bias,
        to_backend=convert,
    )
    # At zero field the magnetization vanishes but the susceptibility survives.
    assert single.execution_plan()["spin_flip_symmetry"] is False
    z = single.run(schedule, dt).z_mag
    expected = -phase * j.item() * np.sin(2 * np.pi * dt * gamma)
    assert torch.autograd.grad(z, bias)[0].item() == pytest.approx(expected, abs=1e-12)
