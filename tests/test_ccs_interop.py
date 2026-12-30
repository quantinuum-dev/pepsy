"""Exact, offline checks for shared physical inputs and optimizer handoffs."""

import numpy as np
import pytest
import quimb.tensor as qtn

from pepsy.backends import build_backend
from pepsy.operators import ClusterLattice
from pepsy.optimizers import (
    BlockedMpsSimulator,
    CoherentCoreSimulator,
    DmtOptimizer,
    MpoOptimizer,
    MpsOptimizer,
    PepsOptimizer,
)
from pepsy.tensors import OneDMap, ps_to_peps


SCHEDULE = [(0, 1.1, 0.6), (0.05, 0.3, 1.1)]
GRID = [0, 0.015, 0.05]
BONDS = [-0.4, 0.2, -0.8, 0.9]


def _product(mapper):
    # Distinct complex kets make swapped sites and conjugation errors visible.
    rng = np.random.default_rng(42)
    kets = rng.normal(size=(4, 2)) + 1j * rng.normal(size=(4, 2))
    kets /= np.linalg.norm(kets, axis=1, keepdims=True)
    peps = ps_to_peps(2, 2)
    for i, site in mapper.build()[0].items():
        tensor = peps[site]
        tensor.modify(data=kets[i].reshape(tensor.shape))
    return peps, kets


def _check_moments(row, ket):
    n = len(row.sites)
    signs = 1 - 2 * (np.arange(2**n)[:, None] >> np.arange(n)[::-1] & 1)
    probs = abs(ket.ravel()) ** 2
    probs /= probs.sum()
    np.testing.assert_allclose(row.z, probs @ signs, atol=2e-12, rtol=0)
    np.testing.assert_allclose(
        row.correlation_matrix, (signs * probs[:, None]).T @ signs, atol=2e-12, rtol=0
    )


def test_same_anneal_on_cores_blocks_mps_mpo_and_peps():
    mapper = OneDMap(2, 2)
    product, kets = _product(mapper)
    opts = dict(mapper=mapper, hamiltonian=BONDS)
    core = CoherentCoreSimulator(product, core_size=4, reconstruction="linear", **opts)
    blocked = BlockedMpsSimulator(product, blocks=[[3, 1], [2, 0]], chi=16, cutoff=0, **opts)
    assert blocked.blocks == (((1, 0), (0, 1)), ((1, 1), (0, 0)))
    assert blocked.backend_info() == core.backend_info()
    assert blocked.to_backend([1]).dtype == np.complex128
    with pytest.raises(RuntimeError, match="before exporting"):
        blocked.to_mps_optimizer()

    gates = list(core.ising_gates(SCHEDULE, time_grid=GRID))
    assert gates == list(blocked.ising_gates(SCHEDULE, time_grid=GRID))
    assert len(gates) == 2 * (4 + 4 + 4)
    mps = MpsOptimizer(
        qtn.MPS_product_state(kets), gates, chi=16, mode="svd", contraction_opt="greedy"
    )
    mps.run(cutoff=0.0, progbar=False)
    ket = mps.to_dense().ravel()

    rho = qtn.MPO_product_operator([np.outer(k, k.conj()) for k in kets])
    dense = list(blocked.ising_gates(SCHEDULE, time_grid=GRID, format="dense"))
    mpo = MpoOptimizer(rho, dense, chi=16, mode="svd", contraction_opt="greedy")
    mpo.run(cutoff=0.0, progbar=False)
    np.testing.assert_allclose(mpo.p.to_dense(), np.outer(ket, ket.conj()), atol=2e-12, rtol=0)

    local = list(core.ising_gates(SCHEDULE, time_grid=GRID, format="peps"))
    fit = PepsOptimizer(
        product,
        local,
        chi=4,
        normalize_initial=False,
        boundary_convergence=False,
        contraction_opt="greedy",
    )
    state = fit.run(
        k_2q_batch=1, optimize=False, measure_infidelity=False, normalize_final=False, cutoff=1e-14
    )
    inds = [state.site_ind(site) for site in core.lattice.sites]
    np.testing.assert_allclose(
        state.to_dense(inds, optimize="greedy").ravel(), ket, atol=2e-12, rtol=0
    )

    for sim in (core, blocked):
        row, info = sim.run(SCHEDULE, time_grid=GRID, return_info=True)
        assert row.sites == tuple(mapper.build()[0].values())
        assert info == sim.info and info["time"] == GRID[-1]
        _check_moments(row, ket)
    exported = blocked.to_mps_optimizer()
    assert exported.logical_order == [3, 1, 2, 0]
    np.testing.assert_array_equal(exported.remap_sample([1, 1, 0, 0]), [0, 1, 0, 1])
    np.testing.assert_allclose(exported.to_dense().ravel(), ket, atol=2e-12, rtol=0)
    # The handoff retains the permutation even across noncommuting logical gates.
    for opt in (exported, mps):
        opt.set_gates([("X", 0), ("CNOT", 3, 1)])
        opt.run(cutoff=0, progbar=False)
    np.testing.assert_allclose(
        exported.to_dense().ravel(), mps.to_dense().ravel(), atol=2e-12, rtol=0
    )
    np.testing.assert_allclose(
        blocked.to_mps_optimizer().to_dense().ravel(), ket, atol=2e-12, rtol=0
    )
    assert blocked.reset() is blocked and blocked.optimizer is None and not blocked.info


@pytest.mark.parametrize("symmetry", [False, True])
@pytest.mark.parametrize("blocks", [[(0,)], [(2, 0, 3, 1)], [(4,), (2, 1, 5, 3), (0,)]])
def test_qubit_export_resolves_basis_order_and_empty_sectors(blocks, symmetry):
    if symmetry:
        pytest.importorskip("symmray")
    n = sum(map(len, blocks))
    graph = ClusterLattice(n, [(i, i + 1) for i in range(n - 1)])
    sim = BlockedMpsSimulator(
        lattice=graph,
        blocks=blocks,
        hamiltonian=-0.7,
        chi=16,
        cutoff=0,
        spin_flip_symmetry=symmetry,
    )
    result = sim.run(SCHEDULE, time_grid=GRID)
    exported = sim.to_mps_optimizer()
    assert exported.logical_order == [i for block in blocks for i in block]
    expected = MpsOptimizer(
        qtn.MPS_product_state([np.ones(2, dtype=complex) / np.sqrt(2)] * n),
        list(sim.ising_gates(SCHEDULE, time_grid=GRID)),
        chi=32,
        mode="svd",
        contraction_opt="greedy",
    )
    expected.run(cutoff=0, progbar=False)
    np.testing.assert_allclose(
        exported.to_dense().ravel(), expected.to_dense().ravel(), atol=2e-12, rtol=0
    )
    _check_moments(result, exported.to_dense())


@pytest.mark.parametrize("bath", ["isolated", "conditional", "mean-field", "self-consistent"])
def test_nonuniform_core_schedule_prefix_and_batch_agree(bath):
    opts = dict(lattice=ClusterLattice.square(2, 2), hamiltonian=BONDS, bath=bath, core_size=2)
    single = CoherentCoreSimulator("plus", batch_size=1, **opts)
    batched = CoherentCoreSimulator("plus", batch_size=8, **opts)
    steps = single.run_trajectory(SCHEDULE, time_grid=GRID, read_steps=[2, 1, 0])
    prefix = batched.run_trajectory(SCHEDULE, time_grid=GRID, read_steps=[1])
    assert steps[1].info["time"] == GRID[1]
    assert prefix[1].info["execution_plan"]["schedule_steps"] == 1
    np.testing.assert_allclose(prefix[1].z, steps[1].z, atol=1e-14)
    np.testing.assert_allclose(
        prefix[1].correlation_matrix, steps[1].correlation_matrix, atol=1e-13
    )
    full = batched.run(SCHEDULE, time_grid=GRID)
    np.testing.assert_allclose(full.correlation_matrix, steps[2].correlation_matrix, atol=1e-13)
    before = batched.info
    for kw in (dict(dt=0.025, time_grid=GRID), dict(time_grid=[0, 0.03, 0.02, 0.05])):
        with pytest.raises(ValueError, match="time_grid"):
            batched.run(SCHEDULE, **kw)
    assert batched.info is before


def test_invalid_state_layout_and_format():
    model = CoherentCoreSimulator(
        "plus", lattice=ClusterLattice(2, [(0, 1)]), core_size=2, hamiltonian=1
    )
    with pytest.raises(ValueError, match="2D"):
        list(model.ising_gates(SCHEDULE, 0.05, format="peps"))
    with pytest.raises(ValueError, match="format"):
        list(model.ising_gates(SCHEDULE, 0.05, format="unknown"))
    with pytest.raises(ValueError, match="bond-one"):
        CoherentCoreSimulator(qtn.PEPS.rand(2, 2, bond_dim=2), core_size=2)
    with pytest.raises(ValueError, match="coordinates"):
        CoherentCoreSimulator(ps_to_peps(2, 3), lattice=ClusterLattice.square(3, 2), core_size=2)
    with pytest.raises(ValueError, match="distinct"):
        BlockedMpsSimulator(
            mapper=OneDMap(2, 2), blocks=[(0, (0, 0)), (1, 2, 3)], chi=2, hamiltonian=1
        )
    p = qtn.MPS_product_state([np.array([1.0, 0.0])] * 2)
    with pytest.raises(ValueError, match="permutation"):
        MpsOptimizer.from_ordered_mps(p, [0, 0], chi=4)
    with pytest.raises(TypeError, match="integers"):
        MpsOptimizer.from_ordered_mps(p, [False, 1], chi=4)


@pytest.mark.optional
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_torch_state_trajectory_export_and_gradients(device):
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("No CUDA")
    convert = build_backend(device, torch.complex128, set_default=False)
    j = torch.tensor(BONDS, device=device, dtype=torch.float64, requires_grad=True)
    peps, _ = _product(OneDMap(2, 2))
    peps.apply_to_arrays(convert)
    kwargs = dict(hamiltonian=j, mapper=OneDMap(2, 2))
    core = CoherentCoreSimulator(peps, core_size=4, reconstruction="linear", **kwargs)
    sim = BlockedMpsSimulator(peps, blocks=[[2, 3], [0, 1]], chi=4, cutoff=0, **kwargs)
    times = torch.tensor(GRID, device=device, dtype=torch.float64)
    rows = sim.run_trajectory(SCHEDULE, time_grid=times, read_steps=[0, 1, 2], svd_device="cpu")
    assert rows[1].info["batch"]["cpu_svd_groups"] < rows[2].info["batch"]["cpu_svd_groups"]
    assert rows[1].info["time"] == GRID[1]
    result = core.run(SCHEDULE, time_grid=GRID)
    torch.testing.assert_close(rows[2].correlation_matrix, result.correlation_matrix)
    for matrix, _ in sim.ising_gates(SCHEDULE, time_grid=GRID, format="peps"):
        assert matrix.device.type == device and matrix.dtype == torch.complex128
    state = sim.to_mps_optimizer().to_dense().flatten()
    assert state.device.type == device and state.dtype == torch.complex128
    signs = 1 - 2 * ((torch.arange(16, device=device) >> 3) & 1)
    z = (state.abs().square() * signs).sum()
    torch.testing.assert_close(z, result.z[0])
    torch.testing.assert_close(torch.autograd.grad(z, j)[0], torch.autograd.grad(result.z[0], j)[0])


def test_dmt_and_cores_resolve_the_same_physical_gate_supports():
    mapper = OneDMap(2, 2)
    peps, kets = _product(mapper)
    core = CoherentCoreSimulator(peps, core_size=4, mapper=mapper, hamiltonian=BONDS)
    physical = list(core.ising_gates(SCHEDULE, time_grid=GRID, format="peps"))
    dmt = DmtOptimizer(
        qtn.MPS_product_state(kets), physical, chi=4, mapper=mapper, ell=2, contraction_opt="greedy"
    )
    mapped = CoherentCoreSimulator(peps, physical, core_size=4, mapper=mapper)
    for (gate, sites), (other, support) in zip(mapped.gate_stream, dmt.gate_stream, strict=True):
        assert sites == support
        np.testing.assert_allclose(gate.reshape(-1), other.reshape(-1))
    # Without an explicit mapper the same physical gates use PEPS site order.
    direct = CoherentCoreSimulator(peps, physical, core_size=4).run()
    row = mapped.run()
    order = [direct.sites.index(site) for site in row.sites]
    np.testing.assert_allclose(row.z, direct.z[order], atol=1e-13)
    np.testing.assert_allclose(
        row.correlation_matrix, direct.correlation_matrix[np.ix_(order, order)], atol=1e-13
    )


def test_skip_diagonal_tail_keeps_earlier_state_and_independent_diagnostics():
    sim = BlockedMpsSimulator(
        lattice=ClusterLattice(3, [(0, 2)]), blocks=[(2,), (1, 0)], chi=4, hamiltonian=1
    )
    rows = [(0, 1, 1), (0.01, 0, 1), (0.1, 0, 1)]
    result = sim.run(rows, time_grid=[0, 0.01, 0.1], skip_diagonal_tail=True)
    assert result.info["evolved_steps"] == 1 and result.info["time"] == 0.1
    retained = sim.to_mps_optimizer().to_dense()
    before = sim.optimizer
    with pytest.raises(ValueError, match="Torch"):
        sim.run(rows, dt=0.01, svd_device="cpu")
    assert sim.optimizer is before
    sim.run_trajectory(rows, dt=0.01, read_steps=[1])
    np.testing.assert_allclose(sim.to_mps_optimizer().to_dense(), retained, atol=1e-13)


@pytest.mark.optional
@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
def test_export_truncated_symmetric_ket_keeps_state_dtype(dtype):
    torch = pytest.importorskip("torch")
    pytest.importorskip("symmray")
    sim = BlockedMpsSimulator(
        "ground",
        lattice=ClusterLattice.square(2, 3),
        hamiltonian=-0.7,
        chi=1,
        mapper=OneDMap(2, 3),
        blocks=[(5, 0, 1), (3, 2), (4,)],
        imaginary_steps=2,
        to_backend=build_backend("cpu", getattr(torch, dtype), set_default=False),
        spin_flip_symmetry=True,
    )
    row = sim.run(SCHEDULE, time_grid=GRID)
    assert row.info["max_bond"] == 1
    opt = sim.to_mps_optimizer()
    vector = opt.to_dense().flatten()
    assert vector.dtype == getattr(torch, dtype)
    assert opt.chi >= opt.p.max_bond()
    sig = 1 - 2 * ((torch.arange(64)[:, None] >> torch.arange(5, -1, -1)) & 1)
    probabilities = vector.abs().double().square()
    actual = (sig * probabilities[:, None]).T @ sig.double() / probabilities.sum()
    tol = 2e-6 if dtype == "complex64" else 1e-12
    torch.testing.assert_close(actual, row.correlation_matrix, rtol=0, atol=tol)
