"""Independent dense checks of blocked annealing, star assignment and readout."""

from functools import reduce
from itertools import product

import numpy as np
import pytest
import quimb.tensor as qtn
from scipy.linalg import expm

from pepsy.operators import ClusterLattice
from pepsy.optimizers import BlockedMpsSimulator, MpsOptimizer


EDGES = [(0, 5), (2, 4), (1, 5), (1, 2), (3, 4), (5, 6), (5, 3), (5, 4)]
J = np.array([0.33, -0.41, 0.2, 0.73, -0.9, 0.65, 0.7, -0.54])
BLOCKS = ((0, 2, 4), (3,), (6,), (5, 1))
SCHEDULE = np.array([(0, 1.7, 0.7), (0.034, 1.1, 0.9), (0.09, 0.6, 1.3)])
GRID = [0, 0.01, 0.03, 0.055, 0.09]


def _model(initial="plus", *, blocks=BLOCKS, chi=32, cutoff=0, **kwargs):
    return BlockedMpsSimulator(
        initial,
        lattice=ClusterLattice(7, EDGES),
        blocks=blocks,
        chi=chi,
        cutoff=cutoff,
        hamiltonian=J,
        **kwargs,
    )


def _reference(initial, times, imaginary_steps=0, imaginary_dt=0.005):
    # Independent Z-basis split operator. Use dense products on seven spins
    # only, applying every Ising edge explicitly in the physical spin order.
    signs = 1 - 2 * ((np.arange(128)[:, None] >> np.arange(7)[::-1]) & 1)
    energy = sum(j * signs[:, i] * signs[:, k] for (i, k), j in zip(EDGES, J, strict=True))
    state = np.ones(128) / np.sqrt(128) if isinstance(initial, str) else reduce(np.kron, initial)

    def step(gamma, scale, t, ket):
        rx = expm(np.pi * t * gamma * np.array([[0, 1], [1, 0]]))
        half = reduce(np.kron, [rx] * 7)
        ket = half @ (np.exp(-2 * np.pi * t * scale * energy) * (half @ ket))
        return ket / np.linalg.norm(ket)

    for _ in range(imaginary_steps):
        state = step(*SCHEDULE[0, 1:], imaginary_dt, state)
    for i, t in enumerate(times):
        if i:
            mid = (times[i - 1] + t) / 2
            fields = [np.interp(mid, SCHEDULE[:, 0], column) for column in SCHEDULE.T[1:]]
            state = step(*fields, 1j * (t - times[i - 1]), state)
        prob = abs(state) ** 2
        yield prob @ signs, (signs.T * prob) @ signs, state


@pytest.mark.parametrize("grouping", ["min-span", "edges"])
@pytest.mark.parametrize("initial", ["plus", "ground", "complex"])
def test_full_rank_mixed_blocks_match_dense_states_and_moments(initial, grouping):
    count = 3 if initial == "ground" else 0
    if initial == "complex":
        rng = np.random.default_rng(308)
        initial = rng.normal(size=(7, 2)) + 1j * rng.normal(size=(7, 2))
        initial /= np.linalg.norm(initial, axis=1, keepdims=True)
    solver = _model(initial, grouping=grouping, imaginary_steps=3)
    results = solver.run_trajectory(SCHEDULE, time_grid=GRID, read_steps=[4, 0, 2, 2])
    assert list(results) == [0, 2, 4]
    ref = list(_reference(initial, GRID, count))
    for step, row in results.items():
        z, zz, ket = ref[step]
        assert row.info["norm_squared"] == pytest.approx(1.0, abs=1e-12)
        np.testing.assert_allclose(row.z, z, atol=1e-12)
        np.testing.assert_allclose(row.correlation_matrix, zz, atol=1e-12)
        assert row.z_sq == pytest.approx(zz.mean(), abs=1e-12)
        assert row.reconstruction == "mps" and row.failures == {}
    assert isinstance(solver.optimizer, MpsOptimizer)
    state = solver.optimizer.p
    assert tuple(state.phys_dim(i) for i in range(4)) == (8, 2, 2, 4)
    # Reorder the independent full ket to the requested block and bit order.
    ket = ket.reshape((2,) * 7).transpose(*sum(BLOCKS, ())).reshape(-1)
    h = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    np.testing.assert_allclose(state.to_dense().ravel(), reduce(np.kron, [h] * 7) @ ket, atol=1e-12)
    np.testing.assert_allclose(solver.run(SCHEDULE, time_grid=GRID).z, z, atol=1e-12)


def test_milp_stars_cover_each_interblock_edge_and_minimize_total_span():
    solver = _model()
    block = {site: i for i, b in enumerate(BLOCKS) for site in b}
    external = [k for k, (a, b) in enumerate(EDGES) if block[a] != block[b]]
    assert sorted(sum(solver.star_edges, ())) == external
    assert all(set.intersection(*(set(EDGES[k]) for k in star)) for star in solver.star_edges)
    assert _model(grouping="edges").star_edges == tuple((k,) for k in external)

    def cost(centers):
        span = {c: {block[c]} for c in centers}
        for c, k in zip(centers, external, strict=True):
            span[c].update(block[i] for i in EDGES[k])
        return sum(max(s) - min(s) for s in span.values())

    optimum = min(map(cost, product(*(EDGES[k] for k in external))))
    assert solver.run(SCHEDULE, 0.03).info["star_span"] == optimum


def test_product_mps_input_and_alternating_star_order(monkeypatch):
    kets = np.eye(2)[[1, 0, 1, 1, 0, 0, 1]]
    solver = _model(qtn.MPS_product_state(kets), grouping="edges")
    original = MpsOptimizer.set_gates
    orders = []

    def record(self, gates):
        stars = [event for event in gates if len(event) == 3 and event[0] == "submpo"]
        if stars:
            assert all(mpo.max_bond() == 2 for _, mpo, _ in stars)
            orders.append(tuple(sites for _, _, sites in stars))
        return original(self, gates)

    monkeypatch.setattr(MpsOptimizer, "set_gates", record)
    result = solver.run_trajectory(SCHEDULE, 0.03, read_steps=(0, 1, 2))
    loc = {spin: i for i, block in enumerate(BLOCKS) for spin in block}
    spans = [sorted((loc[i], loc[j])) for i, j in EDGES if loc[i] != loc[j]]
    forward = tuple(tuple(range(start, stop + 1)) for start, stop in spans)
    assert orders == [forward[::-1], forward]
    np.testing.assert_allclose(result[0].z, kets[:, 0] - kets[:, 1], atol=1e-12)
    _, zz, _ = list(_reference(kets, [0, 0.03, 0.06]))[-1]
    np.testing.assert_allclose(result[2].correlation_matrix, zz, atol=1e-12)


def test_truncation_and_open_chain_with_long_range_periodic_bonds(monkeypatch):
    # 64 spins cannot be measured through a dense ket.
    from examples.ccs_blocked_mps import default_blocks

    lattice = ClusterLattice.square(8, 8, cyclic=(False, True))
    blocks = [[divmod(i, 8) for i in group] for group in default_blocks("cylinder")]
    solver = BlockedMpsSimulator(
        lattice=lattice,
        blocks=blocks,
        chi=2,
        hamiltonian=-1,
        cutoff=1e-7,
    )

    def forbidden(*args, **kwargs):
        pytest.fail("No full dense state for longitudinal measurements")

    monkeypatch.setattr(qtn.MatrixProductState, "to_dense", forbidden)
    result = solver.run(SCHEDULE, 0.09)
    assert result.info["max_bond"] == 2
    assert solver.optimizer.p.L == 24
    assert result.correlation_matrix.shape == (64, 64)
    np.testing.assert_allclose(np.diag(result.correlation_matrix), 1, atol=1e-12)
    assert np.linalg.eigvalsh(result.correlation_matrix).min() > -1e-12


@pytest.mark.parametrize("symmetry", [False, True])
def test_single_block_diagonal_tail_keeps_observables_but_changes_state(symmetry):
    if symmetry:
        pytest.importorskip("symmray")
    solver = _model(blocks=[range(7)], spin_flip_symmetry=symmetry)
    schedule = [(0.0, 1.2, 0.6), (0.03, 0.0, 0.9), (0.09, 0.0, 1.1)]
    result = solver.run(schedule, 0.03)
    assert solver.optimizer.p.phys_dim(0) == 128
    full = solver.optimizer.p[0].data
    skipped = solver.run(schedule, 0.03, skip_diagonal_tail=True)
    prefix = solver.optimizer.p[0].data
    if symmetry:
        full, prefix = full.to_dense(), prefix.to_dense()
    assert abs(np.vdot(full, prefix)) < 0.99
    assert result.info["evolved_steps"] == 3
    assert skipped.info["evolved_steps"] == 1
    np.testing.assert_allclose(result.correlation_matrix, skipped.correlation_matrix, atol=1e-12)


@pytest.mark.optional
@pytest.mark.parametrize("chi", [1, 2, 32])
def test_native_sector_truncation_and_preparation(chi):
    sr = pytest.importorskip("symmray")
    solver = _model("ground", chi=chi, cutoff=1e-12, spin_flip_symmetry=True, imaginary_steps=3)
    row = solver.run_trajectory(SCHEDULE, time_grid=GRID, read_steps=[0, 2, 4])[4]
    assert all(isinstance(t.data, sr.Z2Array) and t.data.charge == 0 for t in solver.optimizer.p)
    assert tuple(solver.optimizer.p.phys_dim(i) for i in range(4)) == (8, 2, 2, 4)
    assert row.info["max_bond"] <= chi
    np.testing.assert_allclose(row.z, 0, atol=1e-12)
    if chi == 32:
        _, zz, _ = list(_reference("ground", GRID, 3))[-1]
        np.testing.assert_allclose(row.correlation_matrix, zz, atol=2e-6)


@pytest.mark.optional
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("symmetry", [False, True])
def test_torch_single_precision_propagation_double_readout(device, symmetry):
    torch = pytest.importorskip("torch")
    if symmetry:
        pytest.importorskip("symmray")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from pepsy.backends import build_backend

    solver = _model(
        "ground",
        imaginary_steps=2,
        spin_flip_symmetry=symmetry,
        to_backend=build_backend(device, torch.complex64, set_default=False),
    )
    row = solver.run(SCHEDULE, time_grid=GRID)
    assert row.z.dtype == row.correlation_matrix.dtype == torch.float64
    assert row.correlation_matrix.device.type == device
    assert str(solver.optimizer.p.dtype).endswith("complex64")
    _, zz, _ = list(_reference("ground", GRID, 2))[-1]
    np.testing.assert_allclose(row.correlation_matrix.cpu().numpy(), zz, atol=4e-6)


@pytest.mark.parametrize(
    "bad,match",
    [
        ([(0,), (1,)], "cover"),
        ([(0,), (), (1,)], "nonempty"),
        ([(0, 1), (1, 2)], "disjoint"),
        ([(0, 0)], "distinct"),
        ([(7,)], "Unknown"),
    ],
)
def test_invalid_partitions(bad, match):
    with pytest.raises(ValueError, match=match):
        _model(blocks=bad)


def test_invalid_controls_and_failed_run_preserves_optimizer():
    with pytest.raises(MemoryError, match="Block tables"):
        _model(memory_budget=1)
    for kwargs in (
        {"chi": 0},
        {"cutoff": 1},
        {"grouping": "greedy"},
        {"imaginary_steps": -1},
        {"imaginary_dt": 0},
    ):
        with pytest.raises(ValueError):
            _model(**kwargs)
    with pytest.raises(ValueError, match="spin_flip_symmetry"):
        _model(np.ones((7, 2)) / np.sqrt(2), spin_flip_symmetry=True)
    sim = _model()
    sim.run_trajectory(SCHEDULE, 0.03, read_steps=[0])
    before = sim.optimizer
    for grid in ([0, 0.1], [0, 0.07, 0.04, 0.09], [0, np.nan, 0.09]):
        with pytest.raises(ValueError, match="time_grid"):
            sim.run(SCHEDULE, time_grid=grid)
    with pytest.raises(ValueError, match="only one"):
        sim.run(SCHEDULE, 0.03, time_grid=GRID)
    assert sim.optimizer is before


def test_example_grids_and_dimer_order():
    from examples.ccs_blocked_mps import default_blocks, integration_grid

    for duration, n in ((2, 400), (7, 1400), (20, 490)):
        times = integration_grid(duration)
        assert len(times) == n + 1 and times[0] == 0 and times[-1] == duration
    np.testing.assert_allclose(np.diff(times), [0.025] * 360 + [0.05] * 40 + [0.1] * 90)
    assert default_blocks("dimer")[:4] == [(0, 27), (9, 36), (18, 45), (3, 30)]
    for name, n in (("cylinder", 64), ("diamond", 50), ("dimer", 54)):
        assert sorted(sum(default_blocks(name), ())) == list(range(n))
