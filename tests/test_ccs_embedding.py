"""Independent charge, Schmidt, gate-order and placement checks."""

from itertools import permutations

import numpy as np
import pytest

from examples.ccs_hubbard_embedding import _score
from pepsy.operators import ClusterLattice
from pepsy.optimizers import FermionicCoreResult, FermionicCoreSimulator, FermionicMpsSimulator
from pepsy.optimizers.ccs._fermion_schmidt import SchmidtBath
from pepsy.optimizers.ccs._fermion_sector import _Basis
from pepsy.optimizers.ccs.fermionic_blocks import _layout_cost, _place_blocks


MODEL = dict(
    initial_state=[(0, 1), (1, 0), (0, 0), (1, 0), (0, 1), (1, 0)],
    t=[1.1, 0.8, 1.0, -0.6, 0.9],
    U=-2,
    peierls_angle=0.37,
    formula="mirrored",
)
SINGLE = tuple((i,) for i in range(6))


def test_far_spin_decomposition_separates_mean_products_and_connected_errors():
    def mixture(p):
        up, down = (1, 0, 1, 0), (0, 1, 0, 1)
        joint = p * np.outer(up, up) + (1 - p) * np.outer(down, down)
        return FermionicCoreResult((0, 1), joint.diagonal(), joint, {})

    # The equal mixture and the polarized state both have joint spin +1.
    scores = _score({1: mixture(0.5)}, {1: mixture(1)}, separation=1)
    assert scores["far_spin_rmse"] == 0
    assert scores["far_product_rmse"] == scores["far_connected_rmse"] == 1


@pytest.mark.parametrize("n_up,n_down,chi", [(2, 3, 7), (1, 1, 3), (4, 4, 3)])
def test_two_sided_schmidt_projection_matches_interleaved_fock_svd(n_up, n_down, chi):
    up = _Basis(tuple(i < n_up for i in range(5)))
    down = _Basis(tuple(i < n_down for i in range(5)))
    rng = np.random.default_rng(711)
    shape = (len(up.occupations), len(down.occupations))
    ket = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    ket /= np.linalg.norm(ket)
    dense = np.zeros((2,) * 10, complex)
    entries = []
    for i, u in enumerate(up.occupations.astype(int)):
        for j, d in enumerate(down.occupations.astype(int)):
            mode = tuple(np.column_stack((u, d)).ravel())
            sign = (-1) ** sum(d[k] * u[k + 1 :].sum() for k in range(5))
            entries.append((mode, sign))
            dense[mode] = sign * ket[i, j]
    bath = SchmidtBath((2, 2), chi)
    for step, cuts in enumerate(((2, 3), (3, 2)), 1):
        bath(ket, up.occupations, down.occupations, np, step)
        for cut in cuts:
            a, s, b = np.linalg.svd(dense.reshape(4**cut, -1), full_matrices=False)
            rank, loss = bath.history[-1]["left" if cut == 2 else "right"]
            assert rank == chi
            assert loss == pytest.approx(sum(s[chi:] ** 2), abs=1e-13)
            dense = ((a[:, :chi] * s[:chi]) @ b[:chi]).reshape(dense.shape)
            dense /= np.linalg.norm(dense)
        expected = np.array([sign * dense[mode] for mode, sign in entries]).reshape(ket.shape)
        np.testing.assert_allclose(ket, expected, atol=1e-12, rtol=0)


@pytest.mark.parametrize("start", [0, 10])
def test_dilute_bath_diagonalizes_smaller_charge_blocks(monkeypatch, start):
    sizes = []
    eigh = np.linalg.eigh

    def checked(a):
        sizes.append(a.shape)
        return eigh(a)

    monkeypatch.setattr(np.linalg, "eigh", checked)
    sim = FermionicCoreSimulator([(1, 0)] * 3 + [(0, 0)] * 17, core_size=10, t=1, U=0)
    row = sim.run_mps_bath(0.22, start=start, chi=3)[1]
    # The four up-charge matrices have shapes 1×120, 10×45, 45×10 and 120×1.
    assert sizes == [(1, 1), (10, 10), (10, 10), (1, 1)]
    np.testing.assert_allclose(row.diagnostics()["particle_numbers"], (3, 0), atol=1e-12)


@pytest.mark.parametrize("start", [0, 1, 2])
def test_sectors_high_rank_matches_full_and_step_update_is_independent_of_reads(start):
    sim = FermionicCoreSimulator(**MODEL, core_size=4)
    exact = FermionicCoreSimulator(**MODEL, core_size=6).run(0.34, steps=4)
    full = sim.run_mps_bath(0.34, start=start, steps=4, chi=16)
    assert full[4].compare(exact)["max_error"] < 1e-12
    low = sim.run_mps_bath(0.34, start=start, steps=4, chi=2, read_steps=range(5))
    last = sim.run_mps_bath(0.34, start=start, steps=4, chi=2)[4]
    assert last.compare(low[4])["max_error"] < 1e-13
    assert last.compare(exact)["max_error"] > 1e-4
    assert len(low[0].info["history"]) == 0 and len(last.info["history"]) == 4
    np.testing.assert_allclose(last.diagnostics()["particle_numbers"], (3, 2), atol=1e-12)
    assert last.info["sector_bytes"] == 20 * 15 * 16
    assert not sim.info


def test_schmidt_tied_pair_and_guards():
    free = FermionicCoreSimulator([(1, 1), (0, 0)], t=1, U=0, core_size=1)
    row = free.run_mps_bath(np.pi / 4, chi=1)[1]
    assert row.info["history"][0]["right"][0] == 4
    np.testing.assert_allclose(row.occupations, 0.5)
    small = FermionicCoreSimulator(**MODEL, core_size=2, max_sector_size=50)
    with pytest.raises(ValueError, match="max_sector_size"):
        small.run_mps_bath(0.2, chi=4)
    with pytest.raises(ValueError, match="native complex128"):
        FermionicCoreSimulator(**MODEL, core_size=3, dtype="complex64").run_mps_bath(0.2, chi=4)
    with pytest.raises(ValueError, match="half"):
        small.run_mps_bath(0.2, start=0, chi=4)
    for args in (dict(chi=0), dict(chi=1, start=-1)):
        with pytest.raises(ValueError, match="valid core"):
            small.run_mps_bath(0.2, **args)


@pytest.mark.optional
def test_bath_cuda_matches_cpu():
    cp = pytest.importorskip("cupy")
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip("No CUDA device")
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("CUDA unavailable")
    a, b = [
        FermionicCoreSimulator(**MODEL, core_size=2, device=dev).run_mps_bath(0.32, chi=7, steps=5)[
            5
        ]
        for dev in ("cpu", "cuda")
    ]
    assert a.compare(b)["max_error"] < 1e-10


def test_placement_optimizes_same_inventory_under_lift_limit():
    sizes = (1, 3, 1, 2, 1)
    blocks = ((0,), (1, 2, 3), (4,), (5, 6), (7,))
    losses = [1, 4, 1, 6, 10, 3, 2]
    placed, before, after = _place_blocks(blocks, losses, 16**4)
    feasible = [p for p in permutations(sizes) if max(a + b for a, b in zip(p, p[1:])) <= 4]
    assert tuple(map(len, placed)) in feasible
    assert after < before
    assert after == min(sum(losses[i - 1] for i in np.cumsum(p)[:-1]) for p in feasible)
    assert _place_blocks(blocks, [0] * 7, 16**4)[0] == blocks


def test_fixed_work_placement_matches_brute_force():
    from examples.ccs_hubbard_embedding import _blocks

    sizes = (1, 3, 1, 1, 2, 2, 2)
    losses = [0, 0, 0.2, 0.4, 0.3, 0.5, 0.3, 0.4, 0.2, 0, 0]
    original = _blocks(sizes)
    budget = _layout_cost(original, 128)
    placed, before, after = _place_blocks(original, losses, 16**5, chi=128)
    assert _layout_cost(placed, 128) <= budget
    assert after <= before
    assert after == pytest.approx(
        min(
            sum(losses[b[-1]] for b in bs[:-1])
            for p in set(permutations(sizes))
            if _layout_cost(bs := _blocks(p), 128) <= budget
        )
    )
    unrestricted, _, _ = _place_blocks(original, losses, 16**5)
    assert _layout_cost(unrestricted, 128) > budget


@pytest.mark.parametrize("blocks", [SINGLE, ((0,), (1, 2), (3, 4), (5,))])
def test_live_environment_matches_sector_and_preserves_published_state(blocks):
    pytest.importorskip("symmray")
    sim = FermionicMpsSimulator(**MODEL, blocks=blocks, chi=4)
    original = sim.run(0.1)
    saved = sim.optimizer
    reads = dict(steps=3, read_steps=[0, 2, 3])
    series = sim.run_embedded(0.31, core=range(1, 5), core_chi=64, **reads)
    exact = FermionicCoreSimulator(**MODEL, core_size=6).run_trajectory(0.31, **reads)
    for step, row in series.items():
        assert row.compare(exact[step])["max_error"] < 1e-11
        assert row.info["bond_caps"] == (4,) + (64,) * (len(blocks) - 3) + (4,)
    assert series[3].info["bond_sizes"][0] > 1
    assert series[3].info["bond_sizes"][-1] > 1
    chosen, metrics = sim.optimize_blocks(0.31, steps=3, pilot_chi=4)
    assert metrics["cost"] <= metrics["input_cost"]
    assert metrics["split_work"] <= metrics["input_split_work"]
    assert sum(metrics["losses"]) > 0
    assert sim.optimizer is saved and sim.info == original.info
    assert chosen.optimizer is None and chosen.chi == sim.chi
    assert sorted(map(len, chosen.blocks)) == sorted(map(len, blocks))
    with pytest.raises(ValueError, match="core_chi"):
        sim.run_embedded(0.1, core=range(1, 5), core_chi=3)
    with pytest.raises(ValueError, match="consecutive"):
        sim.run_embedded(0.1, core=(1, 3), core_chi=8)
    with pytest.raises(ValueError, match="pilot_chi"):
        sim.optimize_blocks(0.1, pilot_chi=0)


def test_placement_and_bath_reject_nonlocal_hops():
    ring = dict(
        MODEL,
        formula="symmetric",
        lattice=ClusterLattice(6, [(i, (i + 1) % 6) for i in range(6)]),
        t=1,
    )
    with pytest.raises(ValueError, match="open chain"):
        FermionicCoreSimulator(**ring, core_size=4).run_mps_bath(0.2, chi=4)
    pytest.importorskip("symmray")
    mps = FermionicMpsSimulator(**ring, blocks=SINGLE, chi=4)
    with pytest.raises(ValueError, match="open chain"):
        mps.optimize_blocks(0.2)
    with pytest.raises(ValueError, match="open chain"):
        mps.run_embedded(0.2, core=(1, 2), core_chi=8)


def test_embedded_source_propagates_through_hybrid_and_rank_sweep():
    pytest.importorskip("symmray")
    sim = FermionicMpsSimulator(**MODEL, blocks=SINGLE, chi=4)
    overlap = FermionicCoreSimulator(**MODEL, core_size=5)
    opts = dict(overlap=overlap, mps_from=3, mps_until=5, steps=2)
    with pytest.raises(ValueError, match="together"):
        sim.run_hybrid(0.2, core_chi=32, **opts)
    with pytest.raises(ValueError, match="whole consecutive"):
        sim.run_hybrid(
            0.2,
            core=range(1, 5),
            core_chi=32,
            alternate_blocks=((0, 1), (2, 3), (4, 5)),
            **opts,
        )
    rows, report = sim.run_hybrid(0.2, core=range(1, 5), core_chi=32, lower_chis=[2, 3], **opts)
    ref = sim.run_embedded(0.2, core=range(1, 5), core_chi=32, steps=2)[2]
    assert report["mps"][2].compare(ref)["max_error"] < 1e-12
    assert rows[2].info["core_chi"] == 32
    assert tuple(report["mps_convergence"]["history"]) == (2, 3, 4)
    np.testing.assert_allclose(rows[2].occupations, report["overlap"][2].occupations)
    assert sim.optimizer is None and not overlap.info


@pytest.mark.optional
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_torch_embedded_mps_placement(device):
    pytest.importorskip("symmray")
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from pepsy.backends import build_backend

    converter = build_backend(device, dtype=torch.complex128, set_default=False)
    mps = FermionicMpsSimulator(**MODEL, blocks=SINGLE, chi=4, to_backend=converter)
    placed, _ = mps.optimize_blocks(0.3, steps=2)
    row = placed.run_embedded(0.3, core=range(1, 5), core_chi=64, steps=2)[2]
    assert row.info["device"].split(":")[0] == device
    assert row.info["array_backend"] == "torch"
    full = FermionicCoreSimulator(**MODEL, core_size=6).run(0.3, steps=2)
    assert row.compare(full)["max_error"] < 1e-11
