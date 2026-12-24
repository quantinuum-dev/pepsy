"""Disjoint BP and Gram sweeps compared with independently blocked networks."""

import numpy as np
import pytest
import quimb.tensor as qtn

from pepsy.boundary import PatchContract, PatchGeometryCache
from pepsy.bp import CompressionBudgetError, one_norm_bp


def _grid(rows=6, cols=6, seed=42):
    return qtn.TN2D_from_fill_fn(np.random.default_rng(seed).random, rows, cols, 2)


def _plan(tn, k, basis="block_gram", **options):
    return PatchContract.from_sliding_windows(
        tn, (2, 2), boundary="frontier",
        frontier_options=dict(basis=basis, max_states=k, **options),
    )


def _manual(tn):
    blocks = [
        qtn.tensor_contract(tn[i, j], tn[i, j+1], tn[i+1, j], tn[i+1, j+1], optimize="greedy")
        for i in range(0, 6, 2) for j in range(0, 6, 2)
    ]
    return qtn.TensorNetwork(blocks).fuse_multibonds()


def test_block_bases_match_manual_fusion_at_fixed_bp():
    tn = _grid(seed=0)
    grouped = _manual(tn)
    bp = one_norm_bp(grouped, method="d1bp", tol=1.e-10, tol_abs=1.e-10, diis=False)
    assert bp.converged
    exact = tn.contract(all, optimize="greedy")
    errors = []
    for basis in ("bp", "gram"):
        plan = _plan(tn, 16, "block_" + basis, block_shape=(2, 2))
        work = plan.frontier_network(tn)
        assert work.ind_sizes() == grouped.ind_sizes()
        assert set(work.ind_sizes().values()) == {4}
        for a, b in zip(work.tensors, grouped.tensors, strict=True):
            assert a.inds == b.inds and set(a.tags) == set(b.tags)
            np.testing.assert_allclose(a.data, b.data, rtol=1.e-13)

        ref = PatchContract([(i,) for i in range(9)], boundary="frontier",
                            frontier_options=dict(basis=basis, max_states=16))
        expected, manual = ref.contract(grouped, messages=bp.messages, return_report=True)
        frozen, report = plan.contract(tn, messages=bp.messages, return_report=True)
        assert frozen == pytest.approx(expected, rel=1.e-12)
        assert report.frontier_bp_iterations is None
        assert report.frontier_reverse_branches == manual.frontier_reverse_branches
        assert [s.retained for s in report.frontier_steps] == [s.retained for s in manual.frontier_steps]
        assert any(s.retained < s.candidates for s in report.frontier_steps)
        fresh, solved = plan.contract(tn, return_report=True)
        assert solved.frontier_bp_max_mdiff <= 1.e-10
        assert fresh == pytest.approx(frozen, rel=1.e-12)
        errors.append(abs(fresh / exact - 1))

        vacuum = _plan(tn, 1, "block_" + basis).contract(tn, messages=bp.messages)
        assert vacuum == pytest.approx(bp.contract(), rel=1.e-11)
        full, report = _plan(tn, 256, "block_" + basis).contract(tn, return_report=True)
        assert all(s.retained == s.candidates for s in report.frontier_steps)
        assert full == pytest.approx(exact, rel=1.e-12)
    # Only a fixture-specific comparison. Blocking by itself changes the BP graph.
    assert errors[1] < errors[0]


def test_partial_edges_reuse_paths_and_keep_original_ids():
    tn = _grid(3, 5)
    cache = PatchGeometryCache()
    options = dict(basis="block_gram", max_states=256, block_shape=2)
    regular = PatchContract.from_sliding_windows(tn, (2, 2), geometry_cache=cache, stride=2)
    plan = PatchContract.from_sliding_windows(tn, (2, 2), geometry_cache=cache, stride=2,
                                              boundary="frontier", frontier_options=options)
    assert options["block_shape"] == 2
    assert plan.patches != regular.patches
    inferred = PatchContract.from_sliding_windows(
        tn, iter((2, 2)), geometry_cache=cache, boundary="frontier",
        frontier_options=dict(basis="block_bp", max_states=1),
    )
    assert inferred.patches == plan.patches
    assert plan.patches == tuple(map(frozenset, [
        (0, 1, 5, 6), (2, 3, 7, 8), (4, 9), (10, 11), (12, 13), (14,),
    ]))
    graph = plan.frontier_network(tn)
    assert set(graph.ind_sizes().values()) == {2, 4}
    graph.tensors[-1].data.fill(0.)
    assert tn.tensors[-1].data.any()
    for scale in (1., 2.):
        tn.exponent = -1.
        tn.tensors[0].modify(data=scale * tn.tensors[0].data)
        value, report = plan.contract(tn, return_report=True)
        assert value == pytest.approx(tn.contract(all, optimize="greedy"), rel=1.e-12)
        assert tuple(c.tensor_ids for c in report.region_costs) == plan.patches
        assert all(c.flops > 0 and c.peak_entries > 0 for c in report.region_costs[:-1])
        assert report.region_costs[-1].flops == 0
    assert plan.cache_info()["sweeps"] == 1
    assert plan.cache_info()["hits"] >= 10


def test_adaptive_block_order_and_fused_ties():
    tn = _grid()
    work = _manual(tn)
    order = tuple(reversed(work.ind_map))
    plan = _plan(tn, 4, window=4, tie_order=order)
    value, report = plan.contract(tn, return_report=True)
    manual = PatchContract([(i,) for i in range(9)], boundary="frontier",
                           frontier_options=dict(basis="gram", max_states=4, window=4, tie_order=order))
    reference, other = manual.contract(work, return_report=True)
    assert value == pytest.approx(reference, rel=1.e-12)
    steps = [s.step for s in report.frontier_steps]
    assert steps == [s.step for s in other.frontier_steps]
    assert sorted(steps) == list(range(9)) and steps != sorted(steps)
    for cost in report.region_costs:
        assert cost.tensor_ids == plan.patches[cost.frontier.step]
        assert all(t.width <= 4 for t in cost.frontier.trials)


@pytest.mark.parametrize("dtype", ["float32", "complex128"])
def test_block_gram_squared_norm_preserves_ket(dtype):
    ket = qtn.PEPS.rand(3, 3, bond_dim=2, seed=10, dtype=dtype)
    ket.exponent = -1.
    original = [(t.data.copy(), t.inds, tuple(t.tags)) for t in ket.tensors]
    vector = ket.contract(all, optimize="greedy").data
    plan = _plan(ket, 256, norm="2norm")
    graph = plan.frontier_network(ket)
    assert graph.exponent == -2. and set(graph.ind_sizes().values()) == {4, 16}
    value = plan.contract(ket)
    assert value.dtype == np.dtype(dtype)
    assert value == pytest.approx(np.vdot(vector, vector), rel=2.e-6 if dtype == "float32" else 1.e-12)
    assert ket.exponent == -1.
    for t, (data, inds, tags) in zip(ket.tensors, original, strict=True):
        np.testing.assert_array_equal(t.data, data)
        assert t.inds == inds and tuple(t.tags) == tags


def test_explicit_partition_and_single_scalar_block():
    tn = qtn.TensorNetwork([])
    for tid, ix in [(5, "x"), (3, "x"), (7, "y"), (11, "y")]:
        tn.add_tensor(qtn.Tensor(np.array([1., 2.j]), inds=(ix,)), tid=tid)
    opts = dict(boundary="frontier", frontier_options=dict(basis="block_bp", max_states=4))
    plan = PatchContract.from_sliding_windows(tn, 2, tensor_order=(5, 7, 3, 11), **opts)
    assert plan.patches == (frozenset((5, 7)), frozenset((3, 11)))
    assert plan.contract(tn) == pytest.approx(9.)
    direct = PatchContract([tuple(tn.tensor_map)], **opts)
    value, report = direct.contract(tn, return_report=True)
    assert value == pytest.approx(9.)
    assert report.frontier_bp_iterations is None
    assert report.region_costs[0].tensor_ids == frozenset(tn.tensor_map)


def test_dense_block_limit_precedes_path_planning():
    tn = _grid()
    # Only the central 2x2 block has all eight external binary bonds.
    plan = _plan(tn, 256, max_block_entries=255)
    with pytest.raises(CompressionBudgetError, match="block 4 needs 256"):
        plan.contract(tn)
    assert plan.cache_info()["plans"] == 0
    bounded = _plan(tn, 256, max_block_entries=256)
    assert bounded.contract(tn) == pytest.approx(tn.contract(all, optimize="greedy"), rel=1.e-12)
    ket = qtn.PEPS.rand(3, 3, bond_dim=2, seed=10)
    with pytest.raises(CompressionBudgetError, match="block 0 needs 256"):
        _plan(ket, 1, norm="2norm", max_block_entries=16).frontier_network(ket)
    with pytest.raises(ValueError, match="max_block_entries"):
        _plan(tn, 4, max_block_entries=0)
    with pytest.raises(ValueError, match="max_block_entries"):
        _plan(tn, 4, "gram", max_block_entries=256)


def test_block_input_guards():
    tn = _grid(4, 4)
    opts = dict(boundary="frontier", frontier_options=dict(basis="block_gram", max_states=4))
    with pytest.raises(ValueError, match="disjoint"):
        PatchContract([(0, 1), (1, 2)], **opts)
    for patches in ([(0,)], [tuple(range(17))]):
        with pytest.raises(ValueError, match="cover"):
            PatchContract(patches, **opts).contract(tn)
    with pytest.raises(ValueError, match="stride"):
        PatchContract.from_sliding_windows(tn, (2, 2), stride=1, **opts)
    with pytest.raises(ValueError, match="block_shape"):
        _plan(tn, 4, block_shape=(2, 1))
    with pytest.raises(ValueError, match="block_shape"):
        _plan(tn, 4, "gram", block_shape=(2, 2))
    with pytest.raises(ValueError, match="disjoint"):
        PatchContract.from_frontier_order(tn, frontier_options=opts["frontier_options"])
    with pytest.raises(ValueError, match="tie_order"):
        _plan(tn, 4, tie_order=tuple(tn.ind_map)).contract(tn)
    with pytest.raises(ValueError, match="incoming"):
        _plan(tn, 4).contract(tn, messages={(ix, i): np.ones(2) for ix, ids in tn.ind_map.items() for i in ids})
    work = _plan(tn, 4).frontier_network(tn)
    with pytest.raises(ValueError, match="dimensions"):
        _plan(tn, 4).contract(tn, messages={(ix, i): np.ones(2) for ix, ids in work.ind_map.items() for i in ids})
    with pytest.warns(UserWarning, match="did not converge"), pytest.raises(RuntimeError, match="failed to converge"):
        PatchContract.from_sliding_windows(tn, 2, bp_options={"max_iterations": 1}, **opts).contract(tn)
    with pytest.raises(ValueError, match="requires a BP-basis"):
        PatchContract([(0,)]).frontier_network(tn)
    hyper = qtn.TensorNetwork([qtn.Tensor(np.ones(2), inds=("x",)) for _ in range(3)])
    with pytest.raises(ValueError, match="exactly two"):
        PatchContract([(0, 1), (2,)], **opts).contract(hyper)
