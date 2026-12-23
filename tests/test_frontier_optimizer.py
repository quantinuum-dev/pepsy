"""Quimb/Cotengra integration and vectorized sparse boundary regressions."""

import numpy as np
import pytest
import quimb.tensor as qtn

from _frontier_reference import reference_contract
from pepsy.boundary import FrontierOptimizer, PatchContract


def _runner(patches, k, **opts):
    return PatchContract(patches, boundary="frontier", frontier_options=dict(max_states=k, **opts))


def _tn(terms, arrays):
    return qtn.TensorNetwork([qtn.Tensor(a, inds=tuple(s))
                              for s, a in zip(terms, arrays, strict=True)])


def test_quimb_call_runs_sparse_projector_and_reuses_only_topology():
    tn = _tn(["x"] * 3, [np.ones(2)] * 3)
    opt = FrontierOptimizer(max_states=1, max_repeats=2)
    # With K=1 the lexicographic tie retains one of two assignments.
    assert tn.contract(all, optimize=opt, output_inds=()) == pytest.approx(1.)
    assert tn.contract(all, optimize="greedy", output_inds=()) == pytest.approx(2.)
    tree = tn.contraction_tree(optimize=opt, output_inds=())
    assert sorted(tree.frontier_order) == [0, 1, 2]
    assert len(tn.contraction_path(optimize=opt, output_inds=())) == 2
    expr = tn.contract(all, optimize=opt, output_inds=(), get="expression")
    assert expr(*tn.arrays) == 1.
    for tensor in tn.tensors:
        tensor.modify(data=np.array([1., 2.]))
    for value in (expr(*tn.arrays), tree.copy().contract(tn.arrays),
                  tn.contract(all, optimize=opt, output_inds=()),
                  tn.contract(all, optimize=tree, output_inds=())):
        assert value == pytest.approx(8.)
    assert opt._plan.cache_info().misses == 1
    assert opt._plan.cache_info().hits >= 1
    with pytest.raises(ValueError, match="shapes"):
        expr(*(np.ones(3) for _ in range(3)))
    with pytest.raises(TypeError, match="NumPy"):
        expr(*tn.arrays, backend="torch")


@pytest.mark.parametrize("selection", ["topk", "reweighted"])
def test_optimizer_agrees_with_explicit_order_and_network_scale(selection):
    tn = qtn.TN2D_classical_ising_partition_function(6, 6, beta=.44)
    tn.exponent = -4.
    opts = dict(selection=selection, lookahead=.8, seed=42 if selection == "reweighted" else None)
    opt = FrontierOptimizer(max_states=32, max_repeats=3, **opts)
    tree = tn.contraction_tree(optimize=opt)
    patches = [(tuple(tn.tensor_map)[i],) for i in tree.frontier_order]
    expected = _runner(patches, 32, **opts).contract(tn)
    z = tn.contract(all, optimize=opt)
    m, e = tn.contract(all, optimize=opt, strip_exponent=True)
    assert z == pytest.approx(expected, rel=1e-12)
    assert m * 10.**e == pytest.approx(z, rel=1e-12)
    assert tn.contract(all, optimize=opt) == z
    assert tn.exponent == -4.


def test_seeded_scale_invariance_on_wide_cut():
    # This order previously changed the systematic offset after scaling site 0.
    order = (35, 34, 33, 32, 31, 30, 24, 25, 26, 27, 28, 29, 23, 22, 21, 20, 19, 18,
             12, 13, 14, 15, 16, 17, 6, 0, 7, 1, 8, 2, 9, 3, 10, 4, 11, 5)
    tn = qtn.TN2D_classical_ising_partition_function(6, 6, beta=.44)
    pc = _runner([(tid,) for tid in order], 64, selection="reweighted", lookahead=.8, seed=42)
    value = pc.contract(tn)
    for factor in (.125, 2., 4., 8.):
        other = tn.copy()
        other.tensors[0].modify(data=factor * other.tensors[0].data)
        assert pc.contract(other) / value == pytest.approx(factor, rel=1e-12)


def test_open_hyperindex_and_batched_local_contraction(monkeypatch):
    # Two touched legs including shared x, one untouched carry leg c.
    # Some rows share the same (x,y) and use the same patch contraction.
    rng = np.random.default_rng(5)
    terms = ("xcy", "zx", "yxz", "cw", "zw")
    tn = _tn(terms, [rng.random((2,) * len(s)) for s in terms])
    expected = np.einsum("xcy,zx,yxz,cw,zw->", *tn.arrays)
    pc = _runner([(0,), (1, 2), (3,), (4,)], 8)
    calls = []
    original = pc._marginals

    def record(work, outputs, *args, **kwargs):
        calls.append((work.num_tensors, tuple(map(work.ind_size, outputs[0]))))
        return original(work, outputs, *args, **kwargs)

    monkeypatch.setattr(pc, "_marginals", record)
    z, report = pc.contract(tn, return_report=True)
    assert z == pytest.approx(expected)
    assert calls == [(2, (4, 2))]
    assert report.batches == 4
    assert report.batch_sizes[1] == 4
    step = report.frontier_steps[1]
    assert (step.branches, step.candidates, step.retained) == (16, 4, 4)
    assert pc.contract(tn) == pytest.approx(expected)
    assert pc.cache_info()["hits"] == 1


@pytest.mark.parametrize("alpha", [0., .8])
@pytest.mark.parametrize("k", [1, 4, 1024])
def test_dictionary_parity_on_overlaps_and_heterogeneous_hyperindices(alpha, k):
    dims = dict(a=2, b=3, c=4, d=2, e=3, f=2, g=3)
    terms = ("abc", "cae", "ecf", "bg", "gf", "ged", "db")
    patches = [(2,), (1, 2, 3), (0,), (5, 4), (6,)]
    rng = np.random.default_rng(91)
    for _ in range(5):
        tn = _tn(terms, [rng.random(tuple(dims[ix] for ix in s)) for s in terms])
        pc = _runner(patches, k, lookahead=alpha)
        z, report = pc.contract(tn, return_report=True)
        assert z == pytest.approx(reference_contract(pc, tn), rel=2e-12)
        exact = tn.contract(all, output_inds=(), optimize="greedy")
        assert z <= exact * (1 + 1e-12)
        assert all(s.retained <= k for s in report.frontier_steps)
        if k == 1024:
            assert z == pytest.approx(exact, rel=2e-12)
            opt = FrontierOptimizer(max_states=k, optimize="greedy")
            assert tn.contract(all, output_inds=(), optimize=opt) == pytest.approx(exact)


def test_large_scalar_and_zero_exponent_stripping():
    tn = _tn(["a", "ab", "b"], [np.full(2, 1.e200), np.eye(2), np.full(2, 1.e200)])
    opt = FrontierOptimizer(max_states=4, optimize="greedy")
    tn.exponent = -400.
    m, e = tn.contract(all, optimize=opt, strip_exponent=True)
    assert m * 10.**e == pytest.approx(2.)
    tn.tensors[1].modify(data=np.zeros((2, 2)))
    assert tn.contract(all, optimize=opt, strip_exponent=True)[0] == 0.


def test_small_networks_follow_cotengra_exact_shortcut():
    opt = FrontierOptimizer(max_states=1)
    tn = _tn(["x", "x"], [np.ones(2), np.ones(2)])
    assert tn.contract(all, optimize=opt) == 2.
    assert _runner([(0,), (1,)], 1).contract(tn) == 1.
    assert _tn(["xx"], [np.eye(2)]).contract(all, optimize=opt, output_inds=()) == 2.


def test_repeated_inds_mixed_with_nonconsecutive_ids():
    tn = qtn.TensorNetwork([])
    for tid, inds in zip((11, 42, 7, 82), ["xaa", "bxx", "b", ""], strict=True):
        tn.add_tensor(qtn.Tensor(np.ones((2,) * len(inds)), inds=tuple(inds)), tid=tid)
    opt = FrontierOptimizer(max_states=8, max_repeats=2)
    assert tn.contract(all, optimize=opt, output_inds=()) == pytest.approx(8.)


def test_optimizer_rejects_unsupported_inputs_on_cached_calls():
    with pytest.raises(ValueError, match="positive"):
        FrontierOptimizer(max_states=1, max_repeats=0)
    with pytest.raises(ValueError, match="seed"):
        FrontierOptimizer(max_states=1, seed=0)
    opt = FrontierOptimizer(max_states=4, optimize="greedy")
    tn = _tn(["a", "ab", "b"], [np.ones(2), np.eye(2), np.ones(2)])
    assert tn.contract(all, optimize=opt) == 2.
    with pytest.raises(ValueError, match="closed"):
        tn.contract(all, optimize=opt, output_inds=("a",))
    with pytest.raises(ValueError, match="closed"):
        _tn(["a", "ab", "c"], tn.arrays).contract(all, optimize=opt, output_inds=())
    with pytest.raises(ValueError, match="JIT"):
        tn.contract(all, optimize=opt, autojit=True)
    tn.tensors[0].modify(data=np.array([-1., 0.]))
    with pytest.raises(ValueError, match="nonnegative"):
        tn.contract(all, optimize=opt)
    tn.tensors[0].modify(data=np.array([1.j, 0.]))
    with pytest.raises(TypeError, match="NumPy"):
        tn.contract(all, optimize=opt)
