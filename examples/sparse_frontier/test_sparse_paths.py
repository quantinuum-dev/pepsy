"""Numerical checks for the local sparse path prototype."""
from itertools import pairwise

import numpy as np
import pytest
import quimb.tensor as qtn
from bp_basis import gauges, solve
from dense_reference import decode, encode, layout, prepare, run
from grid_cases import networks, order_for
from scipy.sparse import csr_matrix
from sparse_paths import SparsePathPlan, _compress, _cores


def _dense(cores, d):
    values = np.ones((1, 1))
    for core in cores:
        values = (core.T @ values.T).T.reshape(-1, core.shape[1] // d)
    return values.ravel()


@pytest.mark.parametrize("k", [1, 7, 64, 256])
def test_sparse_projection_matches_exhaustive_connected_coefficients(k):
    rng = np.random.default_rng(12)
    for sizes in [(1, 3, 4, 6, 4, 2, 3, 1), (1, 3, 3, 1)]:
        cores = [csr_matrix(rng.normal(size=(i, 3*j))) for i, j in pairwise(sizes)]
        t = _dense(cores, 3)
        width = len(cores)
        expected = encode(t, width)
        expected[1 + np.argsort(-abs(expected[1:]), kind="stable")[k-1:]] = 0.
        z, paths, _, _, _, unresolved = _compress(cores, 3, k, 3**width)
        assert not unresolved and len(paths) < k
        actual = z * _dense(_cores(paths, width, 3), 3)
        np.testing.assert_allclose(actual, decode(expected, width), rtol=1.e-10, atol=1.e-9)


def test_patterns_combine_and_share_tails():
    # 1100, 2200 and 0011. A correction on 1111 adds to .2 * .3.
    words = [("1100", .2), ("2200", -.4), ("0011", .3), ("1111", .01)]
    paths = [(int(x, 3), w) for x, w in words]
    cores = _cores(paths, 4, 3)
    t = _dense(cores, 3)
    assert t[int("1111", 3)] == pytest.approx(.07)
    assert t[int("2211", 3)] == pytest.approx(-.12)
    assert t[0] == 1.
    assert t[int("1100", 3)] == pytest.approx(.2)


def test_equal_magnitudes_use_lexicographic_order():
    # 100 is visited before 001. A tie must still retain the smaller key.
    cores = _cores([(9, .25), (1, -.25)], 3, 3)
    _, paths, *_ = _compress(cores, 3, 2, 4)
    assert paths == [(1, -.25)]


def test_beam_reports_loss_of_topk_guarantee():
    rng = np.random.default_rng(899)
    cores = [csr_matrix(rng.normal(size=(i, 3*j)))
             for i, j in [(1, 4), (4, 4), (4, 3), (3, 1)]]
    _, _, _, pending, dropped, unresolved = _compress(cores, 3, 16, 1)
    assert pending == 1 and dropped > 0 and unresolved


def test_sparse_keys_wider_than_int64():
    width = 49
    paths = [(3**48 + 1, -.35), (2*3**45, .5), (3**40, .125)]
    cores = _cores(paths, width, 3)
    _, recovered, scored, pending, _, unresolved = _compress(cores, 3, 4, 8)
    assert dict(recovered) == pytest.approx(dict(paths))
    assert not unresolved and scored <= 2*width*8 and pending <= 8


@pytest.mark.parametrize("d", [2, 3, 4])
def test_unpruned_exact_reuse_and_scale(d):
    rng = np.random.default_rng(41)
    def make():
        return qtn.TN2D_from_fill_fn(rng.random, 3, 3, d)

    t = make()
    order = tuple(t.tensor_map)
    plan = SparsePathPlan(t, k=d**4, order=order, axis=1)
    for net in (t, make()):
        reference = net.contract(all, optimize="greedy")
        copies = [a.copy() for a in net.arrays]
        for exponent in (0., -3.):
            net.exponent = exponent
            z, report = plan.contract(net, return_report=True)
            assert z == pytest.approx(reference * 10**exponent, rel=1.e-11)
            assert not any(r.unresolved for r in report)
        for orig, now in zip(copies, net.arrays, strict=True):
            np.testing.assert_array_equal(orig, now)
        net.exponent = 400.
        mantissa, power = plan.contract(net, strip_exponent=True)
        assert mantissa == 1. and power == pytest.approx(400. + np.log10(reference))


def test_cotengra_and_validation():
    t = qtn.TN2D_from_fill_fn(np.random.default_rng(9).random, 3, 3, 2)
    p = SparsePathPlan(t, k=256, max_repeats=3)
    assert p.contract(t) == pytest.approx(t.contract(all, optimize="greedy"))
    with pytest.raises(ValueError, match="positive integer"):
        SparsePathPlan(t, k=0)
    with pytest.raises(ValueError, match="order|Order"):
        SparsePathPlan(t, k=3, order=(0, 1))
    with pytest.raises(ValueError, match="Nonlocal"):
        SparsePathPlan(t, k=3, order=tuple(t.tensor_map), max_window=1)
    t.tensors[1].modify(data=-t.tensors[1].data)
    with pytest.raises(ValueError, match="positive"):
        p.contract(t)


def test_saved_order_vs_dense_projection_and_bp_only():
    t = next(networks())
    order = order_for(6)
    b = solve(t)
    bp_plan = prepare(t, order, gauges(t, b.messages))
    cuts = layout(t, order)
    for k in (1, 64, 256):
        p = SparsePathPlan(t, k=k, order=order, axis="spatial")
        val, trace = p.contract(t, messages=b.messages, return_report=True)
        assert val == pytest.approx(run(bp_plan, cuts, k), rel=1.e-11)
        assert max(s.pending for s in trace) <= k
        assert max(s.retained for s in trace) <= k
        if k == 1:
            assert val == pytest.approx(b.contract(), rel=1.e-11)


def test_wide_grid_with_exact_perpendicular_reference():
    t = qtn.TN2D_from_fill_fn(np.ones, 2, 42, 3)
    plan = SparsePathPlan(t, k=8, order=tuple(t.tensor_map), axis=1)
    z, trace = plan.contract(t, return_report=True)
    assert max(s.width for s in trace) == 42
    assert max(s.scored for s in trace) <= 2*42*8
    assert z == pytest.approx(t.contract(all, optimize="greedy"), rel=1.e-11)
