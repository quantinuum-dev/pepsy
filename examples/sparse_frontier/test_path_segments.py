"""Numerical checks for local projection, segment reuse and 3D routing."""
import numpy as np
import pytest
import quimb.tensor as qtn
from bp_basis import solve
from cube_5 import exact_cube
from matched_mps import boundary_mps
from path_segments import Segments
from sparse_paths import (
    Move,
    SparsePathPlan,
    _compress,
    _cores,
    _environments,
    _replace,
)


def _grid(shape, d, seed):
    make = qtn.TN2D_from_fill_fn if len(shape) == 2 else qtn.TN3D_from_fill_fn
    return make(np.random.default_rng(seed).random, *shape, d)


@pytest.mark.parametrize("shape,d", [((3, 3), 3), ((2, 2, 2), 2), ((2, 2, 3), 3)])
def test_full_budget_matches_independent_contraction(shape, d):
    t = _grid(shape, d, 441)
    order = tuple(t.tensor_map)
    plan = SparsePathPlan(t, k=100000, order=order, max_window=7)
    for net in (t, _grid(shape, d, 442)):
        net.exponent = -2.
        z = net.contract(all, optimize="greedy")
        v, report = plan.contract(net, return_report=True, incremental=True)
        assert not any(r.unresolved for r in report)
        assert v == pytest.approx(z, rel=1.e-11)
        assert boundary_mps(net, plan, 256) == pytest.approx(z, rel=1.e-11)


@pytest.mark.parametrize("shape,d", [((8, 8), 3), ((3, 3, 3), 2)])
@pytest.mark.parametrize("k", [1, 12, 64])
def test_local_matches_global(shape, d, k):
    t = _grid(shape, d, 495)
    b = solve(t)
    plan = SparsePathPlan(t, k=k, order=tuple(t.tensor_map), max_window=7)
    ref = plan.contract(t, messages=b.messages)
    v, trace = plan.contract(t, messages=b.messages, return_report=True, incremental=True)
    assert all(r.projected <= r.width and r.retained <= k for r in trace)
    assert all(r.pending <= k and not r.unresolved for r in trace)
    assert any(r.reused for r in trace)
    assert any(r.projected < r.width for r in trace)
    assert v == pytest.approx(ref, rel=1.e-11)
    if k == 1:
        assert v == pytest.approx(b.contract(), rel=1.e-11)


def test_crossings_and_exterior_eviction():
    # A path bridging the whole edit, two touching paths, two exterior
    # intervals and a new stronger coefficient that evicts a distant one.
    paths = [(int(key, 2), value) for key, value in (
        ("1100000", .1), ("0101000", -.2), ("0001010", .23),
        ("1000001", -.3), ("0000011", .005))]
    cache = Segments()
    cache.paths = paths
    cores = _cores(paths, 7, 2, cache)
    move = Move(0, 3, 1, 1, 7, np.arange(2), np.array([[0, 1], [0, 1]]), ())
    cores, _, _ = _replace(cores, move, np.array([[1., .4], [.1, .8]]), 2)
    ref, expected, *_ = _compress(cores, 2, 6, 128)
    scale, got, _, _, _, unresolved, projected = cache.update(
        cores, move, 2, 6, 128, _environments)
    assert projected < 7 and not unresolved
    assert scale == pytest.approx(ref)
    assert dict(got) == pytest.approx(dict(expected))
    assert int("1000001", 2) in dict(got) and int("0000011", 2) not in dict(got)


def test_rank_before_vacuum_division():
    # The last two candidates of a symmetric 5³ Ising step rounded to the
    # same normalized value. The larger raw weight has the larger label.
    from scipy.sparse import csr_matrix

    z = 2.1293171093851173
    high = .006299505034707918
    low = np.nextafter(high, 0.)
    assert low < high and low/z == high/z
    cores = [csr_matrix([[z, low, high]])]
    move = Move(0, 0, 0, 1, 0, np.array([0]), np.array([[0, 1, 2]]), ())
    _, expected, *_ = _compress(cores, 3, 2, 2)
    _, chosen, *_ = Segments().update(cores, move, 3, 2, 2, _environments)
    assert expected == chosen == [(2, high/z)]


def test_unchanged_matrices_are_shared_and_weights_invalidate_cache():
    cache = Segments()
    paths = [(3, .1), (24, -.2)]
    first = _cores(paths, 6, 2, cache)
    second = _cores(paths, 6, 2, cache)
    assert cache.reused == len(first)
    assert all(any(x is y for y in first) for x in second)
    third = _cores([(3, .1), (24, .5)], 6, 2, cache)
    assert cache.reused == 5
    assert third[1] is not second[1]


def test_wide_incremental_keys():
    t = _grid((2, 42), 3, 249)
    p = SparsePathPlan(t, k=16, axis=1, order=tuple(t.tensor_map))
    b = solve(t)
    v = p.contract(t, messages=b.messages, incremental=True)
    assert v == pytest.approx(p.contract(t, messages=b.messages), rel=1.e-11)


@pytest.mark.parametrize("n,beta", [(2, .14), (3, .22), (4, .22)])
def test_ising_transfer_reference(n, beta):
    from pepsy.boundary import PatchContract

    t = qtn.TN3D_classical_ising_partition_function(n, n, n, beta=beta)
    for tensor in t.tensors:
        if not isinstance(tensor.data, np.ndarray):
            tensor.modify(data=tensor.data.compute())
    z = PatchContract([(i,) for i in t.tensor_map], boundary="exact").contract(t)
    assert exact_cube(n, beta) == pytest.approx(z, rel=1.e-12)


@pytest.mark.parametrize("seed", [900, 901])
def test_repeat_ambiguous_beam_with_more_prefixes(seed):
    t = _grid((3, 3, 3), 3, seed)
    b = solve(t)
    runs = []
    for beam in (64, 512):
        p = SparsePathPlan(t, k=64, beam=beam, order=tuple(t.tensor_map), max_window=7)
        runs.append(p.contract(t, messages=b.messages, return_report=True, incremental=True))
    assert any(r.unresolved for r in runs[0][1])
    assert not any(r.unresolved for r in runs[1][1])
    assert runs[0][0] == pytest.approx(runs[1][0], rel=1.e-11)
