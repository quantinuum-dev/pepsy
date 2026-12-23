"""Regression checks for the bounded prefix / suffix sparse MPS."""
import numpy as np
import pytest
from bp_basis import solve
from branching import compile_paths
from dense_reference import decode
from grid_cases import networks, order_for
from matched_3d import draw, random_template
from path_segments import Segments
from sparse_paths import Move, SparsePathPlan, _compress, _cores, _environments, _replace


def dense(cores, d):
    values = np.ones((1, 1))
    for core in cores:
        values = (core.T @ values.T).T.reshape(-1, core.shape[1] // d)
    return values.ravel()


@pytest.mark.parametrize("chi,b", [(1, 4), (4, 1), (4, 3), (8, 5), (12, 16), (27, 81)])
def test_compiled_tensor_matches_exact_tilings(chi, b):
    rng = np.random.default_rng(722)
    width = 7
    c = rng.normal(size=3**width) / 10
    paths = list(enumerate(c[1:], 1))
    cores, kept, drops, _, rejected = compile_paths(paths, width, 3, chi, b)
    assert len(kept) + drops + rejected == len(paths)
    assert all(core.shape[0] <= chi and np.diff(core.indptr).max() <= b for core in cores)
    expected = np.zeros_like(c)
    expected[0] = 1.
    for code, weight in kept:
        expected[code] = weight
    np.testing.assert_allclose(dense(cores, 3), decode(expected, width), atol=1.e-13)
    if b == 1:
        assert not kept
    if chi == 27:
        assert len(kept) == 2186
        assert max(x.shape[0] for x in _cores(paths, width, 3)) == 729


def test_shared_prefix_and_suffix_with_signed_weights():
    # The first two paths share a prefix and the last two share a suffix.
    # A careless join would also generate 11011.
    paths = [(0b10001, .25), (0b10111, -.3), (0b11111, .4)]
    cache = Segments()
    cores, kept, *_ = compile_paths(paths, 5, 2, 4, 4, cache)
    assert dict(kept) == dict(paths)
    assert set(cache.tails[2]) == {0, -2, -3}
    assert set(cache.tails[3]) == {0, 1, 3}
    assert np.diff(cores[2].indptr)[1:].max() == 2
    expected = np.zeros(32)
    expected[0] = 1.
    for code, weight in paths:
        expected[code] = weight
    np.testing.assert_array_equal(dense(cores, 2), expected)
    again, *_ = compile_paths(list(reversed(paths)), 5, 2, 4, 4, cache)
    assert cache.reused == 5
    assert all(x is y for x, y in zip(cores, again, strict=True))
    changed, *_ = compile_paths(paths[:-1]+[(0b11111, .41)], 5, 2, 4, 4, cache)
    assert changed[2] is not cores[2]
    assert dense(changed, 2)[0b11111] == .41


def test_incremental_join_with_undecided_branch():
    paths = [(0b100000001, .23), (0b100010101, -.45), (0b100110001, .1), (0b000000011, .18)]
    cache = Segments()
    cores, *_ = compile_paths(paths, 9, 2, 8, 8, cache)
    move = Move(0, 2, 1, 1, 9, np.arange(2), np.array([[0, 1], [0, 1]]), ())
    cores, _, _ = _replace(cores, move, np.array([[1., .5], [.2, -.1]]), 2)
    ref, expected, *_ = _compress(cores, 2, 16, 512)
    scale, got, _, _, _, unresolved, projected = cache.update(
        cores, move, 2, 16, 512, _environments)
    assert 1 < projected < 9 and not unresolved
    assert scale == pytest.approx(ref)
    assert dict(got) == pytest.approx(dict(expected), abs=1.e-13)


@pytest.mark.parametrize("shape", [(6, 6), (3, 3, 3)])
@pytest.mark.parametrize("b", [2, 8, 32])
def test_branched_full_vs_incremental(shape, b):
    t = draw(random_template(shape, 3), 415)
    square = len(shape) == 2
    p = SparsePathPlan(t, k=256, chi=8, b=b, beam=4096,
                       order=order_for(6) if square else tuple(t.tensor_map),
                       axis="spatial" if square else "auto", max_window=7)
    bp = solve(t)
    ref = p.contract(t, messages=bp.messages)
    v, steps = p.contract(t, messages=bp.messages, incremental=True, return_report=True)
    assert v == pytest.approx(ref, rel=1.e-11)
    assert any(s.branching_rows for s in steps)
    assert not any(s.unresolved for s in steps)
    for s in steps:
        assert s.max_outgoing <= b and s.peak_states <= 8
        assert s.retained + s.chi_dropped + s.branch_dropped <= 256
        assert s.transitions <= s.width * 8 * b


def test_loose_budgets_and_vacuum_only():
    t = next(networks())
    bp = solve(t)
    for k, b, ref in [(2187, 81, t.contract(all, optimize="greedy")),
                      (256, 1, bp.contract()), (1, 8, bp.contract())]:
        p = SparsePathPlan(t, k=k, chi=27, b=b, order=order_for(6), axis="spatial")
        v = p.contract(t, messages=bp.messages, incremental=True)
        assert v == pytest.approx(ref, rel=1.e-11)


def test_wide_branched_boundary_uses_integer_keys():
    t = draw(random_template((2, 42), 3), 19)
    p = SparsePathPlan(t, k=64, chi=8, b=8, order=tuple(t.tensor_map), axis=1, beam=1024)
    bp = solve(t)
    v, steps = p.contract(t, messages=bp.messages, incremental=True, return_report=True)
    assert max(s.width for s in steps) == 42
    assert any(s.branching_rows for s in steps)
    assert not any(s.unresolved for s in steps)
    assert v == pytest.approx(p.contract(t, messages=bp.messages), rel=1.e-11)


@pytest.mark.parametrize("b", [0, -1, True, 1.5])
def test_bad_b(b):
    with pytest.raises(ValueError, match="b must be a positive integer"):
        SparsePathPlan(next(networks()), k=32, b=b)
