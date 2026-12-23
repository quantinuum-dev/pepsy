"""Complex contractions, exact controls and checks against explicit sums."""
import numpy as np
import pytest
import quimb.tensor as qtn
from bp_basis import _dual, solve, weighted_sum
from complex_bench import loop_sum, rotated
from grid_cases import order_for
from k_chi import bp_strings
from matched_mps import boundary_mps
from positive_bench import norm_check, sample
from sparse_paths import SparsePathPlan, _swap_reference

from pepsy.bp import LoopSeriesCache


def test_bilinear_dual_and_complex_accumulation():
    u = np.array([1., -1j, .7j])
    v = np.array([0., 1.+1j, 1.])
    a, b = _dual(u, v)
    np.testing.assert_allclose(a @ b.T, np.eye(3), atol=1.e-14)
    np.testing.assert_allclose(np.outer(a[:, 0], b[:, 0]), np.outer(u, v)/(u @ v))
    with pytest.raises(ValueError, match="Degenerate"):
        _dual(np.array([1., 1j]), np.array([1., 1j]))
    np.testing.assert_allclose(weighted_sum([1, 0, 1], u), [-1j, 1+.7j])


@pytest.mark.parametrize("family", ["complex_uniform", "gaussian"])
def test_complex_norm_fusion_and_dense_mps(family):
    template = qtn.TN2D_from_fill_fn(np.ones, 4, 4, 9)
    t, ket = sample(template, 2, family)
    z = t.contract(all, optimize="greedy")
    assert z.real > 0 and abs(z.imag/z.real) < 1.e-12
    assert norm_check(ket, z) < 1.e-12
    plan = SparsePathPlan(t, k=64, order=tuple(t.tensor_map), axis=1)
    assert abs(boundary_mps(t, plan, 81)/z-1) < 1.e-11


@pytest.mark.parametrize("width", [2, 3])
def test_full_loop_sum_on_small_squares(width):
    t, _ = sample(qtn.TN2D_from_fill_fn(np.ones, 2, width, 3), 41, "complex_uniform")
    bp = solve(t)
    z = t.contract(all, optimize="greedy")
    result, _ = loop_sum(t, bp.messages, len(t.ind_map), LoopSeriesCache())
    assert abs(result/z-1) < 1.e-10


def test_degree_eight_includes_disconnected_squares():
    rng = np.random.default_rng(522)
    t = qtn.TN2D_from_fill_fn(lambda shape: rng.random(shape)+1j*rng.random(shape), 2, 4, 2)
    bp = solve(t)
    base, sites = rotated(t, bp.messages)
    result, info = loop_sum(t, bp.messages, 8, LoopSeriesCache())
    # With D=2, every excitation pattern fixes all the edge values.
    total = 0j
    for bits in np.ndindex((2,)*len(t.ind_map)):
        if sum(bits) <= 8:
            word = dict(zip(t.ind_map, bits, strict=True))
            total += np.prod([sites[i][tuple(word[ix] for ix in site.inds)]
                              for i, site in t.tensor_map.items()])
    assert abs(result/(base*total)-1) < 1.e-10
    assert info["terms"] == len(LoopSeriesCache().terms_for(t, 8)) + 1


def test_branch_pruning_keeps_phase_and_vacuum():
    t, _ = sample(qtn.TN2D_from_fill_fn(np.ones, 4, 4, 3), 19, "complex_uniform")
    bp = solve(t)
    exact = t.contract(all, optimize="greedy")
    for k in (1, 64, 243):
        p = SparsePathPlan(t, k=k, chi=9, b=27, order=tuple(t.tensor_map), axis=1, beam=1024)
        raw = p.contract(t, messages=bp.messages)
        phase, exponent = p.contract(t, messages=bp.messages, strip_exponent=True, incremental=True)
        assert abs(phase) == pytest.approx(1.)
        assert abs(phase * 10.**exponent / raw - 1.) < 1.e-11
        if k != 64:
            ref = bp.contract() if k == 1 else exact
            assert abs(raw/ref - 1.) < 1.e-10
            assert abs(bp_strings(t, p, bp.messages)[0]/ref-1.) < 1.e-10


def test_centered_gaussian_pivoted_full_capacity():
    t, _ = sample(qtn.TN2D_from_fill_fn(np.ones, 6, 6, 3), 0, "gaussian")
    z = t.contract(all, optimize="greedy")
    plan = SparsePathPlan(t, k=2187, chi=27, b=81, order=order_for(6), axis="spatial")
    assert abs(plan.contract(t, basis="original", pivot=True)/z-1) < 1.e-10
    assert abs(bp_strings(t, plan, None)[0]/z-1) < 1.e-10
    with pytest.raises(ValueError, match="full projection"):
        plan.contract(t, basis="original", pivot=True, incremental=True)
    with pytest.raises(ValueError, match="exceeds"):
        _swap_reference([], 3, 1)
    with pytest.raises(ValueError, match="real"):
        SparsePathPlan(t, k=2, b=2, refit=True, order=order_for(6)).contract(t)
