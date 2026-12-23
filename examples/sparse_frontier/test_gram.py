"""Dense, signed references for Gram ranking and scalar compensation."""
import numpy as np
import pytest
from bp_basis import solve
from branching import compile_paths
from dense_reference import decode
from gram import _flat, _scores, _suffixes, project
from grid_cases import networks, order_for
from matched_3d import draw, random_template
from path_segments import Segments
from sparse_paths import SparsePathPlan


def _dense(cores, d):
    vector = np.ones((1, 1))
    for core in cores:
        vector = (core.T @ vector.T).T.reshape(-1, core.shape[1] // d)
    return vector.ravel()


def _reference(paths, width):
    c = np.zeros(3**width)
    c[0] = 1.
    for word, weight in paths:
        c[word] = weight
    return decode(c, width)


def test_deletion_scores_match_every_dense_removal():
    paths = list(enumerate(np.random.default_rng(46).normal(size=80) / 2, 1))
    graph = Segments()
    target, *_ = compile_paths(paths, 4, 3, None, 81, graph)
    flat = _flat(target, 3)
    scores = _scores(target, flat, _suffixes(flat, target), graph, 3)
    y = _reference(paths, 4)
    for i, (word, _) in enumerate(paths):
        change = y - _reference(paths[:i]+paths[i+1:], 4)
        assert scores[word] == pytest.approx(change @ change, rel=1.e-12)


def test_gram_promotes_shorter_pattern_with_free_suffix():
    # The short coefficient .15 also contributes to 1111, so deleting
    # it costs 2*(.15)^2 > (.20)^2 in squared norm.
    paths = [(0b1100, .15), (0b1001, -.20), (0b0011, 1.)]
    def selected(ranking):
        return dict(project(paths, 4, 2, 3, 8, 8, None, ranking, False)[1])
    assert selected("magnitude") == {3: 1., 9: -.20}
    assert selected("gram") == {3: 1., 12: .15}


def test_single_removed_weight_projects_onto_live_neighbors():
    q, r, p = .4, -.5, .1
    paths = [(2, q), (1, r), (3, p)]
    cores, kept, *_, fit = project(paths, 2, 2, 3, 4, 4, None, "gram", True)
    # In the 10,01,11 sector the target is (q,r,q*r+p).
    # Update q with r frozen, then r using the already corrected q.
    new_q = q + p*r / (1+r*r)
    new_r = r + (q*r+p - new_q*r)*new_q / (1+new_q**2)
    assert dict(kept) == pytest.approx({2: new_q, 1: new_r})
    assert fit.updates == 2 and fit.before == pytest.approx(p*p)
    assert fit.after < fit.before
    np.testing.assert_allclose(_dense(cores, 2), [1., new_r, new_q, new_q*new_r])


def test_full_coordinate_sweep_matches_repeated_dense_projections():
    paths = list(enumerate(np.random.default_rng(873).normal(size=80) / 2, 1))
    cache = Segments()
    args = (paths, 4, 3, 45, 7, 8, cache, "gram")
    _, initial, *_ = project(*args, False)
    weights = dict(initial)
    y = _reference(paths, 4)
    for key in sorted(weights, key=cache.pivots.get):
        current = _reference(weights.items(), 4)
        unit = {**weights, key: weights[key] + 1.}
        direction = _reference(unit.items(), 4) - current
        weights[key] += ((y-current) @ direction) / (direction @ direction)
    _, fitted, *_ = project(*args, True)
    assert dict(fitted) == pytest.approx(weights, abs=1.e-13)


@pytest.mark.parametrize("ranking", ["gram", "magnitude"])
@pytest.mark.parametrize("chi,b", [(4, 3), (12, 16), (4, 1)])
def test_signed_refit_preserves_graph_cache_and_matches_dense_error(ranking, chi, b):
    paths = list(enumerate(np.random.default_rng(84).normal(size=242) / 3, 1))
    args = (paths, 5, 3, 72, chi, b)
    cache = Segments()
    raw, initial, *_ = project(*args, cache, ranking, False)
    pivots = cache.pivots.copy()
    saved = _dense(raw, 3)
    cores, kept, *_, fit = project(*args, cache, ranking, True)
    assert list(dict(kept)) == list(dict(initial))
    assert cache.paths == kept and cache.pivots == pivots
    np.testing.assert_array_equal(_dense(raw, 3), saved)
    np.testing.assert_allclose(_dense(cores, 3), _reference(kept, 5), atol=1.e-13)
    y = _reference(paths, 5)
    assert fit.before == pytest.approx(np.linalg.norm(y-saved)**2)
    assert fit.after == pytest.approx(np.linalg.norm(y-_dense(cores, 3))**2)
    if b > 1:
        assert fit.after < fit.before
    again, *_ = project(*args, cache, ranking, True)
    assert cache.reused == 5
    assert all(c is a for c, a in zip(cores, again, strict=True))


@pytest.mark.parametrize("shape", [(6, 6), (3, 3, 3)])
def test_incremental_refit_matches_full_projection(shape):
    t = draw(random_template(shape, 3), 900)
    square = len(shape) == 2
    p = SparsePathPlan(t, k=128, candidate_k=256, chi=8, b=8, ranking="gram",
                       refit=True, beam=4096, max_window=7,
                       order=order_for(6) if square else tuple(t.tensor_map),
                       axis="spatial" if square else "auto")
    bp = solve(t)
    ref = p.contract(t, messages=bp.messages)
    v, trace = p.contract(t, messages=bp.messages, incremental=True, return_report=True)
    assert v == pytest.approx(ref, rel=1.e-11)
    assert any(s.pool_dropped and s.refit_updates for s in trace)
    assert not any(s.unresolved for s in trace)
    for s in trace:
        assert s.max_outgoing <= 8 and s.peak_states <= 8
        assert s.retained + s.chi_dropped + s.branch_dropped <= 128
        assert s.error2_after <= s.error2_before + 1.e-12


def test_exact_and_vacuum_endpoints():
    t = next(networks())
    bp = solve(t)
    for k, pool, reference in [(2187, 2187, t.contract(all, optimize="greedy")),
                               (1, 128, bp.contract())]:
        p = SparsePathPlan(t, k=k, candidate_k=pool, chi=27, b=81, order=order_for(6),
                           ranking="gram", refit=True, axis="spatial", beam=4096)
        v, trace = p.contract(t, messages=bp.messages, incremental=True, return_report=True)
        assert v == pytest.approx(reference, rel=1.e-11)
        assert not any(s.refit_updates for s in trace)


def test_wide_keys_and_no_full_boundary():
    paths = [(3**45+1, -.07), (3**45, -.2), (1, .5)]
    cores, kept, *_, fit = project(paths, 46, 3, 3, 4, 4, Segments(), "gram", True)
    assert len(cores) == 46 and set(dict(kept)) == {3**45, 1}
    assert fit.after < fit.before


@pytest.mark.parametrize("opts", [{"ranking": "other"}, {"ranking": "gram"}, {"refit": True},
                                  {"b": 4, "refit": "yes"}, {"b": 4, "candidate_k": 7}])
def test_bad_options(opts):
    with pytest.raises(ValueError):
        SparsePathPlan(next(networks()), k=8, **opts)
