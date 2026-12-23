"""Independent checks for absolute transition scores and two sparse budgets."""
import numpy as np
import pytest
from bp_basis import solve
from grid_cases import networks, order_for
from k_chi import bp_strings, summarize
from matched_3d import draw, random_template
from path_segments import Segments
from sparse_paths import SparsePathPlan, _cap_states, _cores


def _matrix_reference(paths, width, d, chi):
    """Rebuild the complete absolute transfer matrices after each bond."""
    for cut in range(1, width):
        cache = Segments()
        cores = _cores(paths, width, d, cache)
        mats = [np.abs(c.toarray()).reshape(c.shape[0], d, -1).sum(axis=1) for c in cores]
        left = np.ones(1)
        for mat in mats[:cut]:
            left = left @ mat
        right = np.ones(1)
        for mat in reversed(mats[cut:]):
            right = mat @ right
        mass = left * right
        labels = cache.tails[cut]
        ranked = sorted((key for key in labels if key),
                        key=lambda key: (-mass[labels[key]], key))
        dropped = set(ranked[chi-1:])
        place = d**(width-cut)
        paths = [(key, w) for key, w in paths if key < place or key % place not in dropped]
    return paths


@pytest.mark.parametrize("width,d,n", [(7, 2, 55), (5, 3, 80), (44, 3, 12)])
def test_cap_matches_independent_transfers(width, d, n):
    rng = np.random.default_rng(183)
    if width == 44:
        codes = [d**43 + d**j + j for j in range(n)]
    else:
        codes = rng.choice(np.arange(1, d**width), n, replace=False).tolist()
    paths = list(zip(codes, rng.normal(size=n), strict=True))
    for cap in (1, 2, 4, 8, 16, 100):
        retained, _ = _cap_states(paths, width, d, cap)
        assert retained == _matrix_reference(paths, width, d, cap)
        assert max(c.shape[0] for c in _cores(retained, width, d)) <= cap


def test_shared_signed_prefixes_and_disjoint_future():
    # Two opposite-signed starts share a suffix. Its absolute mass is .27.
    x = [(int(key, 3), v) for key, v in [("101", .14), ("201", -.13), ("110", .21)]]
    assert _cap_states(x, 3, 3, 2)[0] == x[:2]
    # 1100 leaves room for 0011, giving .15 * (1 + 1) > .20.
    y = [(0b1100, .15), (0b1001, .20), (0b0011, 1.)]
    assert _cap_states(y, 4, 2, 2)[0] == [y[0], y[2]]
    assert _cap_states([(0b110, .3), (0b101, .3)], 3, 2, 2)[0] == [(0b101, .3)]
    # Idle is protected. Single-site patterns need no pending state.
    assert _cap_states(y + [(0b1000, .4)], 4, 2, 1)[0] == [(0b1000, .4)]


@pytest.mark.parametrize("bad", [0, -1, True, 1.5])
def test_bad_chi(bad):
    with pytest.raises(ValueError, match="chi"):
        SparsePathPlan(next(networks()), k=12, chi=bad)


@pytest.mark.parametrize("shape", [(6, 6), (3, 3, 3)])
def test_capped_sweeps_and_cache(shape):
    t = draw(random_template(shape, 3), 908)
    is_square = len(shape) == 2
    order = order_for(6) if is_square else tuple(t.tensor_map)
    settings = {"order": order, "axis": "spatial" if is_square else "auto",
                "max_window": 7, "beam": 4096}
    b = solve(t)
    for chi in (1, 4, 8):
        p = SparsePathPlan(t, k=256, chi=chi, **settings)
        v, trace = p.contract(t, messages=b.messages, incremental=True, return_report=True)
        full = p.contract(t, messages=b.messages, incremental=False)
        assert v == pytest.approx(full, rel=1.e-11)
        assert sum(s.chi_cuts for s in trace) > 0
        assert sum(s.chi_dropped for s in trace) > 0
        for s in trace:
            assert not s.unresolved
            assert s.peak_states <= chi
            assert s.retained + s.chi_dropped <= 256
            cap = 1 + (p.d-1) * sum(min(chi, p.d**j) for j in range(s.width))
            assert s.retained <= cap
            if s.width:
                assert s.transitions <= s.retained - 1 + s.width * chi
    plain = SparsePathPlan(t, k=64, **settings)
    uncapped = plain.contract(t, messages=b.messages, incremental=True, return_report=True)
    loose = SparsePathPlan(t, k=64, chi=64, **settings)
    assert loose.contract(t, messages=b.messages, incremental=True, return_report=True) == uncapped


def test_complete_assignment_baseline_and_summary():
    t = next(networks())
    b = solve(t)
    for k, expected in [(1, b.contract()), (4096, t.contract(all, optimize="greedy"))]:
        plan = SparsePathPlan(t, k=k, axis="spatial", order=order_for(6))
        v, info = bp_strings(t, plan, b.messages)
        assert v == pytest.approx(expected, rel=1.e-11)
        assert info["retained"] <= k
    row = {"case": "small", "method": "bp", "k": None, "chi": None,
           "err": .01, "peak_mib": 1., "total_ms": 2., "sweep_ms": 1.}
    row.update(dict.fromkeys(["retained", "states", "transitions", "chi_dropped",
                              "chi_cuts", "unresolved", "terms"]))
    result, = summarize([row, row])
    assert result["transitions"] is None and result["rmse_pct"] == pytest.approx(1.)
