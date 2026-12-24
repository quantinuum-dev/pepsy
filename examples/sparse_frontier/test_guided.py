"""Check correlated ranking and trial orders against independently contracted cuts."""
import csv
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from bp_basis import solve
from complex_bench import rotated
from grid_cases import networks, order_for
from guided import _absorb, _environment, _project, _Table, guided_strings
from k_chi import bp_strings
from matched_3d import draw, random_template
from positive_bench import sample
from sparse_paths import SparsePathPlan

from pepsy.boundary import PatchContract


def test_signed_merge_then_project_with_missing_suffix():
    left = _Table(("a",), np.array([0, 1]), np.array([1., -1.]))
    # The large paths to label 1 cancel. Label 3 has the best continuation.
    data = np.array([[1., 10., 2., 1j], [0., 10., 0., 0.]])
    table, branches = _absorb(left, ("a", "b", "c"), data.reshape(2, 2, 2), sorted, 2)
    assert branches == 8
    np.testing.assert_array_equal(table.weights, [1., 0., 2., 1j])
    right = _Table(("b", "c"), np.array([3, 0]), np.array([-4j, 1.]))
    np.testing.assert_array_equal(_environment(table, right), [.25, 0., 0., 1.])
    np.testing.assert_array_equal(_environment(table, replace(right, approximate=True)),
                                  [.25, .25, .25, 1.])
    kept, scale, loss = _project(table, right, 2, 1.)
    assert scale == 1. and loss == 0.
    np.testing.assert_array_equal(kept.keys, [0, 3])
    np.testing.assert_array_equal(kept.weights, [1., 1j])
    assert _project(table, right, 2, 0.)[2] == pytest.approx(.8)


@pytest.mark.parametrize("family", ["lognormal", "complex_uniform"])
@pytest.mark.parametrize("ranking", ["magnitude", "environment"])
def test_every_trial_against_dense_remaining_network(family, ranking):
    tn, _ = sample(random_template((3, 3), 3), 35, family)
    bp = solve(tn)
    plan = SparsePathPlan(tn, order=tuple(tn.tensor_map), axis=1, k=4)
    z, trace = guided_strings(tn, plan, bp.messages, ranking=ranking, window=4,
                              env_k=3**4, cost_weight=.001)
    runner = PatchContract(
        [(tid,) for tid in plan.order], boundary="frontier",
        frontier_options=dict(basis="bp", max_states=plan.k, ranking=ranking,
                              window=4, env_k=3**4, cost_weight=.001),
    )
    value, report = runner.contract(tn, messages=bp.messages, return_report=True)
    assert value == pytest.approx(z, rel=1.e-11)
    for step, row in zip(report.frontier_steps, trace, strict=True):
        assert step.step == row[0].tid
        for proposal, oracle in zip(step.trials, row, strict=True):
            assert (proposal.step, proposal.width, proposal.branches) == (
                oracle.tid, oracle.width, oracle.branches)
            assert proposal.loss == pytest.approx(oracle.loss, rel=1.e-10, abs=1.e-14)
    base, sites = rotated(tn, bp.messages)
    labels = {ix: n for n, ix in enumerate(tn.ind_map)}
    legs = {i: [labels[ix] for ix in t.inds] for i, t in tn.tensor_map.items()}
    remaining = list(tn.tensor_map)
    before, left = [], np.array(1.)
    assert any(len(row) > 1 for row in trace)
    for row in trace:
        assert row[0].objective == min(s.objective for s in row)
        for trial in row:
            tid = trial.tid
            assert tid in remaining[:4]
            cut = sorted(set(before) ^ set(legs[tid]))
            assert len(cut) == trial.width <= 4
            prefix = np.einsum(left, before, sites[tid], legs[tid], cut)
            # Contract all unprocessed sites from scratch, independently of
            # the sparse routing, suffix cache and adaptive schedule.
            args = [a for i in remaining if i != tid for a in (sites[i], legs[i])]
            right = np.einsum(*args, cut, optimize="greedy") if args else np.array(1.)
            mass = abs(prefix * right).ravel()
            score = abs(prefix).ravel()
            if ranking == "environment":
                score *= abs(right).ravel()**.8
            drop = np.argsort(-score[1:])[plan.k-1:] + 1
            loss = mass[drop].sum() / mass.sum()
            assert trial.loss == pytest.approx(loss, rel=1.e-10, abs=1.e-14)
            assert trial.objective == pytest.approx(loss + .001*trial.branches /
                                                   max(t.branches for t in row))
            if trial == row[0]:
                chosen = prefix.copy().reshape(-1)
                chosen[drop] = 0.
                next_left, next_cut = chosen.reshape(prefix.shape), cut
        remaining.remove(row[0].tid)
        before, left = next_cut, next_left
    assert not remaining
    assert z == pytest.approx(base * left.item(), rel=1.e-11)


@pytest.mark.parametrize("shape", [(3, 4), (2, 2, 2)])
def test_unpruned_exponent_and_bp_vacuum(shape):
    t = draw(random_template(shape, 2), 64)
    copies = [x.copy() for x in t.arrays]
    bp = solve(t)
    refs = (bp.contract(), t.contract(all, optimize="greedy"))
    t.exponent = -3.
    for k, ref in zip((1, 256), refs, strict=True):
        plan = SparsePathPlan(t, k=k, order=tuple(t.tensor_map), max_window=6)
        for w in (1, 4):
            z, trace = guided_strings(t, plan, bp.messages, window=w, env_k=3)
            assert z == pytest.approx(ref * 1.e-3, rel=1.e-11)
            assert sorted(row[0].tid for row in trace) == sorted(t.tensor_map)
            assert max(s.retained for row in trace for s in row) <= k
    for old, new in zip(copies, t.arrays, strict=True):
        np.testing.assert_array_equal(old, new)


def test_zero_alpha_and_adaptive_replay():
    t = next(networks())
    bp = solve(t)
    p = SparsePathPlan(t, order=order_for(6), axis="spatial", k=64)
    baseline, _ = bp_strings(t, p, bp.messages)
    assert guided_strings(t, p, bp.messages, alpha=0.)[0] == pytest.approx(baseline, rel=1.e-13)
    z, trace = guided_strings(t, p, bp.messages, window=3, ranking="magnitude")
    order = tuple(row[0].tid for row in trace)
    assert order != p.order and max(row[0].width for row in trace) <= 7
    replay = SparsePathPlan(t, order=order, axis="spatial", k=64, max_window=7)
    assert bp_strings(t, replay, bp.messages)[0] == pytest.approx(z, rel=1.e-13)
    assert guided_strings(t, p, bp.messages, window=3, ranking="magnitude") == (z, trace)


@pytest.mark.parametrize("bad", [{"alpha": -1}, {"alpha": 1.5}, {"window": 0},
                                 {"cost_weight": np.inf}, {"env_k": True}, {"ranking": "unknown"}])
def test_invalid_options(bad):
    t = next(networks())
    p = SparsePathPlan(t, k=8, order=order_for(6))
    with pytest.raises(ValueError):
        guided_strings(t, p, **bad)


def test_benchmark_pairing(tmp_path):
    # The standalone driver initializes lazy contraction before the first BP
    # solve. Exercise that startup order independently of prior test caches.
    script = Path(__file__).with_name("guided_bench.py")
    csv_path = tmp_path / "guided.csv"
    subprocess.run([sys.executable, script, "--quick", "--output", csv_path], check=True)
    with csv_path.open() as f:
        rows = list(csv.DictReader(f))
    assert {r["method"] for r in rows} == {"A", "B", "C", "D", "loops6", "BP"}
    assert len({(r["exact"], r["bp_ms"]) for r in rows}) == 1
    full = [abs(float(r["relative_error"])) for r in rows if r["k"] == "16"]
    assert len(full) == 4 and max(full) < 1.e-12
