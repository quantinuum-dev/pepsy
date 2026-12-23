"""Paired ranking and refit study for the branching sparse MPS prototype."""
from collections import defaultdict
from itertools import product

import numpy as np
from bp_basis import solve
from grid_cases import networks, order_for, write
from matched_3d import draw, random_template, timed
from sparse_paths import SparsePathPlan


def study(case, samples, order, axis):
    first = samples[0][1]
    plans = {}
    for (chi, b), ranking, refit in product(((8, 8), (16, 16), (32, 96)),
                                           ("magnitude", "gram"), (False, True)):
        method = ranking + ("_refit" if refit else "")
        plans[chi, b, method] = SparsePathPlan(
            first, k=256, candidate_k=512, chi=chi, b=b, beam=4096, ranking=ranking,
            refit=refit, order=order, axis=axis, max_window=7)
    warm = solve(first)
    for (chi, _, _), plan in plans.items():
        if chi == 16:
            plan.contract(first, messages=warm.messages, incremental=True)
    jobs = list(plans)
    rng = np.random.default_rng(962)
    rows = []
    for seed, t in samples:
        exact = float(t.contract(all, optimize="greedy"))
        bp, bp_ms = timed(solve, t)
        rng.shuffle(jobs)
        for chi, b, method in jobs:
            plan = plans[chi, b, method]
            (v, trace), ms = timed(plan.contract, t, messages=bp.messages,
                                   incremental=True, return_report=True)
            for step in trace:
                assert step.retained + step.chi_dropped + step.branch_dropped <= plan.k
                assert step.peak_states <= chi and step.max_outgoing <= b
                assert step.pending <= plan.beam and step.transitions <= step.width * chi * b
                assert step.error2_after <= step.error2_before + 1.e-12
            assert np.isfinite(v)
            rows.append(dict(case=case, seed=seed, k=plan.k, candidate_k=plan.candidate_k,
                             chi=chi, b=b, method=method, exact=exact, value=v,
                             relative_error=v / exact - 1., sweep_ms=ms, total_ms=ms+bp_ms,
                             peak_states=max(s.peak_states for s in trace),
                             peak_transitions=max(s.transitions for s in trace),
                             **{key: sum(getattr(s, key) for s in trace) for key in
                                ("refit_updates", "error2_before", "error2_after", "pool_dropped",
                                 "chi_dropped", "branch_dropped", "unresolved")}))
        print(case, seed, "done", flush=True)
    return rows


def summarize(rows):
    groups = defaultdict(list)
    keys = ("case", "k", "candidate_k", "chi", "b", "method")
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    summaries = []
    for spec, group in sorted(groups.items()):
        base = groups[(*spec[:-1], "magnitude")]
        assert [r["seed"] for r in group] == [r["seed"] for r in base]
        errs = np.array([r["relative_error"] for r in group])
        delta = np.abs([r["relative_error"] for r in base]) - abs(errs)
        before = sum(r["error2_before"] for r in group)
        after = sum(r["error2_after"] for r in group)
        result = dict(zip(keys, spec, strict=True))
        result.update(samples=len(group), rmse_pct=100*np.sqrt(np.mean(errs**2)),
                      worst_pct=100*max(abs(errs)), wins=sum(delta > 1.e-12),
                      losses=sum(delta < -1.e-12), total_ms=np.median([r["total_ms"] for r in group]),
                      local_reduction_pct=100*(1.-after/before) if before else None,
                      unresolved=sum(r["unresolved"] for r in group))
        summaries.append(result)
    return summaries


def main():
    rows = study("6x6", list(enumerate(networks())), order_for(6), "spatial")
    cube = random_template((3, 3, 3), 3)
    samples = [(s, draw(cube, s)) for s in range(900, 905)]
    rows += study("3x3x3", samples, tuple(cube.tensor_map), "auto")
    write("gram.csv", rows)
    write("gram_summary.csv", summarize(rows))
    print(len(rows), "runs,", sum(r["unresolved"] for r in rows), "unresolved steps")


if __name__ == "__main__":
    main()
