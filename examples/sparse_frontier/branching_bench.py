"""Compare bounded branching to the original suffix sweep at fixed K and chi."""
from collections import defaultdict
from functools import partial
from itertools import product

import numpy as np
from bp_basis import solve
from grid_cases import networks, order_for, write
from k_chi import BEAM, bp_strings, dense, peak_mib
from matched_3d import draw, random_template, timed
from sparse_paths import SparsePathPlan


def contract(tn, plan, bp):
    v, reports = plan.contract(tn, messages=bp.messages, incremental=True, return_report=True)
    for s in reports:
        assert s.retained + s.chi_dropped + s.branch_dropped <= plan.k
        assert s.peak_states <= plan.chi and s.pending <= plan.beam
        if plan.b is not None:
            assert s.max_outgoing <= plan.b
            assert s.transitions <= s.width * plan.chi * plan.b
        else:
            assert not s.branching_rows and not s.branch_dropped
    stats = {field: max(getattr(s, field) for s in reports) for field in
             ("retained", "peak_states", "transitions", "max_outgoing", "branching_rows")}
    stats.update({field: sum(getattr(s, field) for s in reports) for field in
                  ("chi_dropped", "branch_dropped", "unresolved", "projected", "reused")})
    return v, stats


def evaluate(tn, plan, method, bp):
    if method == "mps":
        v, info = dense(tn, plan, plan.chi)
        return v, {"peak_states": info["states"], "transitions": info["transitions"]}
    if method == "strings":
        return bp_strings(tn, plan, bp.messages)
    return contract(tn, plan, bp)


def study(case, samples, order, axis):
    first = samples[0][1]
    def make(k, chi, b):
        return SparsePathPlan(first, k=k, chi=chi, b=b, order=order, axis=axis,
                              max_window=7, beam=BEAM)

    ks = (256, 1024)
    chis = (8, 16, 32)
    plans = {("suffix" if b is None else "branch", k, chi, b): make(k, chi, b)
             for k, chi, b in product(ks, chis, (None, 2, 4, 8, 16, 32, 96))}
    for chi in chis:
        plans["mps", None, chi, None] = make(256, chi, None)
    for k in ks:
        plans["strings", k, None, None] = make(k, None, None)
    if case == "6x6":
        plans["branch", 4096, 27, 81] = make(4096, 27, 81)
        plans["suffix", 4096, 729, None] = make(4096, 729, None)

    b0 = solve(first)
    for spec in (("mps", None, 8, None), ("strings", 256, None, None),
                 ("suffix", 256, 8, None), ("branch", 256, 8, 16)):
        evaluate(first, plans[spec], spec[0], b0)
    rng = np.random.default_rng(290)
    rows, jobs = [], list(plans)
    for seed, t in samples:
        exact = float(t.contract(all, optimize="greedy"))
        bp, bp_ms = timed(solve, t)
        rng.shuffle(jobs)
        for spec in jobs:
            method, k, chi, b = spec
            (v, info), ms = timed(evaluate, t, plans[spec], method, bp)
            err = float(v / exact - 1.)
            assert np.isfinite(err)
            if k == 4096:
                assert not info["chi_dropped"] and not info["branch_dropped"]
                assert abs(err) < 1.e-11
            rows.append({"case": case, "seed": seed, "method": method, "k": k, "chi": chi,
                         "b": b, "exact": exact, "value": v, "relative_error": err,
                         "sweep_ms": ms, "total_ms": ms + (bp_ms if method != "mps" else 0.),
                         "peak_mib": None, **{key: info.get(key) for key in (
                             "retained", "peak_states", "transitions", "max_outgoing",
                             "branching_rows", "chi_dropped", "branch_dropped", "unresolved",
                             "projected", "reused")}})
        print(case, seed, "done", flush=True)
    # Trace allocations separately, once per configuration on a fixed input.
    for row in rows[:len(jobs)]:
        spec = tuple(row[k] for k in ("method", "k", "chi", "b"))
        call = partial(evaluate, first, plans[spec], spec[0])
        row["peak_mib"] = peak_mib(call, first, spec[0] != "mps", row["value"])
    return rows


def summarize(rows):
    groups = defaultdict(list)
    keys = ("case", "method", "k", "chi", "b")
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    summaries = []
    for spec, group in groups.items():
        errs = np.array([row["relative_error"] for row in group])
        result = dict(zip(keys, spec, strict=True))
        result.update(samples=len(group), rmse_pct=100*np.sqrt(np.mean(errs**2)),
                      worst_pct=100*max(abs(errs)), peak_mib=group[0]["peak_mib"])
        for key in ("total_ms", "sweep_ms", "retained", "peak_states", "transitions",
                    "max_outgoing", "branching_rows", "chi_dropped", "branch_dropped",
                    "unresolved", "projected", "reused"):
            values = [row[key] for row in group if row[key] is not None]
            result[key] = np.median(values) if key.endswith("_ms") else max(values, default=None)
        summaries.append(result)
    return sorted(summaries, key=lambda r: tuple(r[k] or 0 for k in keys))


def main():
    rows = study("6x6", list(enumerate(networks())), order_for(6), "spatial")
    write("branching.csv", rows)
    write("branching_summary.csv", summarize(rows))
    cube = random_template((3, 3, 3), 3)
    samples = [(s, draw(cube, s)) for s in range(900, 905)]
    rows += study("3x3x3", samples, tuple(cube.tensor_map), "auto")
    write("branching.csv", rows)
    write("branching_summary.csv", summarize(rows))
    print(len(rows), "runs,", sum(r["unresolved"] or 0 for r in rows), "unresolved steps")


if __name__ == "__main__":
    main()
