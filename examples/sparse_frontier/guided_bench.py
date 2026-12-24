"""Compare fixed/adaptive BP + K sweeps with and without environment ranking."""
import argparse
import csv
from collections import defaultdict

import numpy as np
import quimb.tensor as qtn
from bp_basis import solve
from grid_cases import order_for
from guided import guided_strings
from k_chi import bp_strings
from matched_3d import draw, loop, random_template, timed
from positive_bench import sample, warm_loop_dispatch
from sparse_paths import SparsePathPlan

from pepsy.boundary import PatchContract
from pepsy.bp import LoopSeriesCache


def run_method(tn, plan, messages, method):
    if method == "A":
        return bp_strings(tn, plan, messages)[0], plan.order, len(plan.order)
    value, trace = guided_strings(
        tn, plan, messages, window=1 if method == "B" else 3,
        ranking="magnitude" if method == "C" else "environment",
    )
    return value, tuple(row[0].tid for row in trace), sum(map(len, trace))


def study(case, template, inputs, budgets=(64, 256), *, saved=False, degree=6, extra=()):
    """Use identical inputs, BP messages, reference and base order within a pair."""
    order = tuple(order_for(6)) if saved else tuple(
        next(iter(template.tag_map[template.site_tag(*p)])) for p in sorted(template.gen_site_coos())
    )
    plans = {k: SparsePathPlan(template, k=k, order=order, max_window=7,
                              axis="spatial" if saved else "auto") for k in (*budgets, *extra)}
    # A layer sweep avoids the large intermediate from greedy on the 4³ cube.
    ref = PatchContract([(i,) for i in order], boundary="exact", optimize="greedy")
    cache = LoopSeriesCache()
    jobs = [(k, m) for k in budgets for m in "ABCD"]
    jobs.extend((k, "A") for k in extra)
    rng = np.random.default_rng(812)
    for j, (seed, t) in enumerate(inputs):
        if j == 0:
            warm = solve(t)
            loop(t, warm, degree, cache)
            for k, method in jobs:
                run_method(t, plans[k], warm.messages, method)
        exact = float(ref.contract(t))
        bp, setup = timed(solve, t)
        common = dict(case=case, seed=seed, exact=exact, bp_ms=setup)
        v, elapsed = timed(bp.contract)
        yield dict(**common, method="BP", k=0, value=v,
                   relative_error=v/exact-1., total_ms=setup+elapsed, moved=0, trials=0)
        (v, _), elapsed = timed(loop, t, bp, degree, cache)
        yield dict(**common, method=f"loops{degree}", k=0, value=v,
                   relative_error=v/exact-1., total_ms=setup+elapsed, moved=0, trials=0)
        rng.shuffle(jobs)
        for k, method in jobs:
            (v, chosen, trials), elapsed = timed(run_method, t, plans[k], bp.messages, method)
            moved = sum(i != j for i, j in zip(order, chosen, strict=True))
            yield dict(**common, method=method, k=k, value=v, relative_error=v/exact-1.,
                       total_ms=setup+elapsed, moved=moved, trials=trials)


def benchmark(quick=False):
    warm_loop_dispatch()
    if quick:
        tiny = random_template((3, 3), 2)
        yield from study("tiny", tiny, [(31, draw(tiny, 31))], budgets=(4, 16))
        return
    # Spending the guide's work on more forward states is a useful control.
    extra = (128, 512, 1024)
    for side, d, kind in ((6, 3, "flat"), (4, 9, "norm")):
        grid = random_template((side, side), d)
        for family in ("uniform", "lognormal"):
            inputs = ((s, sample(grid, s, family)[0]) for s in range(12))
            yield from study(f"{kind}_{family}", grid, inputs, saved=side == 6,
                             degree=8, extra=extra)
    cube = random_template((3, 3, 3), 3)
    yield from study("cube_uniform", cube, ((s, draw(cube, s)) for s in range(900, 905)),
                     extra=extra)
    ising = qtn.TN3D_classical_ising_partition_function(4, 4, 4, beta=.22)
    for site in ising.tensors:
        if not isinstance(site.data, np.ndarray):
            site.modify(data=site.data.compute())
    yield from study("cube_ising", ising, ((r, ising.copy()) for r in range(3)), extra=extra)


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["case"], row["k"], row["method"]].append(row)
    for (case, k, method), group in sorted(groups.items()):
        errors = np.array([r["relative_error"] for r in group])
        yield dict(case=case, k=k, method=method, samples=len(group),
                   rmse_pct=100*np.mean(errors**2)**.5, worst_pct=100*max(abs(errors)),
                   median_ms=np.median([r["total_ms"] for r in group]),
                   changed=sum(bool(r["moved"]) for r in group))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", help="Optional CSV path for per-input results")
    parser.add_argument("--quick", action="store_true", help="Run a single 3x3 check")
    args = parser.parse_args()
    rows = list(benchmark(args.quick))
    if args.output:
        with open(args.output, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    for row in summarize(rows):
        print("{case:16} {k:4} {method:7} {samples:2} RMSE {rmse_pct:.5g}% "
              "worst {worst_pct:.5g}% {median_ms:.3g} ms  reordered {changed}".format(**row))
