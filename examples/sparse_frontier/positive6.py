"""Paired 6 by 6 positive single-layer contractions with cached paths."""

import argparse
import csv
from collections import defaultdict
from functools import cache
from itertools import product
from math import fsum, inf
from time import perf_counter

import cotengra as ctg
import numpy as np
from bp_basis import solve
from evenbly import BondExpansion
from grid_cases import order_for
from matched_3d import loop, random_template, timed
from positive_bench import sample, warm_loop_dispatch

from pepsy.boundary import PatchContract
from pepsy.bp import LoopSeriesCache, PNESeamProjector, sliding_partitioned_expand


def layouts(grid):
    """Fixed before sampling. Neither layout uses the tensor values."""
    def h(i, j):
        return grid.bond((i, j), (i, j+1))

    def v(i, j):
        return grid.bond((i, j), (i+1, j))

    sides = (h(0, 2), h(5, 2), v(2, 0), v(2, 5))
    return {
        "pne4": sides,
        "pne7": (*sides, h(2, 2), v(1, 1), v(3, 4)),
        "center7": (*(h(i, 2) for i in range(6)), v(2, 2)),
    }


def first_omitted(grid, cuts):
    """Minimum excited edges and multiplicity with all cuts forced into Q."""
    # Track incident excitations already chosen at future vertices. A BP
    # fixed point forbids degree one when the last incident edge is decided.
    ids = {tid: i for i, tid in enumerate(grid.tensor_map)}
    ports = [[] for _ in ids]
    for ix, pair in grid.ind_map.items():
        i, j = sorted(ids[tid] for tid in pair)
        ports[i].append((j-i, (1,) if ix in cuts else (0, 1)))
    width = max(step for neighbors in ports for step, _ in neighbors)

    @cache
    def visit(i, incoming):
        if i == len(ports):
            return 0, 1
        best, count = inf, 0
        for mask in product(*(choices for _, choices in ports[i])):
            added = sum(mask)
            if incoming[0] + added == 1:
                continue
            tail = [*incoming[1:], 0]
            for (step, _), bit in zip(ports[i], mask, strict=True):
                tail[step-1] += bit
            degree, ways = visit(i+1, tuple(tail))
            if degree + added < best:
                best, count = degree + added, ways
            elif degree + added == best:
                count += ways
        return best, count

    return visit(0, (0,)*width)


def optimizer():
    return ctg.RandomGreedyOptimizer(max_repeats=256, seed=25, parallel=False)


def seam_estimate(tn, messages, width):
    """Separate control with one product projector across each entire row seam."""
    layers = [[next(iter(tn.tag_map[tn.site_tag(i, j)])) for j in range(6)] for i in range(6)]
    caps = {}
    for i in range(1, 6):
        left, right = {}, {}
        for j in range(6):
            ix = tn.bond((i-1, j), (i, j))
            left[ix] = messages[ix, layers[i-1][j]]
            right[ix] = messages[ix, layers[i][j]]
        caps[i] = PNESeamProjector(left, right)
    return sliding_partitioned_expand(tn, layers, projectors=caps, max_width=width).estimate


def run(seeds, *, budgets=(64, 256, 1024), repeats=1):
    grid = random_template((6, 6), 3)
    cuts = layouts(grid)
    start = perf_counter()
    refs = {name: BondExpansion(grid, bonds, optimizer) for name, bonds in cuts.items()}
    print(f"Tree search for exact and PNE controls: {perf_counter()-start:.3f} s")
    ref = refs["pne7"]
    print("Exact tree FLOPs / largest intermediate", ref.paths[None].total_flops(),
          ref.paths[None].max_size())
    for name, plan in refs.items():
        paths = [plan.paths[ix] for ix in plan.cuts]
        print(name, "tree FLOPs / largest intermediate", sum(t.total_flops() for t in paths),
              max(t.max_size() for t in paths))
        print(name, "first possible omitted degree / multiplicity", first_omitted(grid, plan.cuts))

    patches = [(i,) for i in order_for(6)]
    plans = {f"{basis}{k}": PatchContract(
        patches, boundary="frontier", frontier_options=dict(basis=basis, max_states=k))
        for basis in ("bp", "gram") for k in budgets}
    raw = PatchContract(patches, boundary="frontier",
                        frontier_options=dict(max_states=256, lookahead=.8))
    cache = LoopSeriesCache()
    order = np.random.default_rng(8313)

    def methods(tn, bp):
        return {
            "exact": lambda: ref.exact(tn),
            "raw256": lambda: raw.contract(tn),
            "bp": lambda: float(bp.contract()),
            "loops8": lambda: loop(tn, bp, 8, cache)[0],
            **{key: lambda p=p: p.estimate(tn, bp.messages) for key, p in refs.items()},
            "seam4": lambda: seam_estimate(tn, bp.messages, 4),
            **{key: lambda p=p: p.contract(tn, messages=bp.messages) for key, p in plans.items()},
        }

    warm = sample(grid, 10000, "uniform")[0]
    for f in methods(warm, solve(warm)).values():
        f()
    for seed in seeds:
        for family in ("uniform", "lognormal"):
            tn = sample(grid, seed, family)[0]
            bp, setup = timed(solve, tn)
            jobs = methods(tn, bp)
            results = defaultdict(list)
            for _ in range(repeats):
                for key in order.permutation(list(jobs)):
                    results[key].append(timed(jobs[key]))
            exact = results["exact"][0][0]
            if not np.isfinite(exact) or exact <= 0:
                raise ValueError("Expected a positive exact scalar")
            for key in jobs:
                values, times = zip(*results[key], strict=True)
                if not np.isfinite(values).all() or not np.allclose(values, values[0], atol=0., rtol=1.e-12):
                    raise ValueError(f"Invalid or inconsistent estimates for {key}")
                elapsed = float(np.median(times))
                total = elapsed if key in ("exact", "raw256") else elapsed + setup
                yield dict(family=family, seed=seed, method=key, value=values[0], exact=exact,
                           relative_error=values[0]/exact - 1., bp_ms=setup, eval_ms=elapsed,
                           total_ms=total, iterations=bp.iterations, residual=bp.max_mdiff)


def summarize(rows):
    for family in ("uniform", "lognormal"):
        group = [r for r in rows if r["family"] == family]
        ref = {r["seed"]: abs(r["relative_error"]) for r in group if r["method"] == "pne7"}
        print(family, len(ref), "samples. Median BP ms", np.median([r["bp_ms"] for r in group]))
        for method in dict.fromkeys(r["method"] for r in group):
            selected = [r for r in group if r["method"] == method]
            errors = np.array([abs(r["relative_error"]) for r in selected])
            wins = sum(abs(r["relative_error"]) < ref[r["seed"]] for r in selected)
            rmse = (fsum(errors**2)/len(errors))**.5
            ms = np.median([r["eval_ms"] for r in selected])
            total = np.median([r["total_ms"] for r in selected])
            print(f"{method:10} RMSE {rmse:.6g}  max {max(errors):.6g}  "
                  f"wins vs PNE7 {wins:2}  eval {ms:.3f}  total {total:.3f} ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--output", help="Optional CSV path")
    args = parser.parse_args()
    if min(args.samples, args.repeats) < 1:
        parser.error("samples and repeats must be positive")
    warm_loop_dispatch()
    rows = list(run(range(args.start, args.start + args.samples), repeats=args.repeats))
    if args.output:
        with open(args.output, "w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    summarize(rows)
