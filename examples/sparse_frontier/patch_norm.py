"""Replay the 4x4 PEPS norm comparison with the public PatchContract API."""

import argparse

import numpy as np
from bp_basis import solve
from matched_3d import loop, random_template
from positive_bench import sample, warm_loop_dispatch

from pepsy.boundary import PatchContract
from pepsy.bp import LoopSeriesCache


def compare(family, seeds, *, k=256, window=1):
    grid = random_template((4, 4), 9)
    patches = [(tid,) for tid in grid.tensor_map]
    plans = {
        basis: PatchContract(
            patches, boundary="frontier",
            frontier_options=dict(norm="2norm", basis=basis, max_states=k, window=window),
        )
        for basis in ("bp", "parity", "gram")
    }
    cache = LoopSeriesCache()
    errors = {name: [] for name in (*plans, "loops8")}
    for seed in seeds:
        fused, ket = sample(grid, seed, family)
        state = ket.contract(all, optimize="greedy").data
        exact = np.vdot(state, state)
        # Share the converged fixed point and the same independently built
        # fused network with loop series. Each patch plan takes the ket.
        bp = solve(fused)
        for name, plan in plans.items():
            value = plan.contract(ket, messages=bp.messages)
            errors[name].append(abs(value/exact - 1.))
        value, _ = loop(fused, bp, 8, cache)
        errors["loops8"].append(abs(value/exact - 1.))
    return {name: 100*np.sqrt(np.mean(np.square(values))) for name, values in errors.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=0, help="First seed, use 100 for held-out inputs")
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--k", type=int, default=256)
    parser.add_argument("--window", type=int, default=1)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    warm_loop_dispatch()
    for family in ("uniform", "lognormal"):
        results = compare(family, range(args.start, args.start + args.samples),
                          k=args.k, window=args.window)
        print(family, "relative RMSE", *(f"{name}={e:.6g}%" for name, e in results.items()))
