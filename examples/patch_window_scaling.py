"""Compare BP sliding windows, full-network PNE, and CMI at moderate sizes."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from itertools import permutations, product
from math import fsum, log, prod
from pathlib import Path
from time import perf_counter

import cotengra as ctg
import numpy as np
from quimb.tensor.belief_propagation import D1BP

from pepsy.boundary import PatchContract
from pepsy.bp import CompressionBudgetError, PNESeamProjector, sliding_partitioned_expand

from patch_window_series import (
    exact_spin_transfer,
    guarded_wynn,
    level_shapes,
    make_model,
    make_network,
    sliding_patches,
)


class CappedRegions:
    """Plan scalar contractions after absorbing rank-one caps into cut legs."""

    def __init__(self, network):
        self.network = network
        self.trees = {}

    def plan(self, region):
        tensors = []
        inputs = []
        labels = {}
        tids = sorted(region)
        for tid in tids:
            tensor = self.network.tensor_map[tid]
            internal, external = [], []
            for axis, ix in enumerate(tensor.inds):
                if region.issuperset(self.network.ind_map[ix]):
                    internal.append(axis)
                else:
                    external.append((axis, ix, tid))
            tensors.append((tensor.data, internal, external))
            inputs.append(
                tuple(
                    labels.setdefault(tensor.inds[a], ctg.get_symbol(len(labels))) for a in internal
                )
            )
        key = tuple(inputs)
        if key not in self.trees:
            sizes = dict.fromkeys(labels.values(), 2)
            self.trees[key] = ctg.array_contract_tree(
                inputs, output=(), size_dict=sizes, optimize="greedy"
            )
        return tensors, self.trees[key]

    @staticmethod
    def evaluate(plan, caps):
        tensors, tree = plan
        arrays = []
        for data, internal, external in tensors:
            if external:
                operands = [data, list(range(data.ndim))]
                for axis, ix, tid in external:
                    operands.extend((caps[ix, tid], [axis]))
                data = np.einsum(*operands, internal)
            arrays.append(data)
        return float(tree.contract(arrays, backend="numpy"))


def prepare_bp(network, sweeps):
    bp = D1BP(
        network,
        messages={
            (ix, tid): np.full(2, 0.5) for ix, tids in network.ind_map.items() for tid in tids
        },
        update="parallel",
        normalize="L1",
        distance="L1",
        local_convergence=False,
        diis=False,
    )
    residual = None
    for _ in range(sweeps):
        residual = float(bp.iterate(tol=1e-12)["max_mdiff"])
    bp.normalize_message_pairs()
    return bp.messages, residual


def box_region_counts(shape, widths, sites):
    """Take Cartesian products of one-dimensional interval counts, then clip."""
    shapes = Counter()
    for width in widths:
        for other, coefficient in tuple(shapes.items()):
            shapes[tuple(map(min, zip(other, width, strict=True)))] -= coefficient
        shapes[width] += 1
    counts = Counter()
    for width, coefficient in shapes.items():
        if not coefficient:
            continue
        intervals = [
            [(range(i, i + w), 1) for i in range(n - w + 1)]
            + [(range(i, i + w - 1), -1) for i in range(1, n - w + 1)]
            for n, w in zip(shape, width, strict=True)
        ]
        for rectangle in product(*intervals):
            ranges, signs = zip(*rectangle, strict=True)
            region = frozenset(sites[p] for p in product(*ranges) if p in sites)
            if region:
                counts[region] += coefficient * prod(signs)
    return {region: weight for region, weight in counts.items() if weight}


def bp_series(shape, sites, network, caps, exact, max_level):
    results = {}
    log_target = log(exact)
    for family in ("complete", "compact"):
        started = perf_counter()
        capped = CappedRegions(network)
        values = {}
        hierarchy = []
        logs = []
        for level in range(max_level + 1):
            widths = level_shapes(shape, level, compact=family == "compact")
            counts = box_region_counts(shape, widths, sites)
            for region in counts.keys() - values.keys():
                plan = capped.plan(region)
                values[region] = (
                    log(capped.evaluate(plan, caps)),
                    int(plan[1].total_flops()),
                    int(plan[1].peak_size()),
                )
            logs.append(fsum(coeff * values[r][0] for r, coeff in counts.items()))
            wynn = guarded_wynn(logs)
            hierarchy.append(
                dict(
                    level=level,
                    log_value=logs[-1],
                    error=float(np.expm1(logs[-1] - log_target)),
                    wynn_error=None if wynn is None else float(np.expm1(wynn - log_target)),
                    regions=len(counts),
                    flops=sum(values[r][1] for r in counts),
                    peak_entries=max(values[r][2] for r in counts),
                    series_regions=len(values),
                    series_flops=sum(cost for _, cost, _ in values.values()),
                    seconds=perf_counter() - started,
                )
            )
        results[family] = hierarchy
    return results


def conditioned_bp(shape, network, sites, exact, max_level, sweeps):
    center = tuple(n // 2 for n in shape)
    neighbor = (center[0] - 1, *center[1:])
    ix = next(
        ix for ix, tids in network.ind_map.items() if set(tids) == {sites[center], sites[neighbor]}
    )
    started = perf_counter()
    sector = network.isel({ix: 0})
    caps, residual = prepare_bp(sector, sweeps)
    bp_seconds = perf_counter() - started
    # Global spin flip makes the two sectors identical on these uniform cases.
    rows = bp_series(shape, sites, sector, caps, exact / 2, max_level)
    return dict(bp_seconds=bp_seconds, residual=residual, series=rows)


def projector_caps(sites, couplings, bp_caps, mode):
    """Return the BP or aligned-phase product modes for each seam."""
    caps = {}
    if mode == "uniform":
        return caps
    for index, ((p, q), strength) in enumerate(couplings.items()):
        if p[0] == q[0]:
            continue
        ix = f"bond{index}"
        left, right = caps.setdefault(q[0], ({}, {}))
        if mode == "bp4":
            left[ix], right[ix] = bp_caps[ix, sites[p]], bp_caps[ix, sites[q]]
        else:
            weight = np.exp(abs(strength))
            even, odd = np.sqrt(weight + 1), np.sqrt(weight - 1)
            vector = np.array([even + odd, even - odd]) / (2 * np.sqrt(weight))
            left[ix] = right[ix] = np.stack((vector, vector[::-1]))
    return {cut: PNESeamProjector(*sides) for cut, sides in caps.items()}


def pne_sliding(shape, sites, couplings, network, bp_caps, exact, mode, max_width, budget):
    layers = [[tid for p, tid in sites.items() if p[0] == i] for i in range(shape[0])]
    orders = [
        tuple(sites[p] for p in sorted(sites, key=lambda p: tuple(p[a] for a in axes)))
        for axes in permutations(range(len(shape)))
    ]
    result = sliding_partitioned_expand(
        network,
        layers,
        max_width=min(max_width, len(layers)),
        projectors=projector_caps(sites, couplings, bp_caps, mode),
        sweep_orders=orders,
        max_peak_entries=budget,
    )
    rows = [
        dict(
            width=r.width,
            error=r.estimate / exact - 1,
            value=r.estimate,
            contractions=r.contractions,
            flops=r.flops,
            peak_entries=r.peak_entries,
            seconds=r.seconds,
        )
        for r in result.levels
    ]
    summary = dict(levels=rows)
    if result.blocked_width is not None:
        summary["limited"] = dict(
            width=result.blocked_width, planned_peak_entries=result.blocked_peak_entries
        )
    return summary


class PeakLimitedGreedy(ctg.GreedyOptimizer):
    """Try alternate greedy paths if the first tree exceeds the budget."""

    def __init__(self, budget):
        super().__init__()
        self.budget = budget

    def search(self, inputs, output, size_dict, **kwargs):
        tree = super().search(inputs, output, size_dict, **kwargs)
        if tree.peak_size() > self.budget:
            candidates = [
                ctg.GreedyOptimizer(costmod=w).search(inputs, output, size_dict, **kwargs)
                for w in (0.5, 2.0, 4.0)
            ]
            tree = min([tree, *candidates], key=lambda t: t.peak_size())
        return tree


def cmi_sliding(shape, sites, couplings, network, exact, budget):
    overlaps = (2, 4) if len(shape) == 2 else (4, 6, 8)
    groups = {}
    for step in range(shape[0] - 2):
        groups[step] = tuple(
            f"bond{i}" for i, (p, q) in enumerate(couplings) if p[0] == step + 1 < q[0]
        )
    patches = sliding_patches(shape, (2, *shape[1:]), sites)
    rows = []
    for shared in overlaps:
        started = perf_counter()
        covers = {}
        for step, indices in groups.items():
            middle = (len(indices) - shared) // 2
            covers[step] = [] if middle < 1 else [(indices[: middle + shared], indices[middle:])]
        plan = PatchContract(
            patches,
            boundary="cmi",
            max_frontier_entries=1 << 16,
            max_peak_entries=budget,
            optimize=PeakLimitedGreedy(budget),
        )
        try:
            value, report = plan.contract(network, boundary_groups=covers, return_report=True)
        except CompressionBudgetError as exc:
            rows.append(
                dict(
                    shared=shared,
                    budget_error=str(exc),
                    seconds=perf_counter() - started,
                )
            )
            continue
        rows.append(
            dict(
                shared=shared,
                error=float(value) / exact - 1,
                value=float(value),
                contractions=report.contractions,
                flops=sum(r.flops for r in report.region_costs),
                peak_entries=max(r.peak_entries for r in report.region_costs),
                seconds=perf_counter() - started,
            )
        )
    return rows


CASES = (
    ((10, 8), "domains"),
    ((10, 8), "frustrated"),
    ((24, 8), "domains"),
    ((24, 12), "domains"),
    ((24, 12), "frustrated"),
    ((6, 5, 4), "uniform"),
    ((6, 5, 4), "frustrated"),
    ((12, 5, 4), "uniform"),
    ((8, 6, 4), "uniform"),
    ((8, 6, 4), "domains"),
)


def run_case(shape, family, max_level, max_width, budget):
    fields, couplings = make_model(shape, family, 17)
    network, sites = make_network(fields, couplings)
    started = perf_counter()
    exact = exact_spin_transfer(shape, fields, couplings)
    exact_seconds = perf_counter() - started
    started = perf_counter()
    caps, residual = prepare_bp(network, 4)
    bp_seconds = perf_counter() - started
    bp = bp_series(shape, sites, network, caps, exact, max_level)
    cmi = cmi_sliding(shape, sites, couplings, network, exact, budget)
    pne = {
        mode: pne_sliding(
            shape,
            sites,
            couplings,
            network,
            caps,
            exact,
            mode,
            max_width,
            budget,
        )
        for mode in ("uniform", "bp4", "phase")
    }
    split = {}
    if len(shape) == 3 and family == "uniform":
        split = {
            sweeps: conditioned_bp(shape, network, sites, exact, max_level, sweeps)
            for sweeps in (4, 12)
        }
    return dict(
        shape=shape,
        family=family,
        exact=exact,
        exact_seconds=exact_seconds,
        bp_seconds=bp_seconds,
        bp_residual=residual,
        bp=bp,
        cmi=cmi,
        pne=pne,
        conditioned=split,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dimension", type=int, choices=(2, 3))
    parser.add_argument("--shape", nargs="+", type=int)
    parser.add_argument("--family", choices=("uniform", "hole", "domains", "frustrated"))
    parser.add_argument("--max-level", type=int, default=4)
    parser.add_argument("--max-width", type=int, default=4)
    parser.add_argument("--peak-entries", type=int, default=1 << 23)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.shape is not None and (
        not args.family or len(args.shape) not in (2, 3) or min(args.shape) < 2
    ):
        parser.error("--shape requires --family and two or three sides of at least two")
    if args.max_level < 0 or args.max_width < 1 or args.peak_entries < 1:
        parser.error("Use a nonnegative level and positive width and peak budget")
    cases = CASES if args.shape is None else ((tuple(args.shape), args.family),)
    results = []
    for shape, family in cases:
        if args.dimension and len(shape) != args.dimension or args.family and family != args.family:
            continue
        print(f"{shape} {family}", flush=True)
        row = run_case(shape, family, args.max_level, args.max_width, args.peak_entries)
        results.append(row)
        methods = {**row["bp"], "CMI": row["cmi"]}
        methods.update(
            {f"split BP {k}": r["series"]["complete"] for k, r in row["conditioned"].items()}
        )
        methods.update({f"PNE {key}": r["levels"] for key, r in row["pne"].items()})
        for label, series in methods.items():
            values = (f"{abs(r['error']):.4%}" if "error" in r else "over budget" for r in series)
            print(f"  {label}: " + " ".join(values), flush=True)
        if args.output:
            args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
