"""Staggered magnetization with the extra Hubbard supports of arXiv:2612.29058.

Run python -m examples.ccs_hubbard_loops --side 4 --time 1.2 for Table I.
Use --side 6 --plan-only to check the Appendix D workload before evolving.
"""

import argparse
from collections import Counter
import csv
from functools import cache
from itertools import product
from math import fsum, isfinite
import sys

from examples.ccs_hubbard import quench, square_regions


def _bits(mask):
    """One bit per site keeps the many overlapping short walks inexpensive."""
    while mask:
        bit = mask & -mask
        yield bit
        mask ^= bit


def _components(mask, neighbors):
    while mask:
        component = pending = mask & -mask
        while pending:
            bit = pending & -pending
            added = neighbors[bit] & mask & ~component
            pending = (pending ^ bit) | added
            component |= added
        yield component
        mask ^= component


def _perimeters(side):
    for h, w in product(range(2, side + 1), repeat=2):
        if 2 * (h + w) - 4 > 14:
            continue
        for x, y in product(range(side - h + 1), range(side - w + 1)):
            yield tuple(
                (x + i, y + j)
                for i, j in product(range(h), range(w))
                if i in (0, h - 1) or j in (0, w - 1)
            )


def _perimeter_changes(base, perimeters, neighbors):
    # Eq. 13 adds the perimeter as a region, including any previously
    # uncovered subsets. Subtract the old cover restricted to each new ring.
    updated = Counter(base)
    for ring in perimeters:
        change = Counter({ring: 1})
        for region, weight in updated.items():
            for piece in _components(region & ring, neighbors):
                change[piece] -= weight
        updated.update(change)
    updated.subtract(base)
    return {r: w for r, w in updated.items() if w}


def _walk_supports(neighbors):
    """Enumerate supports of two to nine sites reachable in ≤14 closed hops."""
    # A doubled spanning tree takes 14 hops for eight sites. Nine sites need
    # a cycle: traverse it once and visit attached trees out and back.
    # A grid cycle has length >= 4, so this also suffices (18 - 4 = 14).
    current = {site: (adjacent, 0) for site, adjacent in neighbors.items()}
    for size in range(2, 10):
        following = {}
        for mask, (frontier, edges) in current.items():
            for site in _bits(frontier):
                enlarged = mask | site
                if enlarged not in following:
                    following[enlarged] = (
                        (frontier | neighbors[site]) & ~enlarged,
                        edges + (neighbors[site] & mask).bit_count(),
                    )
        current = following
        yield size, [r for r, (_, edges) in current.items() if size <= 8 or edges >= 9]


def _connected_changes(supports, neighbors):
    # Eq. 12, summed before evolution. For a sum of local densities, F(R)
    # is additive over connected components of R, even in the presence of a hole.
    counts = Counter()
    for support in supports:
        subset = support
        while subset:
            counts[subset] += -1 if (support ^ subset).bit_count() % 2 else 1
            subset = (subset - 1) & support
    changes = Counter()
    for subset, weight in counts.items():
        if weight:
            for piece in _components(subset, neighbors):
                changes[piece] += weight
    return {r: w for r, w in changes.items() if w}


def loop_plan(side, *, max_sector_size=2**26, perimeter_rule=None):
    """Return the F4 simulator, sublattice signs and incremental observable weights.

    To reproduce Table I (4×4), add full regions. For Appendix D (6×6),
    retain only supports of closed walks of at most fourteen hops, even on a ring.
    Override perimeter_rule with "cover" or "walks" to compare the conventions.
    """
    cover = square_regions(side, "F4")
    if perimeter_rule is None:
        perimeter_rule = "cover" if side == 4 else "walks"
    if perimeter_rule not in ("cover", "walks"):
        raise ValueError("perimeter_rule must be 'cover' or 'walks'.")
    sim, signs = quench(f"square{side}", None, max_sector_size, family="F4")
    bits = {p: 1 << i for i, p in enumerate(sim.lattice.sites)}
    neighbors = dict.fromkeys(bits.values(), 0)
    for a, b in sim.lattice.edges:
        neighbors[bits[a]] |= bits[b]
        neighbors[bits[b]] |= bits[a]

    def mask(region):
        return sum(bits[p] for p in region)

    covered = [mask(region) for region in cover]
    rings = map(mask, _perimeters(side))
    perimeters = [p for p in rings if not any(p & ~r == 0 for r in covered)]
    plan = []
    perimeter_supports = perimeters.copy()
    if side == 6 or perimeter_rule == "walks":
        for size, supports in _walk_supports(neighbors):
            missing = []
            for s in supports:
                if any(s & ~r == 0 for r in covered):
                    continue
                if any(s & ~r == 0 for r in perimeters):
                    perimeter_supports.append(s)
                else:
                    missing.append(s)
            if side == 6 and size >= 8:
                plan.append((f"walks{size}", len(missing), _connected_changes(missing, neighbors)))
    if perimeter_rule == "cover":
        base = {mask(r): w for r, w in sim.region_weights.items()}
        changes = _perimeter_changes(base, perimeters, neighbors)
        plan.insert(0, ("perimeters", len(perimeters), changes))
    else:
        # Each new perimeter is a chordless cycle. Its proper connected
        # subsets are paths. Beyond eight sites retracing a path takes
        # more than fourteen hops, so the enumeration above is complete.
        changes = _connected_changes(perimeter_supports, neighbors)
        plan.insert(0, ("perimeters", len(perimeter_supports), changes))
    return sim, signs, plan


def corrections(sim, signs, plan, time):
    """Yield changes to the spatial mean from the additional connected terms."""

    @cache
    def contribution(mask):
        indices = [bit.bit_length() - 1 for bit in _bits(mask)]
        sites = [sim.lattice.sites[i] for i in indices]
        result = sim.run_parent(time / 3, sites, steps=3)
        return (signs[indices] @ result.spin_density) / len(signs)

    for stage, _, changes in plan:
        yield stage, fsum(w * contribution(r) for r, w in changes.items())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", type=int, default=4, choices=(4, 6))
    parser.add_argument("--time", type=float, default=1.2, help="Target Jt")
    parser.add_argument("--max-sector-size", type=int, default=2**26)
    parser.add_argument(
        "--perimeter-rule",
        choices=("cover", "walks"),
        help="Include every subset (4×4 default) or only closed walks ≤14 hops (6×6 default)",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--plan-only", action="store_true", help="Count regions without evolution")
    group.add_argument("--increments-only", action="store_true", help="Skip the F4 baseline")
    args = parser.parse_args()
    if not isfinite(args.time) or args.time < 0:
        parser.error("--time must be finite and nonnegative")
    sim, signs, plan = loop_plan(
        args.side, max_sector_size=args.max_sector_size, perimeter_rule=args.perimeter_rule
    )
    writer = csv.writer(sys.stdout)
    if args.plan_only:
        writer.writerow(["stage", "additional_supports", "weighted_regions", "max_sites"])
        for name, count, weights in plan:
            writer.writerow([name, count, len(weights), max(r.bit_count() for r in weights)])
        return
    writer.writerow(["time", "stage", "delta_ms", "staggered_spin"])
    ms = None
    if not args.increments_only:
        baseline = sim.run(args.time / 3, steps=3)
        ms = (signs @ baseline.spin_density) / len(signs)
        writer.writerow([args.time, "F4", None, ms])
    for name, delta in corrections(sim, signs, plan, args.time):
        if ms is not None:
            ms += delta
        writer.writerow([args.time, name, delta, ms])


if __name__ == "__main__":
    main()
