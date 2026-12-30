"""Measure spin and occupation moments for the circuits of arXiv:2612.29058.

Run with python -m examples.ccs_hubbard --case chain60 --core-size 10
or python -m examples.ccs_hubbard --case square6 --core-size 8.
"""

import argparse
import csv
from itertools import combinations, product
from pathlib import Path
import sys

import numpy as np

from pepsy.operators import ClusterLattice
from pepsy.optimizers import FermionicCoreSimulator


def square_regions(side, family):
    """Maximal Table I regions, restricted to the central square per Appendix B."""
    if side not in (4, 6) or family not in ("F0", "F1", "F2", "F3", "F4"):
        raise ValueError("Expected square4 or square6 and a family F0 through F4.")
    index = int(family[1])
    offset = (6 - side) // 2
    regions = set()

    def place(h, w, removed=()):
        for i, j in product(range(7 - h), range(7 - w)):
            region = frozenset(
                (x + i - offset, y + j - offset)
                for x, y in product(range(h), range(w))
                if (x, y) not in removed
                and offset <= x + i < 6 - offset
                and offset <= y + j < 6 - offset
            )
            regions.add(region)

    # All smaller rectangles lie inside one of these placements.
    for h, w in ((2, 6), (3, 5 if index == 4 else 4)):
        place(h, w)
        place(w, h)
    if index:
        corners = tuple(product((0, 3), repeat=2))
        for removed in combinations(corners, 5 - index):
            place(4, 4, removed)
    return sorted(tuple(sorted(r)) for r in regions if not any(r < s for s in regions))


def quench(case, core_size, max_sector_size, *, family=None):
    """Return a digitized quench and the initial sublattice signs."""
    options = dict(core_size=8 if core_size is None else core_size, max_sector_size=max_sector_size)
    if family is not None:
        if core_size is not None or case not in ("square4", "square6"):
            raise ValueError("A square family determines the core size and requires a square case.")
        regions = square_regions(4 if case == "square4" else 6, family)
        options.update(regions=regions, core_size=max(map(len, regions)))
    if case.startswith("chain"):
        length = 16 if case == "chain16" else 60
        initial = [(0, 1), (1, 0)] * (length // 2)
        if case == "chain60-hole":
            initial[29] = (0, 0)
        sim = FermionicCoreSimulator(initial, t=1, U=-2, formula="mirrored", **options)
        signs = np.tile([-1, 1], length // 2)
    else:
        side = 4 if case == "square4" else 6
        graph = ClusterLattice.square(side, side)
        signs = np.array([(-1) ** (x + y) for x, y in graph.sites])
        initial = {p: (1, 0) if s == 1 else (0, 1) for p, s in zip(graph.sites, signs)}
        initial[(side // 2 - 1,) * 2] = (0, 0)
        # Vertical hopping alternates by column, giving pi flux per plaquette.
        bonds = [(-1) ** a[0] if a[0] == b[0] else 1 for a, b in graph.edges]
        sim = FermionicCoreSimulator(
            initial, lattice=graph, t=bonds, U=8, formula="square", **options
        )
    return sim, signs


def readouts(sim, target_time=None):
    if sim.formula == "mirrored":
        yield from sim.run_trajectory(0.2, steps=30, read_steps=range(31)).values()
    else:
        # The square circuit changes its step size with the target time.
        times = np.linspace(0, 1.5, 16) if target_time is None else (target_time,)
        for time in times:
            yield sim.run(time / 3, steps=3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case",
        choices=("chain16", "chain60", "chain60-hole", "square4", "square6"),
        default="chain16",
    )
    cover = parser.add_mutually_exclusive_group()
    cover.add_argument("--core-size", type=int, help="Physical sites per region (default 8)")
    cover.add_argument("--family", choices=("F0", "F1", "F2", "F3", "F4"), help="Square cover")
    parser.add_argument("--time", type=float, help="Single target Jt for a square circuit")
    parser.add_argument(
        "--max-sector-size", type=int, default=2**22, help="Complex amplitudes per ket"
    )
    parser.add_argument("--output", type=Path, help="Optional NPZ archive of all mode moments")
    args = parser.parse_args()
    if args.case.startswith("chain") and (args.family is not None or args.time is not None):
        parser.error("--family and --time require a square case")
    if args.time is not None and (args.time < 0 or not np.isfinite(args.time)):
        parser.error("--time must be finite and nonnegative")
    sim, signs = quench(args.case, args.core_size, args.max_sector_size, family=args.family)
    results = list(readouts(sim, args.time))
    writer = csv.writer(sys.stdout)
    writer.writerow(
        [
            "time",
            "staggered_spin",
            "double_occupancy",
            "spin_second_moment",
            "n_up",
            "n_down",
            "min_pair_probability",
            "min_covariance_eigenvalue",
        ]
    )
    for row in results:
        checks = row.diagnostics()
        writer.writerow(
            [
                row.info["time"],
                np.mean(signs * row.spin_density),
                row.double_occupancy.mean(),
                signs @ row.spin_correlations @ signs / len(signs) ** 2,
                *checks["particle_numbers"],
                checks["min_pair_probability"],
                checks["min_covariance_eigenvalue"],
            ]
        )
    if args.output:
        np.savez_compressed(
            args.output,
            case=args.case,
            core_size=sim.core_size,
            family=args.family or "",
            sites=sim.lattice.sites,
            time=[row.info["time"] for row in results],
            occupations=[row.occupations for row in results],
            joint_occupations=[row.joint_occupations for row in results],
        )


if __name__ == "__main__":
    main()
