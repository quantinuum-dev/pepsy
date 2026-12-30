"""Check rank, layout, cutoff and interval sensitivity against the full chain.

Run python -m examples.ccs_hubbard_convergence --length 8 > study.csv.
The two estimators are independent. All runs use the same mirrored circuit.
"""

import argparse
import csv
import sys

import numpy as np

from examples.ccs_hubbard_covariance import load_moments
from pepsy.optimizers import FermionicCoreSimulator, FermionicMpsSimulator


def partition(length, name):
    """Return contiguous blocks. Each boundary can introduce an SVD truncation."""
    if length < 4 or length % 2:
        raise ValueError("Use an even length of at least four.")
    if name == "single":
        return tuple((i,) for i in range(length))
    if name == "center4":
        # Moving the two central cuts outward reduces their exact rank
        # bound at the cost of one 256-dimensional physical leg.
        side = length // 2 - 2
        return (
            *((i,) for i in range(side)),
            tuple(range(side, side + 4)),
            *((i,) for i in range(side + 4, length)),
        )
    edge = {"pairs": 0, "shifted": 1, "outer3": 3}[name]
    if length < 2 * edge + 2:
        raise ValueError(f"The {name} layout needs at least {2 * edge + 2} sites.")
    pairs = tuple((i, i + 1) for i in range(edge, length - edge, 2))
    if not edge:
        return pairs
    return (tuple(range(edge)), *pairs, tuple(range(length - edge, length)))


def discrepancy(row, target):
    """Use the same observable set as run_convergence for the maximum."""
    delta = row.joint_occupations - target.joint_occupations
    distinct = delta[np.triu_indices(len(delta), 1)]
    spin = row.spin_density - target.spin_density
    return {
        "max_error": max(
            abs(delta).max(),
            abs(row.covariance - target.covariance).max(),
            abs(spin).max(),
            abs(row.spin_correlations - target.spin_correlations).max(),
        ),
        "pair_rmse": np.sqrt(np.mean(distinct**2)),
        "staggered_error": abs((spin[1::2] - spin[::2]).mean() / 2),
        "doublon_error": abs((row.double_occupancy - target.double_occupancy).mean()),
    }


def _reference(path, args, reads):
    case, width, times, rows = load_moments(path, reference=True)
    length = len(args["initial_state"])
    count = reads["steps"] + 1
    initial = np.ravel(args["initial_state"])
    # ccs_hubbard fixes the coupling and time grid for its named chains.
    # An archive from a different physical problem cannot calibrate this run.
    if (
        args["U"] != -2
        or case != f"chain{length}"
        or width != length
        or len(times) < count
        or not np.allclose(times[:count], 0.2 * np.arange(count), rtol=0, atol=1e-12)
        or not np.allclose(
            rows[0].joint_occupations, np.outer(initial, initial), rtol=0, atol=1e-12
        )
    ):
        raise ValueError("Expected matching chain, initial state, U/J=-2 and times in reference.")
    return {step: rows[step] for step in reads["read_steps"]}


def study(
    length,
    interaction,
    steps,
    widths,
    layouts,
    chis,
    cutoffs,
    atol,
    reference=None,
    max_sector_size=2**22,
):
    """Yield one row per method and nonzero time. Leave untested checks blank."""
    if length < 4 or length % 2 or steps < 1:
        raise ValueError("Use an even length of at least four and positive steps.")
    if not 0 < atol < np.inf:
        raise ValueError("atol must be finite and positive.")
    widths = tuple(range(2, length) if widths is None else widths)
    cutoffs, chis = tuple(cutoffs), tuple(chis)
    if any(not 1 <= w < length for w in widths) or sorted(set(widths)) != list(widths):
        raise ValueError("Use strictly increasing widths below length.")
    if any(chi < 4 for chi in chis):
        raise ValueError("Each target chi must be at least four.")
    if not cutoffs or any(not 0 <= c < 1 for c in cutoffs):
        raise ValueError("Supply one or more cutoffs in [0, 1).")
    partitions = {name: partition(length, name) for name in layouts}
    args = dict(
        initial_state=[(0, 1), (1, 0)] * (length // 2), t=1, U=interaction, formula="mirrored"
    )
    reads = dict(steps=steps, read_steps=range(1, steps + 1))

    def sectors(width):
        sim = FermionicCoreSimulator(**args, core_size=width, max_sector_size=max_sector_size)
        return sim.run_trajectory(0.2, **reads)

    exact = sectors(length) if reference is None else _reference(reference, args, reads)

    def record(
        row,
        method,
        width,
        *,
        layout=None,
        change=None,
        before=None,
        stable=None,
        check_cutoff=None,
        cutoff_change=None,
    ):
        step = row.info["step"]
        errors = discrepancy(row, exact[step])
        return dict(
            length=length,
            U=interaction,
            method=method,
            layout=layout,
            width=width,
            chi=row.info.get("chi"),
            cutoff=row.info.get("cutoff"),
            step=step,
            time=row.info["time"],
            peak_bond=row.info.get("peak_step_bond"),
            survival=row.info.get("compression_survival"),
            atol=atol,
            max_change=change,
            stable_before_check=before,
            check_cutoff=check_cutoff,
            cutoff_change=cutoff_change,
            stable=stable,
            accurate=errors["max_error"] <= atol,
            **errors,
        )

    previous = {}
    changes = {}
    for width in widths:
        rows = sectors(width)
        for step, row in rows.items():
            diff = discrepancy(row, previous[step])["max_error"] if previous else None
            stable = max(diff, changes[step]) <= atol if changes.get(step) is not None else None
            yield record(row, "overlap", width, change=diff, stable=stable)
            changes[step] = diff
        previous = rows

    tightest = min(cutoffs)
    for name, blocks in partitions.items():
        for cutoff in cutoffs:
            # A tight final-rank replay tests for a cutoff-induced plateau.
            # Always compare the original estimate to the full circuit.
            check = tightest if cutoff > tightest else None
            for chi in chis:
                model = FermionicMpsSimulator(**args, blocks=blocks, chi=chi, cutoff=cutoff)
                rows, report = model.run_convergence(
                    0.2, lower_chis=(chi // 4, chi // 2), check_cutoff=check, atol=atol, **reads
                )
                extra = report.get("cutoff_check")
                for step, row in rows.items():
                    stable = report["stable_by_step"][step]
                    yield record(
                        row,
                        "mps",
                        max(map(len, blocks)),
                        layout=name,
                        change=report["history"][chi][step]["max_change"],
                        before=extra["stable_before_check_by_step"][step] if extra else stable,
                        check_cutoff=check,
                        cutoff_change=extra["by_step"][step]["max_change"] if extra else None,
                        stable=stable,
                    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--length", type=int, default=8)
    parser.add_argument("--interaction", type=float, default=-2.0)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--max-sector-size", type=int, default=2**22)
    parser.add_argument("--reference", help="Reuse the full double-precision ccs_hubbard archive")
    parser.add_argument("--widths", type=int, nargs="*", help="Increasing overlap widths")
    parser.add_argument(
        "--layouts",
        nargs="*",
        choices=("single", "pairs", "shifted", "outer3", "center4"),
        default=("single", "pairs", "shifted"),
    )
    parser.add_argument("--chis", type=int, nargs="+", default=(16, 64, 256))
    parser.add_argument("--cutoffs", type=float, nargs="+", default=(1e-4, 1e-14))
    parser.add_argument("--atol", type=float, default=1e-3)
    args = parser.parse_args()
    writer = None
    try:
        for row in study(**vars(args)):
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
    except ValueError as exc:
        parser.error(str(exc))
    if writer is None:
        parser.error("Choose at least one overlap width or MPS layout.")


if __name__ == "__main__":
    main()
