"""Run the two-probe XY scaling test or compare core placements on 50 spins."""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np

from pepsy.optimizers import xy_response


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--length", type=int, nargs="+", default=[50, 60, 70, 80, 90, 100])
    parser.add_argument("--chi", type=int, default=32)
    parser.add_argument("--placement", action="store_true", help="Compare five 50-site placements")
    parser.add_argument("--save", type=Path, help="Directory for raw NPZ trajectories")
    args = parser.parse_args()
    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
    jobs = [(n, "scaling", {}) for n in args.length]
    if args.placement:
        jobs = [
            (50, label, dict(core=interval, probes=[30]))
            for label, interval in (
                ("uniform", (0, 0)),
                ("displaced", (4, 16)),
                ("q8", (24, 32)),
                ("q12", (22, 34)),
                ("q16", (20, 36)),
            )
        ]
    writer = csv.writer(sys.stdout)
    writer.writerow(
        (
            "length",
            "chi",
            "placement",
            "start",
            "stop",
            "probe",
            "relative_rms",
            "max_error",
            "max_shot_ratio",
            "peak_bond",
        )
    )
    for n, label, opts in jobs:
        result = xy_response(n, chi=args.chi, **opts)
        if args.save:
            np.savez_compressed(args.save / f"xy-{n}-{args.chi}-{label}.npz", **result)
        sigma = np.sqrt((2 - np.sum(result["exact_branches"] ** 2, axis=0)) / 1e5)
        err = abs(result["response"] - result["reference"])
        for i, probe in enumerate(result["probes"]):
            writer.writerow(
                (
                    n,
                    args.chi,
                    label,
                    *result["core"],
                    probe,
                    result["relative_rms"][i],
                    result["max_error"][i],
                    max(err[:, i] / sigma[:, i]),
                    result["peak_bond"],
                )
            )


if __name__ == "__main__":
    main()
