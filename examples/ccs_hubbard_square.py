"""Compare all five vacancy covers with the full 4 by 4 circuit on a common grid."""

import argparse
import csv
import sys

from examples.ccs_hubbard import quench
from examples.ccs_hubbard_convergence import discrepancy
from examples.ccs_hubbard_dynamics import SQUARE_TIMES, square_observables


def study(device="cpu", times=SQUARE_TIMES[1:]):
    models = {}
    for family in ("full", "F0", "F1", "F2", "F3", "F4"):
        full = family == "full"
        models[family], _ = quench(
            "square4",
            16 if full else None,
            2**28,
            family=None if full else family,
            device=device,
        )
    for time in times:
        # Every point is a new three-step circuit. Keep the product,
        # pi flux and logical ordering fixed when changing the cover.
        exact = models["full"].run(time / 3, steps=3)
        previous = None
        for name, model in models.items():
            if name == "full":
                continue
            row = model.run(time / 3, steps=3)
            observables = square_observables([row, exact])
            errors = abs(observables[:, 0] - observables[:, 1])
            moments = discrepancy(row, exact)
            yield dict(
                time=time,
                family=name,
                width=model.core_size,
                max_change=None if previous is None else discrepancy(row, previous)["max_error"],
                max_error=moments["max_error"],
                pair_rmse=moments["pair_rmse"],
                doublon_error=errors[0],
                holon_distance_error=errors[1],
                staggered_spin_error=errors[2],
                spin_second_error=errors[3],
            )
            previous = row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    writer = None
    for row in study(parser.parse_args().device):
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=row)
            writer.writeheader()
        writer.writerow(row)


if __name__ == "__main__":
    main()
