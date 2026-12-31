"""Adaptive mirrored-chain sweep, with optional independent exact-circuit scoring."""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np

from examples.ccs_hubbard import add_mps_backend_options, mps_converter
from examples.ccs_hubbard_convergence import _reference, discrepancy, partition
from pepsy.optimizers import FermionicCoreSimulator, FermionicMpsSimulator


def study(
    length,
    widths,
    chis,
    steps,
    atol,
    alternate,
    reference,
    output,
    max_sector_size,
    fallback=None,
    device="cpu",
    mps_backend=None,
    mps_dtype=None,
):
    """Yield one row per time and optionally save returned and pre-fallback moments."""
    if length < 4 or length % 2 or steps < 1 or len(chis) < 3:
        raise ValueError("Use an even length >= 4, positive steps and at least three ranks.")
    if output and reference and reference != "full":
        # NumPy appends .npz to a bare output name. Resolve that destination
        # before running so a prediction can never overwrite its reference.
        dest = Path(output)
        if not dest.name.endswith(".npz"):
            dest = dest.with_name(dest.name + ".npz")
        ref = Path(reference)
        if dest.resolve() == ref.resolve() or (
            dest.exists() and ref.exists() and dest.samefile(ref)
        ):
            raise ValueError("Use different paths for output and reference.")
    args = dict(initial_state=[(0, 1), (1, 0)] * (length // 2), t=1, U=-2, formula="mirrored")
    reads = dict(steps=steps, read_steps=range(steps + 1))

    def sector(width):
        return FermionicCoreSimulator(
            **args, core_size=width, max_sector_size=max_sector_size, device=device
        )

    model = FermionicMpsSimulator(
        **args, blocks=partition(length, "pairs"), chi=chis[-1], cutoff=1e-14,
        to_backend=mps_converter(mps_backend, mps_dtype),
    )
    full = None
    if fallback:
        full = FermionicCoreSimulator(
            **args,
            core_size=length,
            max_sector_size=max_sector_size,
            device=device,
            storage=fallback,
            **({} if fallback == "native" else dict(block_size=32, repack="spin")),
        )
    overlap = sector(widths[1])
    rows, report = model.run_adaptive_hybrid(
        0.2,
        **reads,
        overlap=overlap,
        smaller_overlap=sector(widths[0]),
        lower_chis=chis[:-1],
        atol=atol,
        full_fallback=full,
        alternate_blocks=partition(length, "shifted") if alternate else None,
    )
    # Keep the reference outside the selector. Validate it before writing
    # any predictions so a failed comparison leaves prior archives intact.
    exact = None
    if reference == "full":
        exact = sector(length).run_trajectory(0.2, **reads)
    elif reference:
        exact = _reference(reference, args, reads)
    if output:
        np.savez_compressed(
            output,
            case=f"chain{length}",
            sites=np.arange(length),
            estimator="adaptive-hybrid",
            **{f"mps_{key}": value for key, value in model.backend_info().items()},
            **{f"overlap_{key}": value for key, value in overlap.backend_info().items()},
            time=np.arange(steps + 1) * 0.2,
            widths=widths,
            ranks=chis,
            alternate=alternate,
            chi=[r.info["chi"] for r in report["hybrid"].values()],
            mps_from=[r.info["mps_from"] for r in report["hybrid"].values()],
            fallback=fallback or "",
            fallback_steps=np.asarray(report["fallback_steps"], dtype=np.int64),
            source=[r.info["estimator"] for r in rows.values()],
            raw_joint_occupations=[r.joint_occupations for r in report["hybrid"].values()],
            raw_occupations=[r.occupations for r in report["hybrid"].values()],
            stable=list(report["stable_by_step"].values()),
            atol=atol,
            occupations=[r.occupations for r in rows.values()],
            joint_occupations=[r.joint_occupations for r in rows.values()],
        )
    for s, result in rows.items():
        choice = report["by_step"][s]
        record = dict(
            step=s,
            time=s * 0.2,
            chi=choice["chi"],
            mps_from=choice["mps_from"],
            stable=choice["stable"],
            full_sector=s in report["fallback_steps"],
            **choice["checks"],
        )
        if exact is not None:
            for key, row in (
                ("hybrid", report["hybrid"][s]),
                ("overlap", report["overlap"][s]),
                ("mps", report["mps"][s]),
            ):
                scores = discrepancy(row, exact[s])
                for metric in ("max_error", "pair_rmse"):
                    record[f"{key}_{metric}"] = scores[metric]
            record["returned_max_error"] = discrepancy(result, exact[s])["max_error"]
            record["accurate"] = record["returned_max_error"] <= atol
        yield record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--length", type=int, default=8)
    parser.add_argument("--widths", type=int, nargs=2, default=(5, 7))
    parser.add_argument("--chis", type=int, nargs="+", default=(4, 8, 16, 32))
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--atol", type=float, default=1e-3)
    parser.add_argument("--alternate", action="store_true")
    parser.add_argument("--reference", help="'full' for a new exact run, or a full-chain NPZ")
    parser.add_argument("--output", help="Save an NPZ compatible with ccs_hubbard_table")
    parser.add_argument("--max-sector-size", type=int, default=2**22)
    parser.add_argument("--fallback", choices=("native", "scaled-fp16", "int12"))
    parser.add_argument("--device", default="cpu", help="Sector device, including any fallback")
    add_mps_backend_options(parser)
    writer = None
    try:
        for record in study(**vars(parser.parse_args())):
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=record)
                writer.writeheader()
            writer.writerow(record)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
