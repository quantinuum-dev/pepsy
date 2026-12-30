"""Trace covariance failures in raw NPZ outputs from examples.ccs_hubbard.

Run python -m examples.ccs_hubbard_covariance w8.npz w10.npz --reference full.npz
or omit --reference for a consistency check without a full-system calculation.
"""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np

from pepsy.optimizers import FermionicCoreResult


def load_moments(path, *, reference=False):
    """Load a raw ccs_hubbard run as (case, width, times, rows) in archive order."""
    with np.load(path, allow_pickle=False) as data:
        fields = {"case", "core_size", "sites", "time", "occupations", "joint_occupations"}
        if not fields.issubset(data) or not np.array_equal(data.get("estimator"), "overlap"):
            raise ValueError(f"Expected a raw overlap archive in {path}.")
        case, width = data["case"].item(), data["core_size"].item()
        sites, times = data["sites"], data["time"]
        n, joint = data["occupations"], data["joint_occupations"]
        if sites.ndim not in (1, 2):
            raise ValueError("Expected a list of site labels or coordinate pairs.")
        if reference and (
            width != len(sites)
            or not np.array_equal(data.get("dtype"), "complex128")
            or not np.array_equal(data.get("storage", "native"), "native")
        ):
            raise ValueError("The reference must be a double-precision full-system run.")
    if (
        times.ndim != 1
        or not times.size
        or not isinstance(case, str)
        or not isinstance(width, int)
        or isinstance(width, bool)
        or (case.startswith("chain") and not np.array_equal(sites, np.arange(len(sites))))
        or not 1 <= width <= len(sites)
        or n.shape != (len(times), 2 * len(sites))
        or joint.shape != (*n.shape, n.shape[1])
        or any(x.dtype.kind not in "iuf" or not np.isfinite(x).all() for x in (times, n, joint))
        or not np.allclose(n, joint.diagonal(axis1=1, axis2=2), rtol=0, atol=1e-12)
        or not np.allclose(joint, joint.swapaxes(1, 2), rtol=0, atol=1e-12)
    ):
        raise ValueError(f"Inconsistent occupation moments in {path}.")
    labels = tuple(map(tuple, sites)) if sites.ndim == 2 else tuple(sites)
    n, joint = n.astype(float, copy=False), joint.astype(float, copy=False)
    rows = [
        FermionicCoreResult(labels, means, pairs, {"estimator": "overlap"})
        for means, pairs in zip(n, joint, strict=True)
    ]
    return case, width, times, rows


def records(paths, reference=None):
    """Compare all covariance entries and strictly upper-triangular joint occupations."""
    if reference is not None:
        ref_case, _, ref_times, exact = load_moments(reference, reference=True)
    for path in paths:
        case, width, times, rows = load_moments(path)
        if reference is not None and (
            ref_case != case
            or exact[0].sites != rows[0].sites
            or not np.array_equal(ref_times, times)
        ):
            raise ValueError("The reference must have the same case, site order and times.")
        for k, row in enumerate(rows):
            checks = row.overlap_diagnostics()
            direction = np.asarray(checks.pop("min_covariance_direction"))
            # On an interval cover, the last two positive separations have
            # at most one extra neighboring site available to each pair.
            for offset in (1, 2):
                value = None
                if case.startswith("chain") and width > offset:
                    sites = np.arange(len(direction)) // 2
                    mask = np.abs(sites[:, None] - sites[None, :]) == width - offset
                    value = direction @ (row.covariance * mask) @ direction
                checks[f"separation_w_minus_{offset}"] = value
            result = dict(
                series=Path(path).name,
                case=case,
                width=width,
                time=times[k],
                **checks,
            )
            if reference is not None:
                diff = row.covariance - exact[k].covariance
                result["covariance_rmse"] = np.sqrt(np.mean(diff**2))
                ij = np.triu_indices(len(diff), 1)
                delta = row.joint_occupations[ij] - exact[k].joint_occupations[ij]
                result["joint_pair_rmse"] = np.sqrt(np.mean(delta**2))
            yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("moments", nargs="+", type=Path)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    writer = None
    for row in records(args.moments, args.reference):
        if writer is None:
            writer = csv.DictWriter(sys.stdout, row.keys())
            writer.writeheader()
        writer.writerow(row)


if __name__ == "__main__":
    main()
