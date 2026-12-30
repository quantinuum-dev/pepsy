"""Score chain60 NPZ files against the published TDVP data in Table III.

Use the Archive.zip attachment from Quantum Advantage Tracker issue 231.
Run python -m examples.ccs_hubbard_table Archive.zip width14.npz pairs.npz.
"""

import argparse
import csv
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from pickletools import genops
import sys
from zipfile import ZipFile

import numpy as np


# The data layout below is specific to the July 2026 attachment from
# https://github.com/quantum-advantage-tracker/quantum-advantage-tracker.github.io/issues/231
_ARCHIVE_SHA256 = "9d7734e0387d2b1d987cc8dcc2836b1c5cd2dda869c0d8f1cf1ecb8e7124ea61"
_READS = slice(1, 27)
_COLUMNS = (
    "staggered_spin",
    "local_spin",
    "double_occupancy",
    "local_doublon",
    "occupation",
    "joint_occupation",
    "covariance",
)


def _series(payload, order, steps):
    """Read literal site/spin keys and little-endian float64 buffers only."""
    # Do not unpickle external files. In this specific protocol-4 dataset
    # the two spin strings can recur as references to earlier memo entries.
    labels = {}
    memo = 0
    fields = []
    key = None
    end_key = "TUPLE2" if order == 1 else "TUPLE"
    for opcode, value, _ in genops(payload):
        name = opcode.name
        if name == "MEMOIZE":
            memo += 1
        elif name == "SHORT_BINUNICODE" and value in ("up", "down"):
            labels[memo] = value
            fields.append(value)
        elif name in ("BINGET", "LONG_BINGET") and value in labels:
            fields.append(labels[value])
        elif name == "BININT1":
            fields.append(value)
        elif name == end_key and fields and isinstance(fields[-1], str):
            if key is not None or len(fields) != 2 * order:
                raise ValueError("Unexpected occupation key.")
            key = tuple(2 * i + (spin == "down") for i, spin in zip(fields[::2], fields[1::2]))
            fields.clear()
        elif name == "SHORT_BINBYTES" and len(value) > 1:
            if key is None or len(value) != steps * 8:
                raise ValueError("Unexpected occupation buffer.")
            yield key, np.frombuffer(value, dtype="<f8")
            key = None
            fields.clear()


def _reference(archive, prefix, steps):
    joint = np.full((steps, 120, 120), np.nan)
    for order in (1, 2):
        payload = archive.read(f"{prefix}_data_{order}_pt.pkl")
        for key, data in _series(payload, order, steps):
            i, j = key[0], key[-1]
            if (i == j) != (order == 1) or not np.isnan(joint[:, i, j]).all():
                raise ValueError("Duplicate or mislabelled mode pair.")
            joint[:, i, j] = joint[:, j, i] = data
    if not np.isfinite(joint).all():
        raise ValueError("Incomplete reference data.")
    return joint[_READS]


def references(path):
    """Verify the frozen public dataset before reading its observable buffers."""
    with path.open("rb") as stream:
        raw = stream.read(8 * 1024**2)
    if sha256(raw).hexdigest() != _ARCHIVE_SHA256:
        raise ValueError("Expected the original Archive.zip from issue 231.")
    with ZipFile(BytesIO(raw)) as archive:
        return _reference(archive, "tdvp", 30), _reference(archive, "mm_and_dr", 31)


def trajectory(path, *, raw=False):
    """Require the same input, chronological sampling and mode order as Table III."""
    return _trajectory(path, "raw_" if raw else "")


def _trajectory(path, prefix):
    with np.load(path, allow_pickle=False) as data:
        sites = data["sites"]
        time = data["time"]
        if prefix == "raw_" and "raw_joint_occupations" not in data:
            raise ValueError("No raw overlap moments saved alongside the projection.")
        joint = data[prefix + "joint_occupations"]
        initial = np.tile([0, 1, 1, 0], 30)
        if (
            not np.array_equal(data["case"], "chain60")
            or not np.array_equal(sites, np.arange(60))
            or time.dtype.kind not in "iuf"
            or time.ndim != 1
            or len(time) < 27
            or not np.allclose(time[:27], 0.2 * np.arange(27), rtol=0, atol=1e-12)
            or joint.shape != (len(time), 120, 120)
            or joint.dtype.kind not in "iuf"
            or not np.isfinite(joint[:27]).all()
            or not np.allclose(joint[0], np.outer(initial, initial), rtol=0, atol=1e-12)
        ):
            raise ValueError("Expected a chain60 trajectory including steps 0 through 26.")
        # We use one triangle for distinct pairs and the diagonal for n.
        # Reject inconsistent archives before that choice hides an error.
        # Signed overlap estimates can still have negative probabilities.
        scored = joint[_READS].astype(np.float64, copy=False)
        if not np.allclose(scored, scored.transpose(0, 2, 1), rtol=0, atol=1e-12):
            raise ValueError("Expected symmetric joint occupations.")
        if prefix + "occupations" in data:
            n = data[prefix + "occupations"]
            if (
                n.shape != (len(time), 120)
                or n.dtype.kind not in "iuf"
                or not np.allclose(
                    n[:27], joint[:27].diagonal(axis1=1, axis2=2), rtol=0, atol=1e-12
                )
            ):
                raise ValueError("Occupations must match the diagonal of joint_occupations.")
        return scored


def observables(joint):
    """Seven Table III observables, with one entry per unordered distinct pair."""
    n = joint.diagonal(axis1=1, axis2=2)
    spin = n[:, ::2] - n[:, 1::2]
    doublon = joint[:, ::2, 1::2].diagonal(axis1=1, axis2=2)
    i, j = np.triu_indices(120, 1)
    pairs = joint[:, i, j]
    return (
        spin @ np.tile([-1, 1], 30) / 60,
        spin,
        doublon.mean(axis=1),
        doublon,
        n,
        pairs,
        pairs - n[:, i] * n[:, j],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("moments", type=Path, nargs="+")
    parser.add_argument(
        "--include-raw",
        action="store_true",
        help="Also score the input estimators saved in projected or hybrid archives",
    )
    args = parser.parse_args()
    tdvp, ibm = references(args.archive)
    target = observables(tdvp)
    writer = csv.writer(sys.stdout)
    writer.writerow(("series", *_COLUMNS))

    def score(name, joint):
        errors = [np.sqrt(np.mean((x - y) ** 2)) for x, y in zip(observables(joint), target)]
        writer.writerow((name, *errors))

    score("IBM mm+dr", ibm)
    for path in args.moments:
        score(path.name, trajectory(path))
        if args.include_raw:
            with np.load(path, allow_pickle=False) as data:
                sources = [s for s in ("raw", "overlap", "mps") if f"{s}_joint_occupations" in data]
            for source in sources:
                score(f"{path.name} ({source})", _trajectory(path, f"{source}_"))


if __name__ == "__main__":
    main()
