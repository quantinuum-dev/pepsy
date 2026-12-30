"""Resume or rescore the five blocked MPS ensembles in Table III of arXiv:2612.39709v2.

Use python -m examples.ccs_mps_ensemble DATA OUTPUT --case cylinder-2.
Use --diagnostics-only without the King archive, then --score-only to rescore.
"""

import argparse
from hashlib import sha256
from itertools import batched
import json
from pathlib import Path
from time import perf_counter

import autoray as ar
import numpy as np

from examples.ccs_annealing import CASES, FOLDERS, anneal_schedule, figure7, references, score
from examples.ccs_blocked_mps import (
    CUDA_DRIVERS,
    integration_grid,
    solver_for,
    svd_policy,
)
from examples.ccs_ensemble import SPINS, _write
from examples.ccs_layout import balanced_blocks as find_balanced_blocks
from examples.ccs_layout import default_blocks
from pepsy.optimizers import BlockedMpsSimulator

# MPS-CCS uses the first five seeds on the 2 and 7 ns cylinders. The
# separate five-seed diamond footnote applies to the OC-CCS columns only.
TABLE_III_MPS = {
    ("cylinder", 2): (5, 11.5026),
    ("cylinder", 7): (5, 5.2161),
    ("cylinder", 20): (20, 1.0469),
    ("diamond", 20): (20, 1.6679),
    ("dimer", 20): (20, 1.2268),
}


def _read_result(path, expected):
    with np.load(path, allow_pickle=False) as saved:
        meta = json.loads(saved["metadata"].item())
        z, zz = saved["z"], saved["zz"]
    if meta["inputs"] != expected:
        raise ValueError(f"Inputs or settings changed for {path}. Use a fresh output directory.")
    n = SPINS[expected["name"]]
    info = meta["info"]
    chi = expected["settings"]["chi"]
    if (
        info["chi"] != chi
        or not 1 <= info["max_bond"] <= chi
        or any(not 0 <= rank <= chi for rank in info["peak_bond_dimensions"])
        or not np.isfinite(info["norm_squared"])
        or info["norm_squared"] <= 0
        or z.shape != (n,)
        or zz.shape != (n, n)
        or not np.isrealobj(z)
        or not np.isrealobj(zz)
        or not np.isfinite(z).all()
        or not np.isfinite(zz).all()
        or np.max(np.abs(z)) > 1 + 1e-8
        or np.max(np.abs(zz)) > 1 + 1e-8
        or not np.allclose(zz, zz.T, rtol=0, atol=1e-8)
        or not np.allclose(zz.diagonal(), 1, rtol=0, atol=1e-8)
    ):
        raise ValueError(f"Invalid blocked MPS prediction in {path}.")
    return meta, zz


def run_case(
    data,
    output,
    case,
    *,
    chi=128,
    device="numpy",
    svd_driver=None,
    svd_device="same",
    dtype="complex64",
    batch_size=1,
    block_order="input",
    blocks=None,
    balanced_blocks=False,
    adaptive_chi=None,
    adaptive_tolerance=1e-5,
    all_seeds=False,
    diagnostics_only=False,
    score_only=False,
    pdf=None,
):
    """Compute all missing members, then report only complete arithmetic means."""
    name, duration = case
    count, target = TABLE_III_MPS[case]
    total = 20 if all_seeds else count
    if batch_size < 1 or (batch_size > 1 and device == "numpy"):
        raise ValueError("Use a positive batch size and a Torch device for batches above one.")
    if svd_driver is not None and (device != "cuda" or svd_driver not in CUDA_DRIVERS):
        raise ValueError("Select a CUDA device and an exact driver (gesvd or gesvdj).")
    if svd_device not in ("same", "cpu") or (
        svd_device == "cpu" and (device == "numpy" or svd_driver is not None)
    ):
        raise ValueError("Use --svd-device cpu with a Torch device and no CUDA SVD driver.")
    if balanced_blocks and (blocks is not None or block_order != "input"):
        raise ValueError("--balanced-blocks selects both the partition and the order.")
    data, output = Path(data), Path(output)
    ref_chi, column = CASES[case][3:]
    refs = None if diagnostics_only else references(data, name, duration, ref_chi)
    n = SPINS[name]
    if refs is not None and (
        refs.shape != (20, n * (n - 1) // 2)
        or not np.isrealobj(refs)
        or not np.isfinite(refs).all()
        or not np.all(np.linalg.norm(refs, axis=1) > 0)
    ):
        raise ValueError("Expected 20 finite, nonzero upper-triangle MPS references.")
    order = [list(b) for b in (default_blocks(name) if blocks is None else blocks)]
    solver_options = dict(
        chi=chi,
        device=device,
        dtype=dtype,
        spin_flip_symmetry=True,
        block_order=block_order,
        adaptive_chi=adaptive_chi,
        adaptive_tolerance=adaptive_tolerance,
    )
    settings = solver_options.copy()
    if svd_driver is not None:
        settings["svd_driver"] = svd_driver
    if svd_device != "same":
        settings["svd_device"] = svd_device
    if balanced_blocks:
        settings["balanced_blocks"] = True
    output.mkdir(parents=True, exist_ok=True)
    prefix = f"{name}-{duration}-{chi}"
    grid = integration_grid(duration)
    schedule = anneal_schedule(data, duration)
    paths, inputs = [], []
    for seed in range(total):
        path = output / f"{prefix}-{seed:02d}.npz"
        instance = data / "instances" / FOLDERS[name] / f"seed{seed:02d}.npz"
        digest = sha256(instance.read_bytes() + schedule.tobytes() + grid.tobytes()).hexdigest()
        expected = dict(
            name=name,
            duration=duration,
            seed=seed,
            settings=settings,
            blocks=find_balanced_blocks(data, name, seed) if balanced_blocks else order,
            batch_size=batch_size,
            inputs_sha256=digest,
        )
        if path.exists() or score_only:
            _read_result(path, expected)
        paths.append(path)
        inputs.append(expected)

    for group in batched((i for i, p in enumerate(paths) if not p.exists()), batch_size):
        if score_only:
            raise FileNotFoundError(paths[group[0]])
        start = perf_counter()
        sims = [solver_for(data, name, i, inputs[i]["blocks"], **solver_options) for i in group]
        with svd_policy(device, svd_driver):
            if len(sims) == 1 and svd_device == "same":
                rows = [sims[0].run(schedule, time_grid=grid, skip_diagonal_tail=True)]
            else:
                rows = BlockedMpsSimulator.run_batch(
                    sims, schedule, time_grid=grid, skip_diagonal_tail=True, svd_device=svd_device
                )
        arrays = [dict(z=ar.to_numpy(r.z), zz=ar.to_numpy(r.correlation_matrix)) for r in rows]
        seconds = perf_counter() - start
        for i, row, values in zip(group, rows, arrays, strict=True):
            meta = dict(inputs=inputs[i], info=row.info, group=group, group_seconds=seconds)
            _write(paths[i], meta, values)
        print(f"{prefix} seeds {group} completed in {seconds:.2f} s", flush=True)

    rows = []
    plotted = None
    for i, (path, expected) in enumerate(zip(paths, inputs, strict=True)):
        meta, zz = _read_result(path, expected)
        ref = None if refs is None else refs[i]
        result = score({"mps": zz}, ref, {})["mps"]
        if i == 0 and pdf is not None:
            axis, predictions = figure7(pdf, column)
            plotted = score({"mps": zz}, axis, predictions)["mps"]
        rows.append(dict(seed=i, max_bond=meta["info"]["max_bond"], **result))

    def mean(subset):
        if refs is None:
            return None
        return float(np.mean([r["error_percent"] for r in subset]))

    summary = dict(
        name=name,
        duration_ns=duration,
        settings=settings,
        reference_chi=ref_chi,
        table_iii_count=count,
        table_iii_chi=128,
        table_iii_error_percent=target,
        subset_mean_error_percent=mean(rows[:count]),
        all_20_mean_error_percent=mean(rows) if total == 20 else None,
        figure_7_seed_0=plotted,
        instances=rows,
    )
    suffix = "diagnostics" if diagnostics_only else "scores"
    (output / f"{prefix}-{total}-{suffix}.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    return summary


def main():
    cases = {f"{name}-{t}": (name, t) for name, t in CASES}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--case", choices=cases)
    parser.add_argument("--chi", type=int, default=128)
    parser.add_argument("--device", choices=("numpy", "cpu", "cuda"), default="numpy")
    parser.add_argument("--svd-driver", choices=CUDA_DRIVERS)
    parser.add_argument("--svd-device", choices=("same", "cpu"), default="same")
    parser.add_argument("--dtype", choices=("complex64", "complex128"), default="complex64")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--blocks", type=Path)
    parser.add_argument("--balanced-blocks", action="store_true")
    parser.add_argument("--block-order", choices=("input", "weighted"), default="input")
    parser.add_argument("--adaptive-chi", type=int)
    parser.add_argument("--adaptive-tolerance", type=float, default=1e-5)
    parser.add_argument("--all-seeds", action="store_true")
    parser.add_argument("--diagnostics-only", action="store_true")
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--pdf", type=Path)
    options = vars(parser.parse_args())
    selected = options.pop("case")
    if options["blocks"] is not None:
        if selected is None:
            parser.error("A custom block order requires --case.")
        options["blocks"] = json.loads(options["blocks"].read_text())
    for case in [cases[selected]] if selected else cases.values():
        result = run_case(case=case, **options)
        print(case, "mean error (%)", result["subset_mean_error_percent"])


if __name__ == "__main__":
    main()
