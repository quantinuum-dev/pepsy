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
    add_solver_options,
    layout_options,
    validate_svd,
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
        or info.get("cutoff", 1e-7) != expected["settings"].get("cutoff", 1e-7)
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
    cutoff=1e-7,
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
    predict_seed=None,
):
    """Compute all missing members, then report only complete arithmetic means."""
    name, duration = case
    count, target = TABLE_III_MPS[case]
    total = 20 if all_seeds else count
    if predict_seed is not None:
        if not 0 <= predict_seed < total:
            raise ValueError(f"Expected a seed from 0 through {total - 1}.")
        if score_only or batch_size != 1 or pdf is not None:
            raise ValueError("Single-seed prediction requires batch size one and no scoring.")
        diagnostics_only = True
    if batch_size < 1 or (batch_size > 1 and device == "numpy"):
        raise ValueError("Use a positive batch size and a Torch device for batches above one.")
    validate_svd(device, svd_driver, svd_device)
    search, block_order = layout_options(name, blocks, block_order, balanced_blocks)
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
    # Older files already imply the default cutoff. Preserve their resume key.
    if cutoff != 1e-7:
        solver_options["cutoff"] = cutoff
    settings = solver_options.copy()
    if svd_driver is not None:
        settings["svd_driver"] = svd_driver
    if svd_device != "same":
        settings["svd_device"] = svd_device
    if search == "balanced":
        settings["balanced_blocks"] = True
    elif search:
        settings["layout"] = search
    output.mkdir(parents=True, exist_ok=True)
    prefix = f"{name}-{duration}-{chi}"
    grid = integration_grid(duration)
    schedule = anneal_schedule(data, duration)
    paths, inputs = [], []
    # Give separate workers disjoint output files. Only the subsequent
    # full-case pass may score the ensemble or write its summary.
    seeds = range(total) if predict_seed is None else (predict_seed,)
    for seed in seeds:
        path = output / f"{prefix}-{seed:02d}.npz"
        instance = data / "instances" / FOLDERS[name] / f"seed{seed:02d}.npz"
        digest = sha256(instance.read_bytes() + schedule.tobytes() + grid.tobytes()).hexdigest()
        if search:
            order = find_balanced_blocks(data, name, seed, ring_search=search == "ring-search")
        expected = dict(
            name=name,
            duration=duration,
            seed=seed,
            settings=settings,
            blocks=order,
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
        sims = [
            solver_for(data, name, inputs[i]["seed"], inputs[i]["blocks"], **solver_options)
            for i in group
        ]
        with svd_policy(device, svd_driver):
            if len(sims) == 1:
                rows = [
                    sims[0].run(
                        schedule, time_grid=grid, skip_diagonal_tail=True, svd_device=svd_device
                    )
                ]
            else:
                rows = BlockedMpsSimulator.run_batch(
                    sims, schedule, time_grid=grid, skip_diagonal_tail=True, svd_device=svd_device
                )
        arrays = [dict(z=ar.to_numpy(r.z), zz=ar.to_numpy(r.correlation_matrix)) for r in rows]
        seconds = perf_counter() - start
        members = tuple(inputs[i]["seed"] for i in group)
        for i, row, values in zip(group, rows, arrays, strict=True):
            meta = dict(inputs=inputs[i], info=row.info, group=members, group_seconds=seconds)
            _write(paths[i], meta, values)
        print(f"{prefix} seeds {members} completed in {seconds:.2f} s", flush=True)

    if predict_seed is not None:
        _read_result(paths[0], inputs[0])
        return None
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
        reference_sha256=None if refs is None else sha256(refs.tobytes()).hexdigest(),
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
    add_solver_options(parser, chi=128)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--all-seeds", action="store_true")
    parser.add_argument("--diagnostics-only", action="store_true")
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument(
        "--predict-seed", type=int, help="Save one seed for a later complete --score-only pass"
    )
    parser.add_argument("--pdf", type=Path)
    options = vars(parser.parse_args())
    selected = options.pop("case")
    if options["predict_seed"] is not None and selected is None:
        parser.error("--predict-seed requires --case.")
    if options["block_order"] == "ring-search" and (
        selected is None or cases[selected][0] != "cylinder"
    ):
        parser.error("Ring search requires a cylinder --case.")
    if options["blocks"] is not None:
        if selected is None:
            parser.error("A custom block order requires --case.")
        options["blocks"] = json.loads(options["blocks"].read_text())
    for case in [cases[selected]] if selected else cases.values():
        result = run_case(case=case, **options)
        if result is not None:
            print(case, "mean error (%)", result["subset_mean_error_percent"])


if __name__ == "__main__":
    main()
