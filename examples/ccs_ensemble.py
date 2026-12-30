"""Run or rescore the OC-CCS ensembles in Tables II and III of arXiv:2612.39709v2.

Run as python -m examples.ccs_ensemble DATA OUTPUT. Each case has 20 seeds.
Use --diagnostics-only without the MPS archive and --score-only to add errors
from the saved predictions when the archive becomes available.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import autoray as ar
import numpy as np

from examples.ccs_annealing import (
    CASES,
    FOLDERS,
    anneal_schedule,
    figure7,
    gpu_threshold,
    paper_threshold,
    references,
    score,
    simulator,
)

# Table III, including its footnote a. The diamond OC-CCS row uses seeds 0–4.
# Columns are number of instances, positive kernels, linear, inverse and log errors (%).
TABLE_III = {
    ("cylinder", 2): (20, 20, 1.1145, 0.3159, 0.3955),
    ("cylinder", 7): (20, 20, 2.0201, 0.4189, 0.4258),
    ("cylinder", 20): (20, 0, 28.2200, None, 7.9186),
    ("diamond", 20): (5, 0, 28.8083, None, 9.1018),
    ("dimer", 20): (20, 1, 52.4076, None, 33.2371),
}
# Cylinder controls that require different evolutions from Table III.
# A missing inverse on any seed makes the entire inverse mean unavailable.
BATH_CONTROLS = {
    (2, 16, "conditional"): (0.3995, 0.3122, 0.3268),
    (2, 20, "conditional"): (0.3126, 0.3102, 0.3116),
    (7, 20, "isolated"): (15.5793, None, 3.4171),
    (20, 20, "isolated"): (84.3262, None, 36.9020),
}
METHODS = ("linear", "inverse", "log")
SPINS = {"cylinder": 64, "diamond": 50, "dimer": 54}


def aggregate(rows):
    """Mean of per-instance relative errors, only with complete coverage."""
    summary = {}
    for method in METHODS:
        evaluated = [row["scores"][method] for row in rows if method in row["scores"]]
        errors = [s["error_percent"] for s in evaluated if "error_percent" in s]
        summary[method] = {
            "available": len(evaluated),
            "g1_violations": sum(s["min_G1"] < -1e-10 for s in evaluated),
            "mean_error_percent": (
                float(np.mean(errors)) if errors and len(errors) == len(rows) else None
            ),
        }
    return summary


def summarize(case, rows):
    """Keep the paper subset and all twenty instances separate."""
    if [r["seed"] for r in rows] != list(range(20)):
        raise ValueError("Expected one result for every seed, in order from 0 to 19.")
    count, positive, *targets = TABLE_III[case]
    subset = aggregate(rows[:count])
    for method, target in zip(METHODS, targets, strict=True):
        actual = subset[method]["mean_error_percent"]
        subset[method].update(
            paper_error_percent=target,
            difference_pp=(None if actual is None or target is None else actual - target),
        )
    return {
        "table_iii_seeds": count,
        "paper_positive_kernels": positive,
        "table_iii_subset": subset,
        "all_20": aggregate(rows),
        "instances": rows,
    }


def _write(path, metadata, matrices):
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, metadata=json.dumps(metadata, allow_nan=False), **matrices)
    temporary.replace(path)


def _digest(data, name, seed, schedule):
    instance = data / "instances" / FOLDERS[name] / f"seed{seed:02d}.npz"
    return sha256(instance.read_bytes() + schedule.tobytes()).hexdigest()


def _read(path, case, seed):
    with np.load(path, allow_pickle=False) as saved:
        metadata = json.loads(saved["metadata"].item())
        matrices = {m: saved[m] for m in saved.files if m != "metadata"}
    if (metadata["name"], metadata["duration"]) != case or metadata["seed"] != seed:
        raise ValueError(f"Wrong benchmark case or seed in {path}.")
    failures = set(metadata["failures"])
    if (
        "linear" not in matrices
        or not failures.issubset(METHODS)
        or set(matrices) != set(METHODS) - failures
    ):
        raise ValueError(f"Missing or inconsistent reconstruction in {path}.")
    n = SPINS[case[0]]
    for method, matrix in matrices.items():
        if (
            matrix.shape != (n, n)
            or not np.issubdtype(matrix.dtype, np.floating)
            or not np.isfinite(matrix).all()
            or not np.allclose(matrix, matrix.T, rtol=0, atol=1e-8)
            or not np.allclose(matrix.diagonal(), 1.0, rtol=0, atol=1e-8)
        ):
            raise ValueError(f"Invalid {method} correlation matrix in {path}.")
    return metadata, matrices


def _predict(
    data, path, case, seed, backend, gpu_min_size, memory_budget, cuda_fast_phase=False,
    control=None,
):
    name, duration = case
    q, bath, dt = CASES[case][:3]
    if control is not None:
        q, bath = control
    threshold = paper_threshold(name, duration)
    schedule = anneal_schedule(data, duration)
    settings = dict(
        inputs_sha256=_digest(data, name, seed, schedule),
        core_size=q,
        bath=bath,
        dt=dt,
        backend=backend,
        gpu_min_size=threshold if gpu_min_size == "paper" else gpu_min_size,
        mixed_precision_min_size=threshold if duration != 2 else 1,
        precision="native" if duration == 2 else "mixed",
    )
    if cuda_fast_phase:
        settings["cuda_fast_phase"] = True
    if path.exists():
        previous, _ = _read(path, case, seed)
        if previous["settings"] != settings:
            raise ValueError(
                f"Inputs or execution settings changed for {path}. Use a new output folder."
            )
        return
    from pepsy.backends import backend_numpy, build_backend

    converter = backend_numpy(np.complex128)
    if backend != "numpy":
        import torch

        converter = build_backend(
            backend.removeprefix("torch-"), torch.complex128, set_default=False
        )
    model = simulator(
        data,
        name,
        seed,
        q,
        bath,
        to_backend=converter,
        memory_budget=memory_budget,
        precision=settings["precision"],
        mixed_precision_min_size=settings["mixed_precision_min_size"],
        gpu_min_size=settings["gpu_min_size"],
        cuda_fast_phase=cuda_fast_phase,
    )
    result = model.run(schedule, dt)
    metadata = dict(
        name=name,
        duration=duration,
        seed=seed,
        settings=settings,
        failures=result.failures,
        inverse_min_eigenvalue=result.inverse_min_eigenvalue,
        max_norm_error=result.info["max_norm_error"],
        plan=result.info["execution_plan"],
    )
    _write(path, metadata, {k: ar.to_numpy(v) for k, v in result.matrices.items()})


def run_case(
    data,
    output,
    case,
    *,
    backend="numpy",
    gpu_min_size=None,
    memory_budget="auto",
    score_only=False,
    diagnostics_only=False,
    cuda_fast_phase=False,
    pdf=None,
    control=None,
):
    """Compute missing predictions, or score a saved ensemble without running a simulator."""
    name, duration = case
    if control is not None:
        if name != "cylinder" or (duration, *control) not in BATH_CONTROLS:
            raise ValueError("Expected a Table II cylinder control.")
        if pdf is not None:
            raise ValueError("Figure 7 uses the Table III settings.")
    data, output = Path(data), Path(output)
    chi, column = CASES[case][3:]
    refs = None if diagnostics_only else references(data, name, duration, chi)
    n = SPINS[name]
    if refs is not None and (
        refs.shape != (20, n * (n - 1) // 2)
        or not np.isrealobj(refs)
        or not np.isfinite(refs).all()
        or not np.all(np.linalg.norm(refs, axis=1) > 0)
    ):
        raise ValueError("Expected 20 finite, nonzero upper-triangle MPS references.")
    output.mkdir(parents=True, exist_ok=True)
    prefix = f"{name}-{duration}"
    if control is not None:
        prefix += f"-{control[0]}-{control[1]}"
    rows = []
    settings = None
    plotted = None
    # Retain references-only scoring, but verify provenance when the
    # acquisition inputs are present alongside the King correlations.
    schedule = None
    if score_only and (data / "ADV1.csv").is_file() and (data / "instances").is_dir():
        schedule = anneal_schedule(data, duration)
    for seed in range(20):
        path = output / f"{prefix}-{seed:02d}.npz"
        if not score_only:
            _predict(
                data, path, case, seed, backend, gpu_min_size, memory_budget,
                cuda_fast_phase, control,
            )
        meta, matrices = _read(path, case, seed)
        if schedule is not None and meta["settings"].get("inputs_sha256") != _digest(
            data, name, seed, schedule
        ):
            raise ValueError(f"Inputs changed for {path}.")
        common = {k: v for k, v in meta["settings"].items() if k != "inputs_sha256"}
        expected = (*control, CASES[case][2]) if control else CASES[case][:3]
        actual = tuple(common.get(k) for k in ("core_size", "bath", "dt"))
        if (control or any(v is not None for v in actual)) and actual != expected:
            raise ValueError(f"Wrong bath control for {path}.")
        if settings is not None and settings != common:
            raise ValueError(f"Inconsistent execution settings in {path}.")
        settings = common
        if seed == 0 and pdf is not None:
            # Figure 7 provides a separate seed-zero comparison. Never mix
            # coordinates from a drawing with the archived reference means.
            axis, predictions = figure7(pdf, column)
            plotted = score(matrices, axis, predictions)
        scores = score(matrices, None if refs is None else refs[seed], {})
        rows.append(
            dict(
                seed=seed,
                scores=scores,
                failures=meta["failures"],
                inverse_min_eigenvalue=meta["inverse_min_eigenvalue"],
            )
        )
        print(f"{prefix} seed {seed:02d} completed", flush=True)
    if control is None:
        summary = summarize(case, rows)
    else:
        stats = aggregate(rows)
        for method, target in zip(METHODS, BATH_CONTROLS[(duration, *control)], strict=True):
            actual = stats[method]["mean_error_percent"]
            stats[method].update(
                paper_error_percent=target,
                difference_pp=None if actual is None or target is None else actual - target,
            )
        summary = dict(all_20=stats, instances=rows)
    summary.update(
        name=name,
        duration_ns=duration,
        settings=settings,
        reference_chi=None if refs is None else chi,
        reference_sha256=None if refs is None else sha256(refs.tobytes()).hexdigest(),
        inputs_verified=not score_only or schedule is not None,
        figure_7_seed_0=plotted,
    )
    suffix = "diagnostics" if diagnostics_only else "scores"
    (output / f"{prefix}-{suffix}.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    cases = {f"{name}-{duration}": (name, duration) for name, duration in CASES}
    parser.add_argument("--case", choices=cases, action="append", help="Repeat to select cases")
    parser.add_argument(
        "--bath-controls", action="store_true",
        help="Run the four additional Table II cylinder rows, separately from Table III",
    )
    parser.add_argument("--backend", choices=("numpy", "torch-cpu", "torch-cuda"), default="numpy")
    parser.add_argument("--gpu-min-size", type=gpu_threshold, metavar="N|auto|paper")
    parser.add_argument("--cuda-fast-phase", action="store_true")
    parser.add_argument("--pdf", type=Path, help="Also compare seed 0 with Figure 7 of the v2 PDF")
    parser.add_argument("--memory-budget", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--diagnostics-only", action="store_true", help="Skip MPS scoring")
    parser.add_argument("--score-only", action="store_true", help="Only read existing predictions")
    opts = vars(parser.parse_args())
    chosen = opts.pop("case")
    if opts.pop("bath_controls"):
        if opts["pdf"] is not None or any(cases[k][0] != "cylinder" for k in chosen or ()):
            parser.error("--bath-controls requires cylinder cases and no --pdf.")
        for duration, q, bath in BATH_CONTROLS:
            if chosen is None or f"cylinder-{duration}" in chosen:
                summary = run_case(case=("cylinder", duration), control=(q, bath), **opts)
                print(duration, q, bath, "Table II", summary["all_20"])
        return
    for key in chosen or cases:
        summary = run_case(case=cases[key], **opts)
        print(key, "Table III subset", summary["table_iii_subset"])
        print(key, "all 20", summary["all_20"])
        if summary["figure_7_seed_0"] is not None:
            print(key, "Figure 7 seed 0", summary["figure_7_seed_0"])


if __name__ == "__main__":
    main()
