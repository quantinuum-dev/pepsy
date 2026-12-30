"""Run or rescore the five OC-CCS ensembles in Table III of arXiv:2612.39709v2.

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


def _predict(data, path, case, seed, backend, gpu_min_size, memory_budget, cuda_fast_phase=False):
    name, duration = case
    q, bath, dt = CASES[case][:3]
    threshold = paper_threshold(name, duration)
    schedule = anneal_schedule(data, duration)
    instance = data / "instances" / FOLDERS[name] / f"seed{seed:02d}.npz"
    settings = dict(
        inputs_sha256=sha256(instance.read_bytes() + schedule.tobytes()).hexdigest(),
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
):
    """Compute missing predictions, or score a saved ensemble without running a simulator."""
    name, duration = case
    data, output = Path(data), Path(output)
    chi, column = CASES[case][3:]
    refs = None if diagnostics_only else references(data, name, duration, chi)
    n = SPINS[name]
    if refs is not None and (
        refs.shape != (20, n * (n - 1) // 2)
        or not np.isfinite(refs).all()
        or not np.all(np.linalg.norm(refs, axis=1) > 0)
    ):
        raise ValueError("Expected 20 finite, nonzero upper-triangle MPS references.")
    output.mkdir(parents=True, exist_ok=True)
    prefix = f"{name}-{duration}"
    rows = []
    settings = None
    plotted = None
    for seed in range(20):
        path = output / f"{prefix}-{seed:02d}.npz"
        if not score_only:
            _predict(data, path, case, seed, backend, gpu_min_size, memory_budget, cuda_fast_phase)
        meta, matrices = _read(path, case, seed)
        common = {k: v for k, v in meta["settings"].items() if k != "inputs_sha256"}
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
    summary = summarize(case, rows)
    summary.update(
        name=name,
        duration_ns=duration,
        settings=settings,
        reference_chi=None if refs is None else chi,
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
    parser.add_argument("--backend", choices=("numpy", "torch-cpu", "torch-cuda"), default="numpy")
    parser.add_argument("--gpu-min-size", type=gpu_threshold, metavar="N|auto|paper")
    parser.add_argument("--cuda-fast-phase", action="store_true")
    parser.add_argument("--pdf", type=Path, help="Also compare seed 0 with Figure 7 of the v2 PDF")
    parser.add_argument("--memory-budget", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--diagnostics-only", action="store_true", help="Skip MPS scoring")
    parser.add_argument("--score-only", action="store_true", help="Only read existing predictions")
    opts = vars(parser.parse_args())
    for key in opts.pop("case") or cases:
        summary = run_case(case=cases[key], **opts)
        print(key, "Table III subset", summary["table_iii_subset"])
        print(key, "all 20", summary["all_20"])
        if summary["figure_7_seed_0"] is not None:
            print(key, "Figure 7 seed 0", summary["figure_7_seed_0"])


if __name__ == "__main__":
    main()
