"""Prepare or evolve the 98-spin benchmark or the complete 10 x 10 Ising wall."""

import argparse
import importlib.util
import json
import shlex
from pathlib import Path
from time import perf_counter

import numpy as np

from pepsy.vmc import (
    AdaptiveSamplingConfig,
    AnalyticIsingVMC,
    AnalyticRegularization,
    SamplingConfig,
)


def wall(bond, *, full_grid=False):
    """Start at 0.10 using one (D=2) or two (D=4) Strang steps."""
    steps = {2: 1, 4: 2}[bond]
    dt = 0.1 / steps
    rx = np.cos(dt / 2) * np.eye(2) - 1j * np.sin(dt / 2) * np.eye(2)[::-1]
    weights = np.array(
        [np.sqrt(np.cos(dt)) * np.ones(2), np.sqrt(1j * np.sin(dt)) * np.array([1, -1])]
    )
    sites = set(np.ndindex(10, 10))
    if not full_grid:
        sites -= {(0, 9), (9, 0)}
    tensors = {}
    for i, j in sorted(sites):
        spinor = (
            [-0.12600429248272813, 0.9920296962671667]
            if j < 5
            else [0.9920296962671667, -0.1260042924827281]
        )
        neighbors = ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1))
        dims = tuple(bond if s in sites else 1 for s in neighbors)
        indices = np.indices(dims).reshape(4, -1)
        v = np.broadcast_to(rx @ np.asarray(spinor, complex), (indices.shape[1], 2)).copy()
        for bit in range(steps):
            for k, site in enumerate(neighbors):
                if site in sites:
                    v *= weights[(indices[k] >> bit) & 1]
            v = v @ rx.T
            if bit + 1 < steps:
                v = v @ rx.T
        tensors[i, j] = v.reshape(*dims, 2)
    return tensors


def readout(model, signs, seed, n, mix, draws):
    config = SamplingConfig(n_chains=n, n_samples=draws * n, burn_in=12, thin=2, seed=seed)
    samples = model.sample(
        config, initial=np.tile(signs, (n, 1)), metropolis_mix=mix, imbalance_signs=signs
    )
    energy = model.measure_samples(samples)
    x = samples.configs
    a, b = model.edges.T
    values = dict(
        energy=energy.local_values.real / model.n_sites,
        imaginary=energy.local_values.imag / model.n_sites,
        imbalance=(x * signs).mean(-1),
        length=(x[..., a] != x[..., b]).sum(-1),
    )
    result = {}
    result["energy_split_rhat"] = energy.diagnostics["energy"]["split_rhat"]
    result["imbalance_split_rhat"] = samples.diagnostics["mixing"]["imbalance"]["split_rhat"]
    result["length_split_rhat"] = samples.diagnostics["mixing"]["wall_length"]["split_rhat"]
    for name, series in values.items():
        means = series.mean(0)
        result[name] = float(means.mean())
        result[name + "_se"] = float(means.std(ddof=1) / np.sqrt(n))
        variance = means.var(ddof=1)
        if variance > 0:
            result[name + "_ess"] = min(series.size, float(n * series.var(ddof=1) / variance))
    return result, x, energy.local_values


def run(args, comm, bond, seed):
    root = comm is None or comm.rank == 0
    folder = args.out / f"D{bond}_s{seed}"
    t = perf_counter()
    model = AnalyticIsingVMC(
        wall(bond, full_grid=args.full_grid),
        J=-1,
        h=-1,
        chi=args.chi,
        cutoff=1.0e-8,
        comm=comm,
        device=args.device,
    )
    signs = np.array([1 if j >= 5 else -1 for i, j in model.sites])
    n = args.train + 2 * args.reserve
    config = SamplingConfig(
        n_chains=n, n_samples=n * args.draws, seed=seed, burn_in=args.burn, thin=args.thin
    )
    rng = np.random.default_rng([seed, 1001])
    initial = signs * np.where(rng.random((n, len(signs))) < (1 - np.sqrt(15) / 4) / 2, -1, 1)
    adaptive = None
    if args.max_draws is not None:
        adaptive = AdaptiveSamplingConfig(
            max_draws_per_chain=args.max_draws,
            target_ess=args.target_ess,
            max_split_rhat=args.max_split_rhat,
            require_convergence=args.require_mixing,
        )
    regularization = AnalyticRegularization(
        gauge_sweeps=args.gauge_sweeps,
        svd_rcond=args.svd_rcond,
        validation_sigma=args.validation_sigma,
        max_relative_update=args.max_relative_update,
    )
    driver = model.make_tdvp_driver(
        sampling=config,
        dt=args.dt,
        t0=0.1,
        initial=initial,
        validation_chains=args.reserve,
        heldout_chains=args.reserve,
        diag_shift=args.shifts,
        metropolis_mix=args.mix,
        previous_velocity_weight=args.previous_velocity_weight,
        max_heldout_error=args.max_heldout_error,
        energy_window_per_site=args.energy_window_per_site,
        adaptive=adaptive,
        imbalance_signs=signs,
        regularization=None if regularization == AnalyticRegularization() else regularization,
    )
    if args.resume is not None:
        driver.load_checkpoint(args.resume)
        if driver.steps > args.steps:
            raise ValueError("--steps is the total step count and precedes the checkpoint")
    max_train = args.train * (args.max_draws or args.draws)
    meta = dict(
        vars(args),
        bond=bond,
        seed=seed,
        sites=model.n_sites,
        edges=len(model.edges),
        end_time=round(0.1 + args.steps * args.dt, 12),
        training_draws_per_stage=[args.train * args.draws, max_train],
        max_single_gram_mib=16 * max_train**2 / 2**20,
        max_full_design_mib=16 * model.n_params * n * (args.max_draws or args.draws) / 2**20,
        readout_samples=args.readout * args.readout_draws,
        out=str(args.out),
        resume=None if args.resume is None else str(args.resume),
        start_step=driver.steps,
        ranks=None if args.dry_run else (1 if comm is None else comm.size),
        n_params=model.n_params,
        setup_seconds=perf_counter() - t,
    )
    if args.dry_run:
        # Never initialize MPI/CUDA, create output folders or sample in preflight.
        if args.mpi:
            meta["mpi4py_discoverable"] = importlib.util.find_spec("mpi4py") is not None
        print(json.dumps(meta, indent=2, allow_nan=False))
        return
    if root:
        folder.mkdir(parents=True, exist_ok=False)
        if args.device.startswith("cuda"):
            import torch

            start = perf_counter()
            meta["gpu"] = torch.cuda.get_device_name(args.device)
            torch.ones(1, device=args.device)
            torch.cuda.synchronize(args.device)
            torch.cuda.reset_peak_memory_stats(args.device)
            meta["cuda_init_seconds"] = perf_counter() - start
        (folder / "settings.json").write_text(json.dumps(meta, indent=2))
    if comm is not None:
        comm.Barrier()
    last_saved = driver.steps
    for step in range(driver.steps + 1, args.steps + 1):
        start_time = driver.time
        try:
            stages = driver.step()
        except FloatingPointError:
            # No state from a rejected midpoint is published.
            if driver.steps > last_saved:
                driver.save_checkpoint(folder / f"step{driver.steps:04d}.npz")
            raise
        if step == args.steps or step % args.checkpoint_every == 0:
            driver.save_checkpoint(folder / f"step{step:04d}.npz")
            last_saved = step
        if root:
            for i, stage in enumerate(stages):
                stage["time"] = start_time + i * args.dt / 2
                stage["imbalance"] = float(stage.pop("mean_spins") @ signs / len(signs))
                stage["length"] = (len(model.edges) - stage.pop("mean_zz")) / 2
                stage["energy"], stage["imaginary"] = np.array(
                    [stage["energy"].real, stage["energy"].imag]
                ) / len(signs)
            record = dict(step=step, time=driver.time, stages=stages)
            if args.device.startswith("cuda"):
                record["peak_cuda_bytes"] = torch.cuda.max_memory_allocated(args.device)
            with (folder / "steps.jsonl").open("a") as f:
                print(json.dumps(record, allow_nan=False), file=f)
            print(
                f"D={bond} seed={seed} t={driver.time:.3f} start E/N={stages[0]['energy']:.6f} "
                f"draws/chain={[s['draws_per_chain'] for s in stages]} "
                f"mixing={[s['sampling_status'] for s in stages]} "
                f"start held={stages[0]['heldout_error']} elapsed={perf_counter() - t:.1f}s",
                flush=True,
            )
    result, spins, values = readout(
        model, signs, seed + 1000000, args.readout, args.mix, args.readout_draws
    )
    if root:
        np.savez(folder / "readout.npz", configs=spins, energies=values)
        (folder / "readout.json").write_text(json.dumps(result, indent=2, allow_nan=False))
        print(result, flush=True)


class WallParser(argparse.ArgumentParser):
    def convert_arg_line_to_args(self, arg_line):
        return shlex.split(arg_line, comments=True)


def main():
    parser = WallParser(description=__doc__, fromfile_prefix_chars="@")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--dry-run",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Validate and print settings without starting a calculation",
    )
    parser.add_argument("--full-grid", action="store_true", help="Include both missing corners")
    parser.add_argument("--resume", type=Path, help="Resume a single trajectory in a fresh folder")
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument("--mpi", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--bonds", nargs="+", type=int, choices=(2, 4), default=[2, 4])
    parser.add_argument("--seeds", nargs="+", type=int, default=[20261227, 20261228, 20261229])
    parser.add_argument("--steps", type=int, default=59, help="Total steps including resumed steps")
    parser.add_argument("--dt", type=float, default=0.1)
    parser.add_argument("--train", type=int, default=128)
    parser.add_argument("--reserve", type=int, default=32)
    parser.add_argument("--draws", type=int, default=1, help="Initial retained draws per chain")
    parser.add_argument("--max-draws", type=int, help="Hard limit per chain for adaptive sampling")
    parser.add_argument(
        "--target-ess", type=float, help="Minimum effective count per spin observable"
    )
    parser.add_argument("--max-split-rhat", type=float)
    parser.add_argument(
        "--require-mixing", action="store_true", help="Reject an unmet sampling target"
    )
    parser.add_argument("--thin", type=int, default=1)
    parser.add_argument("--burn", type=int, default=0)
    parser.add_argument("--mix", type=float, default=0.5)
    parser.add_argument("--previous-velocity-weight", type=float, default=0.0)
    parser.add_argument("--max-heldout-error", type=float)
    parser.add_argument("--energy-window-per-site", type=float, nargs=2, metavar=("LOW", "HIGH"))
    parser.add_argument("--shifts", nargs="+", type=float, default=[1.0e-4, 1.0e-3, 1.0e-2])
    parser.add_argument("--gauge-sweeps", type=int, default=0)
    parser.add_argument("--svd-rcond", type=float)
    parser.add_argument("--validation-sigma", type=float, default=0.0)
    parser.add_argument("--max-relative-update", type=float)
    parser.add_argument("--chi", type=int, default=48)
    parser.add_argument("--readout", type=int, default=128)
    parser.add_argument("--readout-draws", type=int, default=8)
    args = parser.parse_args()
    targets_set = args.target_ess is not None or args.max_split_rhat is not None
    if (args.max_draws is not None) != targets_set or (args.require_mixing and not targets_set):
        parser.error("Adaptive sampling needs --max-draws and --target-ess or --max-split-rhat")
    if args.resume is not None and len(args.bonds) * len(args.seeds) != 1:
        parser.error("--resume requires one bond dimension and one seed")
    if args.checkpoint_every < 1:
        parser.error("--checkpoint-every must be positive")
    if args.steps < 1 or args.train < 1 or args.readout < 2 or args.readout_draws < 1:
        parser.error("Use positive step and training counts, and at least two readout chains")
    comm = None
    if args.mpi and not args.dry_run:
        from mpi4py import MPI

        comm = MPI.COMM_WORLD
    targets = [args.out / f"D{d}_s{s}" for d in args.bonds for s in args.seeds]
    if len(set(targets)) != len(targets) or any(path.exists() for path in targets):
        raise ValueError("Each trajectory needs a distinct new folder")
    if comm is not None:
        comm.Barrier()
    for seed in args.seeds:
        for bond in args.bonds:
            run(args, comm, bond, seed)


if __name__ == "__main__":
    main()
