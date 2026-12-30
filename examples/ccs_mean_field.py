"""Compare the 4x4 periodic transverse Ising quench on NumPy or Torch."""

import argparse

import autoray as ar
import numpy as np

from pepsy.backends import backend_numpy, build_backend
from pepsy.operators import ClusterLattice
from pepsy.optimizers import CoherentCoreSimulator
from pepsy.tensors import ps_to_mps


def compare(*, to_backend=None, include_clusters=False):
    """Return native exact and two-strip <M_Z²> traces at the same Trotter step."""
    lattice = ClusterLattice.square(4, 4, cyclic=True)
    psi = ps_to_mps(16, theta=np.pi / 36)
    strips = [[(i, j) for i in rows for j in range(4)] for rows in ((0, 1, 2), (0, 2, 3))]
    dt = 0.25
    reads = range(1, 21)
    # H = 2 sum X - sum ZZ in angular-frequency units.
    schedule = [(t, -1 / np.pi, 1 / (2 * np.pi)) for t in (0, 5)]
    full = CoherentCoreSimulator(
        psi,
        lattice=lattice,
        core_size=16,
        hamiltonian=-1,
        reconstruction="linear",
        to_backend=to_backend,
    )
    exact = full.run_trajectory(schedule, dt, read_steps=reads)
    traces = {"full": ar.do("stack", [r.z_sq for r in exact.values()])}
    period = list(full.ising_gates([schedule[0], (dt, *schedule[0][1:])], dt))

    baths = {name: None for name in ("isolated", "mean-field", "self-consistent", "conditional")}
    if include_clusters:
        # Each strip leaves one row outside. Its intersection leaves two.
        for name, width in (("pairs", 2), ("rows", 4)):
            baths[name] = [
                [(i, j + k) for k in range(width)] for i in range(4) for j in range(0, 4, width)
            ]
    for name, clusters in baths.items():
        bath = name if clusters is None else "self-consistent"
        options = dict(
            lattice=lattice,
            core_size=12,
            regions=strips,
            bath=bath,
            bath_clusters=clusters,
            reconstruction="log",
            to_backend=to_backend,
        )
        model = CoherentCoreSimulator(psi, hamiltonian=-1, **options)
        results = model.run_trajectory(schedule, dt, read_steps=reads)
        traces[name] = ar.do("stack", [r.z_sq for r in results.values()])
        if bath != "conditional":
            replay = CoherentCoreSimulator(psi, period, **options)
            circuit = replay.run_trajectory(steps=len(reads), read_steps=reads)
            for observable, atol in (("z", 1e-11), ("correlation_matrix", 1e-10)):
                # Keep both trajectories on the selected device and transfer one
                # scalar per comparison to the host for the benchmark check.
                errors = [
                    abs(getattr(circuit[k], observable) - getattr(results[k], observable)).max()
                    for k in reads
                ]
                worst = ar.do("stack", errors).max().item()
                if not worst <= atol:
                    raise AssertionError(f"{name} {observable} replay error {worst} exceeds {atol}")
    return traces


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--clusters", action="store_true", help="Also evolve pairs and rows in the bath."
    )
    parser.add_argument("--backend", choices=("numpy", "torch-cpu", "torch-cuda"), default="numpy")
    args = parser.parse_args()
    if args.backend == "numpy":
        convert = backend_numpy(dtype=np.complex128)
    else:
        import torch

        device = args.backend.removeprefix("torch-")
        if device == "cuda" and not torch.cuda.is_available():
            parser.error("Torch CUDA requires a visible GPU.")
        convert = build_backend(device, dtype=torch.complex128, set_default=False)
    traces = compare(to_backend=convert, include_clusters=args.clusters)
    print(f"{'Bath':>16} {'MAE':>10} {'Max error':>10}")
    for name, values in traces.items():
        error = abs(values - traces["full"])
        print(f"{name:>16} {error.mean().item():10.6f} {error.max().item():10.6f}")
