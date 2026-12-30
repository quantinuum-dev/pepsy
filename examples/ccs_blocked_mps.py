"""Run MPS-CCS on the King instances with the ADV1 anneal from Appendix D.2.

Use python -m examples.ccs_blocked_mps DATA --name cylinder --duration 2 --chi 8.
For author-specified block orders, supply a JSON list of lists of spin numbers.
"""

import argparse
from contextlib import nullcontext
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import autoray as ar
import numpy as np

from examples.ccs_annealing import (
    CASES,
    FOLDERS,
    anneal_schedule,
    figure7,
    load_instance,
    reference,
    score,
)
from pepsy.backends import backend_numpy, build_backend
from pepsy.optimizers import BlockedMpsSimulator

CUDA_DRIVERS = ("gesvd", "gesvdj")


def svd_policy(device, driver):
    """Scope an explicit CUDA solver choice to the benchmark run."""
    if driver is None:
        return nullcontext()
    if device != "cuda" or driver not in CUDA_DRIVERS:
        raise ValueError("Select a CUDA device and an exact driver (gesvd or gesvdj).")
    from pepsy.backends import TorchLinalgConfig

    return TorchLinalgConfig(svd_driver=driver).activated()


def default_blocks(name):
    """Spin numbers in MPS order. Only the dimer ordering is specified in full."""
    if name == "dimer":
        return [
            (a, a + 27) for x, y, z in product(range(3), repeat=3) for a in (x + 3 * y + 9 * z,)
        ]
    if name == "cylinder":
        return [
            tuple(range(row + i, row + j))
            for row in range(0, 64, 8)
            for i, j in ((0, 3), (3, 6), (6, 8))
        ]
    if name == "diamond":
        return [tuple(range(i, min(i + 3, 50))) for i in range(0, 50, 3)]
    raise ValueError(f"Unknown lattice {name}")


def integration_grid(duration):
    """Full integration boundaries, including the optional diagonal tail."""
    if duration == 20:
        return np.concatenate(
            (np.linspace(0, 9, 361), np.linspace(9, 11, 41)[1:], np.linspace(11, 20, 91)[1:])
        )
    return np.linspace(0, duration, 200 * duration + 1)


def converter(device, dtype):
    if device == "numpy":
        return backend_numpy(dtype=getattr(np, dtype))
    import torch

    return build_backend(device, getattr(torch, dtype), set_default=False)


def solver_for(data, name, seed, blocks, *, device, dtype, **options):
    """Build the same single-instance solver for CLI and ensemble runs."""
    lattice, bonds = load_instance(data, name, seed)
    if name == "cylinder":
        blocks = [[divmod(i, 8) for i in b] for b in blocks]
    return BlockedMpsSimulator(
        "ground",
        lattice=lattice,
        blocks=blocks,
        hamiltonian=bonds,
        grouping="edges" if name == "diamond" else "min-span",
        to_backend=converter(device, dtype),
        **options,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--name", choices=FOLDERS, default="cylinder")
    parser.add_argument("--duration", type=int, choices=(2, 7, 20), default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--chi", type=int, default=8)
    parser.add_argument("--blocks", type=Path)
    parser.add_argument("--block-order", choices=("input", "weighted"), default="input")
    parser.add_argument("--adaptive-chi", type=int, help="Soft rank before loss-based expansion.")
    parser.add_argument("--adaptive-tolerance", type=float, default=1e-5)
    parser.add_argument("--symmetry", action="store_true", help="Use Symmray Z2 sectors.")
    parser.add_argument("--compression", choices=("star", "quimb"), default="star")
    parser.add_argument("--diagnostics", action="store_true", help="Check each star split.")
    parser.add_argument(
        "--overlap-diagnostics",
        action="store_true",
        help="Contract target overlaps during imaginary-time preparation.",
    )
    parser.add_argument("--device", choices=("numpy", "cpu", "cuda"), default="numpy")
    parser.add_argument("--svd-driver", choices=CUDA_DRIVERS, help="CUDA driver for star compression.")
    parser.add_argument("--dtype", choices=("complex64", "complex128"), default="complex64")
    parser.add_argument("--pdf", type=Path, help="Use the v2 Figure 7 seed-zero reference.")
    parser.add_argument("--reference", action="store_true", help="Read the King MPS archive.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if (args.name, args.duration) not in CASES:
        parser.error("For diamond and dimer use --duration 20.")
    if args.pdf and (args.seed != 0 or args.reference):
        parser.error("Use --pdf for seed zero alone or --reference for archive data.")
    if args.svd_driver and (args.device != "cuda" or args.compression != "star"):
        parser.error("--svd-driver requires --device cuda and --compression star.")
    _, _, _, ref_chi, column = CASES[args.name, args.duration]
    ref, predictions = None, {}
    if args.pdf:
        ref, predictions = figure7(args.pdf, column)
    elif args.reference:
        ref = reference(args.data, args.name, args.duration, ref_chi, args.seed)
    schedule = anneal_schedule(args.data, args.duration)
    blocks = json.loads(args.blocks.read_text()) if args.blocks else default_blocks(args.name)
    start = perf_counter()
    solver = solver_for(
        args.data,
        args.name,
        args.seed,
        blocks,
        device=args.device,
        dtype=args.dtype,
        chi=args.chi,
        block_order=args.block_order,
        adaptive_chi=args.adaptive_chi,
        adaptive_tolerance=args.adaptive_tolerance,
        spin_flip_symmetry=args.symmetry,
        compression=args.compression,
        diagnostics=args.diagnostics,
        overlap_diagnostics=args.overlap_diagnostics,
    )
    with svd_policy(args.device, args.svd_driver):
        result = solver.run(
            schedule, time_grid=integration_grid(args.duration), skip_diagonal_tail=True
        )
    zz = ar.to_numpy(result.correlation_matrix)
    seconds = perf_counter() - start
    if args.output:
        np.savez(args.output, z=ar.to_numpy(result.z), zz=zz)
    print(
        json.dumps(
            {
                "lattice": args.name,
                "seed": args.seed,
                "dtype": args.dtype,
                "device": args.device,
                "svd_driver": args.svd_driver,
                "seconds": seconds,
                "order": str(args.blocks)
                if args.blocks
                else ("Appendix D.2" if args.name == "dimer" else "example order"),
                **result.info,
                **score({"mps": zz}, ref, predictions)["mps"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
