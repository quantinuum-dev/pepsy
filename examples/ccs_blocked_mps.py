"""Run MPS-CCS on the King instances with the ADV1 anneal from Appendix D.2.

Use python -m examples.ccs_blocked_mps DATA --name cylinder --duration 2 --chi 8.
For author-specified block orders, supply a JSON list of lists of spin numbers.
"""

import argparse
from contextlib import nullcontext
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
from examples.ccs_layout import balanced_blocks, default_blocks
from pepsy.backends import backend_numpy, build_backend
from pepsy.optimizers import BlockedMpsSimulator

CUDA_DRIVERS = ("gesvd", "gesvdj")


def add_solver_options(parser, *, chi):
    """Use identical numerical flags on the single-seed and ensemble runners."""
    parser.add_argument("--chi", type=int, default=chi)
    parser.add_argument(
        "--cutoff", type=float, default=1e-7, help="Relative discarded squared weight."
    )
    parser.add_argument("--blocks", type=Path, help="JSON groups of spin numbers in MPS order.")
    parser.add_argument(
        "--block-order",
        choices=("input", "weighted", "balanced", "ring-search"),
        default="input",
        help="Balanced selects groups and order. Ring search tries all eight cylinder offsets.",
    )
    parser.add_argument(
        "--balanced-blocks", action="store_true", help="Alias for --block-order balanced."
    )
    parser.add_argument("--adaptive-chi", type=int, help="Soft rank before loss-based expansion.")
    parser.add_argument("--adaptive-tolerance", type=float, default=1e-5)
    parser.add_argument("--device", choices=("numpy", "cpu", "cuda"), default="numpy")
    parser.add_argument(
        "--svd-driver", choices=CUDA_DRIVERS, help="CUDA driver for star compression."
    )
    parser.add_argument("--svd-device", choices=("same", "cpu"), default="same")
    parser.add_argument("--dtype", choices=("complex64", "complex128"), default="complex64")


def validate_svd(device, driver, svd_device, compression="star"):
    if driver is not None and (
        device != "cuda" or driver not in CUDA_DRIVERS or compression != "star"
    ):
        raise ValueError("Select CUDA, star compression and an exact driver (gesvd or gesvdj).")
    if svd_device not in ("same", "cpu") or (
        svd_device == "cpu"
        and (device not in ("cpu", "cuda") or driver is not None or compression != "star")
    ):
        raise ValueError(
            "Use --svd-device cpu with a Torch device, star compression and no CUDA SVD driver."
        )


def layout_options(name, blocks, block_order, balanced_blocks):
    """Separate the geometry search from the solver's intact-block permutation."""
    if balanced_blocks:
        if block_order not in ("input", "balanced"):
            raise ValueError("--balanced-blocks selects both the partition and the order.")
        block_order = "balanced"
    if block_order in ("balanced", "ring-search"):
        if blocks is not None:
            raise ValueError("The layout search selects both the partition and the order.")
        if block_order == "ring-search" and name != "cylinder":
            raise ValueError("Ring search requires a cylinder.")
        return block_order, "input"
    if block_order not in ("input", "weighted"):
        raise ValueError("Unknown block order.")
    return None, block_order


def svd_policy(device, driver):
    """Scope an explicit CUDA solver choice to the benchmark run."""
    if driver is None:
        return nullcontext()
    validate_svd(device, driver, "same")
    from pepsy.backends import TorchLinalgConfig

    return TorchLinalgConfig(svd_driver=driver).activated()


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
    add_solver_options(parser, chi=8)
    parser.add_argument("--symmetry", action="store_true", help="Use Symmray Z2 sectors.")
    parser.add_argument("--compression", choices=("star", "quimb"), default="star")
    parser.add_argument("--diagnostics", action="store_true", help="Check each star split.")
    parser.add_argument(
        "--overlap-diagnostics",
        action="store_true",
        help="Contract target overlaps during imaginary-time preparation.",
    )
    parser.add_argument("--pdf", type=Path, help="Use the v2 Figure 7 seed-zero reference.")
    parser.add_argument("--reference", action="store_true", help="Read the King MPS archive.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if (args.name, args.duration) not in CASES:
        parser.error("For diamond and dimer use --duration 20.")
    if args.pdf and (args.seed != 0 or args.reference):
        parser.error("Use --pdf for seed zero alone or --reference for archive data.")
    try:
        validate_svd(args.device, args.svd_driver, args.svd_device, args.compression)
        search, order = layout_options(
            args.name, args.blocks, args.block_order, args.balanced_blocks
        )
    except ValueError as exc:
        parser.error(str(exc))
    _, _, _, ref_chi, column = CASES[args.name, args.duration]
    ref, predictions = None, {}
    if args.pdf:
        ref, predictions = figure7(args.pdf, column)
    elif args.reference:
        ref = reference(args.data, args.name, args.duration, ref_chi, args.seed)
    schedule = anneal_schedule(args.data, args.duration)
    start = perf_counter()
    if search:
        blocks = balanced_blocks(
            args.data, args.name, args.seed, ring_search=search == "ring-search"
        )
        label = search
    elif args.blocks:
        blocks = json.loads(args.blocks.read_text())
        label = str(args.blocks)
    else:
        blocks = default_blocks(args.name)
        label = "Appendix D.2" if args.name == "dimer" else "example order"
    solver = solver_for(
        args.data,
        args.name,
        args.seed,
        blocks,
        device=args.device,
        dtype=args.dtype,
        chi=args.chi,
        cutoff=args.cutoff,
        block_order=order,
        adaptive_chi=args.adaptive_chi,
        adaptive_tolerance=args.adaptive_tolerance,
        spin_flip_symmetry=args.symmetry,
        compression=args.compression,
        diagnostics=args.diagnostics,
        overlap_diagnostics=args.overlap_diagnostics,
    )
    with svd_policy(args.device, args.svd_driver):
        result = solver.run(
            schedule,
            time_grid=integration_grid(args.duration),
            skip_diagonal_tail=True,
            svd_device=args.svd_device,
        )
    zz = ar.to_numpy(result.correlation_matrix)
    seconds = perf_counter() - start
    report = {
        **result.info,
        "duration_ns": args.duration,
        "lattice": args.name,
        "seed": args.seed,
        "dtype": args.dtype,
        "device": args.device,
        "svd_driver": args.svd_driver,
        "seconds": seconds,
        "order": label,
        "block_order": search or order,
        "svd_device": args.svd_device,
        "input_blocks": blocks,
        "blocks": [blocks[i] for i in result.info.get("block_permutation", range(len(blocks)))],
        **score({"mps": zz}, ref, predictions)["mps"],
    }
    encoded = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        np.savez(args.output, z=ar.to_numpy(result.z), zz=zz, metadata=encoded)
    print(encoded)


if __name__ == "__main__":
    main()
