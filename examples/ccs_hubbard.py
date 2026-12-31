"""Measure spin and occupation moments for the circuits of arXiv:2612.29058.

Run with python -m examples.ccs_hubbard --case chain60 --core-size 10
or python -m examples.ccs_hubbard --case chain16 --block-size 2 --chi 16.
"""

import argparse
from contextlib import contextmanager
import csv
from itertools import combinations, product
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from pepsy.backends import backend_numpy, build_backend
from pepsy.operators import ClusterLattice
from pepsy.optimizers import FermionicCoreSimulator, FermionicMpsSimulator


def add_mps_backend_options(parser):
    """Keep MPS placement independent of the overlap and fallback sectors."""
    parser.add_argument("--mps-backend", choices=("numpy", "torch-cpu", "torch-cuda"))
    parser.add_argument("--mps-dtype", choices=("complex64", "complex128"))


def mps_converter(backend, dtype):
    if backend is None and dtype is None:
        return None
    dtype = dtype or "complex128"
    if backend in (None, "numpy"):
        return backend_numpy(dtype=dtype)
    if backend not in ("torch-cpu", "torch-cuda"):
        raise ValueError("Choose numpy, torch-cpu or torch-cuda for --mps-backend.")
    import torch

    if backend == "torch-cuda" and not torch.cuda.is_available():
        raise ValueError("Torch CUDA requires a visible GPU.")
    return build_backend(backend.removeprefix("torch-"), dtype=getattr(torch, dtype), set_default=False)


@contextmanager
def measure(device):
    """Measure elapsed solver time and peak live CuPy pool bytes on the selected GPU."""
    stats = {"gpu_pool_bytes": None}
    if device == "cpu":
        start = perf_counter()
        yield stats
        stats["seconds"] = perf_counter() - start
        return

    import cupy as cp

    pool = cp.get_default_memory_pool()

    class Peak(cp.cuda.MemoryHook):
        def malloc_postprocess(self, **kwargs):
            stats["gpu_pool_bytes"] = max(stats["gpu_pool_bytes"], pool.used_bytes())

    with cp.cuda.Device() as gpu, Peak():
        stats["gpu_pool_bytes"] = pool.used_bytes()
        gpu.synchronize()
        start = perf_counter()
        yield stats
        gpu.synchronize()
        stats["seconds"] = perf_counter() - start


def square_regions(side, family):
    """Maximal Table I regions, restricted to the central square per Appendix B."""
    if side not in (4, 6) or family not in ("F0", "F1", "F2", "F3", "F4"):
        raise ValueError("Expected square4 or square6 and a family F0 through F4.")
    index = int(family[1])
    offset = (6 - side) // 2
    regions = set()

    def place(h, w, removed=()):
        for i, j in product(range(7 - h), range(7 - w)):
            region = frozenset(
                (x + i - offset, y + j - offset)
                for x, y in product(range(h), range(w))
                if (x, y) not in removed
                and offset <= x + i < 6 - offset
                and offset <= y + j < 6 - offset
            )
            regions.add(region)

    # All smaller rectangles lie inside one of these placements.
    for h, w in ((2, 6), (3, 5 if index == 4 else 4)):
        place(h, w)
        place(w, h)
    if index:
        corners = tuple(product((0, 3), repeat=2))
        for removed in combinations(corners, 5 - index):
            place(4, 4, removed)
    return sorted(tuple(sorted(r)) for r in regions if not any(r < s for s in regions))


def quench(
    case,
    core_size,
    max_sector_size=None,
    *,
    family=None,
    block_size=None,
    chi=None,
    symmetry=None,
    cutoff=None,
    device=None,
    dtype=None,
    storage=None,
    scale_block=None,
    repack=None,
    mps_backend=None,
    mps_dtype=None,
):
    """Return a digitized quench and the initial sublattice signs."""
    if block_size is None:
        if mps_backend is not None or mps_dtype is not None:
            raise ValueError("MPS backend options require --block-size.")
        if any(v is not None for v in (chi, symmetry, cutoff)):
            raise ValueError("--chi, --symmetry and --cutoff require --block-size.")
        options = dict(
            core_size=8 if core_size is None else core_size,
            max_sector_size=2**22 if max_sector_size is None else max_sector_size,
            device="cpu" if device is None else device,
            dtype="auto" if dtype is None else dtype,
            storage="native" if storage is None else storage,
            block_size=scale_block,
            repack="gate" if repack is None else repack,
        )
    else:
        if block_size <= 0 or chi is None:
            raise ValueError("Choose a positive --block-size and supply --chi.")
        sector_options = (core_size, family, max_sector_size, device, dtype, storage, scale_block, repack)
        if any(v is not None for v in sector_options):
            raise ValueError("Sector options cannot be combined with --block-size.")
        options = dict(
            chi=chi,
            symmetry="U1U1" if symmetry is None else symmetry,
            cutoff=0.0 if cutoff is None else cutoff,
            to_backend=mps_converter(mps_backend, mps_dtype),
        )
    if family is not None:
        if core_size is not None or case not in ("square4", "square6"):
            raise ValueError("A square family determines the core size and requires a square case.")
        regions = square_regions(4 if case == "square4" else 6, family)
        options.update(regions=regions, core_size=max(map(len, regions)))
    if case.startswith("chain"):
        length = 16 if case == "chain16" else 60
        initial = [(0, 1), (1, 0)] * (length // 2)
        if case == "chain60-hole":
            initial[29] = (0, 0)
        options.update(t=1, U=-2, formula="mirrored")
        signs = np.tile([-1, 1], length // 2)
    else:
        side = 4 if case == "square4" else 6
        graph = ClusterLattice.square(side, side)
        signs = np.array([(-1) ** (x + y) for x, y in graph.sites])
        initial = {p: (1, 0) if s == 1 else (0, 1) for p, s in zip(graph.sites, signs)}
        initial[(side // 2 - 1,) * 2] = (0, 0)
        # Vertical hopping alternates by column, giving pi flux per plaquette.
        bonds = [(-1) ** a[0] if a[0] == b[0] else 1 for a, b in graph.edges]
        options.update(lattice=graph, t=bonds, U=8, formula="square")
    if block_size is None:
        sim = FermionicCoreSimulator(initial, **options)
    else:
        sites = range(len(initial))
        blocks = tuple(sites[i : i + block_size] for i in range(0, len(sites), block_size))
        sim = FermionicMpsSimulator(initial, blocks=blocks, **options)
    return sim, signs


def readouts(sim, target_time=None):
    if sim.formula == "mirrored":
        yield from sim.run_trajectory(0.2, steps=30, read_steps=range(31)).values()
    else:
        # The square circuit changes its step size with the target time.
        times = np.linspace(0, 1.5, 16) if target_time is None else (target_time,)
        for time in times:
            yield sim.run(time / 3, steps=3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case",
        choices=("chain16", "chain60", "chain60-hole", "square4", "square6"),
        default="chain16",
    )
    cover = parser.add_mutually_exclusive_group()
    cover.add_argument("--core-size", type=int, help="Physical sites per region (default 8)")
    cover.add_argument("--family", choices=("F0", "F1", "F2", "F3", "F4"), help="Square cover")
    cover.add_argument("--block-size", type=int, help="Sites per disjoint MPS block")
    parser.add_argument("--chi", type=int, help="Target MPS bond dimension")
    add_mps_backend_options(parser)
    parser.add_argument(
        "--bath-sites", type=int, default=0, help="Mobile spin bath depth for chain cores"
    )
    parser.add_argument(
        "--density-width", type=int, help="Wider open-chain core for the one-body densities"
    )
    parser.add_argument(
        "--mps-until", type=int, help="Reach full MPS weight at this separation in --hybrid"
    )
    parser.add_argument(
        "--hybrid",
        type=int,
        nargs=2,
        metavar=("WIDTH", "MPS_FROM"),
        help="Combine overlapping chain intervals and MPS covariances from this separation",
    )
    parser.add_argument("--symmetry", choices=("U1U1", "U1", "Z2Z2", "Z2"), help="MPS symmetry")
    parser.add_argument("--cutoff", type=float, help="MPS relative discarded weight (default 0)")
    parser.add_argument("--device", help="Sector device, cpu (default), cuda or cuda:N")
    parser.add_argument("--dtype", choices=("complex64", "complex128"), help="Sector arithmetic")
    parser.add_argument("--storage", choices=("native", "scaled-fp16", "int12"))
    parser.add_argument("--repack", choices=("gate", "spin"))
    parser.add_argument("--scale-block", type=int, choices=(32, 256), help="Amplitudes per scale")
    parser.add_argument(
        "--project-covariance",
        action="store_true",
        help="Report constrained overlap moments and save both estimates in the NPZ",
    )
    parser.add_argument(
        "--preserve-doublons",
        action="store_true",
        help="Project the overlap covariance while fixing each on-site double occupancy",
    )
    parser.add_argument("--time", type=float, help="Single target Jt for a square circuit")
    parser.add_argument(
        "--max-sector-size", type=int, help="Complex amplitudes per ket (default 2**22)"
    )
    parser.add_argument("--output", type=Path, help="Optional NPZ archive of all mode moments")
    args = parser.parse_args()
    project = args.project_covariance or args.preserve_doublons
    if args.case.startswith("chain") and (args.family is not None or args.time is not None):
        parser.error("--family and --time require a square case")
    if args.time is not None and (args.time < 0 or not np.isfinite(args.time)):
        parser.error("--time must be finite and nonnegative")
    if args.hybrid and (args.block_size is None or not args.case.startswith("chain")):
        parser.error("--hybrid requires a chain and --block-size")
    if args.mps_until is not None and not args.hybrid:
        parser.error("--mps-until requires --hybrid")
    if args.density_width is not None and (
        not args.case.startswith("chain") or (args.block_size is not None and not args.hybrid)
    ):
        parser.error("--density-width requires a chain core or hybrid")
    if args.bath_sites < 0 or (
        args.bath_sites
        and (not args.case.startswith("chain") or (args.block_size is not None and not args.hybrid))
    ):
        parser.error("--bath-sites requires a nonnegative depth and a chain core or hybrid")
    if args.block_size is not None and project and not args.hybrid:
        parser.error("Covariance projection requires overlapping sectors")
    sector = dict(
        max_sector_size=args.max_sector_size,
        device=args.device,
        dtype=args.dtype,
        storage=args.storage,
        repack=args.repack,
        scale_block=args.scale_block,
    )
    try:
        if args.hybrid:
            width, distance = args.hybrid
            overlap, _ = quench(args.case, width, **sector)
            sector = {}
        sim, signs = quench(
            args.case,
            args.core_size,
            family=args.family,
            block_size=args.block_size,
            chi=args.chi,
            symmetry=args.symmetry,
            cutoff=args.cutoff,
            mps_backend=args.mps_backend,
            mps_dtype=args.mps_dtype,
            **sector,
        )
        if args.hybrid:
            rows, report = sim.run_hybrid(
                0.2,
                steps=30,
                read_steps=range(31),
                overlap=overlap,
                mps_from=distance,
                mps_until=args.mps_until,
                bath_sites=args.bath_sites,
                density_width=args.density_width,
            )
            results = list(rows.values())
        else:
            if args.bath_sites or args.density_width is not None:
                opts = dict(steps=30, read_steps=range(31), density_width=args.density_width)
                if args.bath_sites:
                    rows = sim.run_spin_bath(0.2, bath_sites=args.bath_sites, **opts)
                else:
                    rows = sim.run_trajectory(0.2, **opts)
                raw = list(rows.values())
            else:
                raw = list(readouts(sim, args.time))
            results = (
                [r.project_covariance(preserve_doublons=args.preserve_doublons) for r in raw]
                if project
                else raw
            )
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    writer = csv.writer(sys.stdout)
    writer.writerow(
        [
            "time",
            "staggered_spin",
            "double_occupancy",
            "spin_second_moment",
            "n_up",
            "n_down",
            "min_pair_probability",
            "min_covariance_eigenvalue",
        ]
    )
    for row in results:
        checks = row.diagnostics()
        writer.writerow(
            [
                row.info["time"],
                np.mean(signs * row.spin_density),
                row.double_occupancy.mean(),
                signs @ row.spin_correlations @ signs / len(signs) ** 2,
                *checks["particle_numbers"],
                checks["min_pair_probability"],
                checks["min_covariance_eigenvalue"],
            ]
        )
    if args.output:
        if args.block_size is None:
            metadata = dict(
                core_size=sim.core_size,
                family=args.family or "",
                estimator=results[0].info["estimator"],
                statevector_bytes=results[0].info["statevector_bytes"],
            )
            if project:
                metadata.update(
                    preserve_doublons=args.preserve_doublons,
                    raw_joint_occupations=[r.joint_occupations for r in raw],
                    raw_occupations=[r.occupations for r in raw],
                    correction_frobenius=[
                        r.info["projection"]["correction_frobenius"] for r in results
                    ],
                )
        else:
            metadata = dict(
                block_size=args.block_size,
                chi=sim.chi,
                cutoff=sim.cutoff,
                symmetry=sim.fermion.symmetry,
                charge=[r.info["charge"] for r in results],
                norm_squared=[r.info["norm_squared"] for r in results],
                bond_sizes=[r.info["bond_sizes"] for r in results],
                peak_step_bond=[r.info["peak_step_bond"] for r in results],
                compression_survival=[
                    np.nan
                    if r.info["compression_survival"] is None
                    else r.info["compression_survival"]
                    for r in results
                ],
            )
        if args.hybrid:
            metadata.update(
                estimator="hybrid",
                core_size=width,
                mps_from=distance,
                preserve_doublons=True,
                statevector_bytes=report["overlap"][0].info["statevector_bytes"],
                correction_frobenius=[
                    r.info["projection"]["correction_frobenius"] for r in results
                ],
                **{f"overlap_{k}": v for k, v in overlap.backend_info().items()},
            )
            for source in ("overlap", "mps"):
                series = list(report[source].values())
                metadata[f"{source}_occupations"] = [r.occupations for r in series]
                metadata[f"{source}_joint_occupations"] = [r.joint_occupations for r in series]
        if args.bath_sites:
            metadata["bath_sites"] = args.bath_sites
        if args.density_width is not None:
            metadata["density_width"] = args.density_width
            metadata["density_max_change"] = [r.info["density_max_change"] for r in results]
        if args.mps_until is not None:
            metadata["mps_until"] = args.mps_until
        np.savez_compressed(
            args.output,
            case=args.case,
            **sim.backend_info(),
            **metadata,
            sites=sim.lattice.sites,
            time=[row.info["time"] for row in results],
            occupations=[row.occupations for row in results],
            joint_occupations=[row.joint_occupations for row in results],
        )


if __name__ == "__main__":
    main()
