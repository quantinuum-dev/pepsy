"""Compare a live Hubbard environment, its finite-sector control and block placement."""

import argparse
import csv
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from examples.ccs_hubbard import measure
from examples.ccs_hubbard_convergence import _reference
from examples.ccs_hubbard_table import references
from pepsy.optimizers import FermionicCoreResult, FermionicCoreSimulator, FermionicMpsSimulator


def _blocks(sizes):
    offsets = np.cumsum([0, *sizes])
    return tuple(tuple(range(a, b)) for a, b in zip(offsets, offsets[1:]))


def _score(rows, target, separation, core=None):
    spin, pairs, peak, covariance = [], [], [], []
    product, connected, crossing = [], [], []
    if core is not None:
        inside = np.isin(np.arange(len(next(iter(rows.values())).sites)), tuple(core))
        cross = np.triu(np.logical_xor.outer(inside, inside))
    for step, row in rows.items():
        other = target[step]
        diff = row.compare(other)
        pairs.append(diff["pair_rmse"])
        peak.append(diff["max_error"])
        far = np.triu_indices(len(row.sites), k=separation)
        spin.append((row.spin_correlations - other.spin_correlations)[far])
        delta = row.connected_spin_correlations - other.connected_spin_correlations
        connected.append(delta[far])
        if core is not None:
            crossing.append(delta[cross])
        product.append(
            np.outer(row.spin_density, row.spin_density)[far]
            - np.outer(other.spin_density, other.spin_density)[far]
        )
        i, j = np.triu_indices(len(row.occupations), k=1)
        covariance.append((row.covariance - other.covariance)[i, j])

    def rms(values):
        return float(np.sqrt(np.mean(np.square(values))))

    scores = dict(
        peak=max(peak),
        final=peak[-1],
        pair_rmse=rms(pairs),
        covariance_rmse=rms(covariance),
        far_spin_rmse=rms(spin),
        far_product_rmse=rms(product),
        far_connected_rmse=rms(connected),
        far_spin_max=float(np.max(np.abs(spin))),
    )
    if core is not None:
        scores["crossing_rmse"] = rms(crossing)
    return scores


def study(
    method,
    length,
    width,
    chi,
    core_chi,
    steps,
    interaction,
    hole,
    sizes,
    pilot_chi,
    device,
    max_sector_size,
    reference,
    tdvp,
    read_steps,
    separation,
    match_cost=True,
    interface_chi=None,
    work_factor=2,
    max_sweeps=16,
    rtol=1e-6,
):
    if length < 4 or length % 2 or not 1 <= width < length or steps < 1:
        raise ValueError("Use positive steps, even length >= 4 and a proper core.")
    if not 1 <= separation < length:
        raise ValueError("Invalid minimum separation.")
    if interface_chi is not None and method not in ("embedded", "coupled", "hybrid"):
        raise ValueError("Interface ranks apply to embedded, coupled and hybrid runs.")
    initial = [(0, 1), (1, 0)] * (length // 2)
    if hole is not None:
        if not 0 <= hole < length:
            raise ValueError("Vacancy outside chain.")
        initial[hole] = (0, 0)
    model = dict(initial_state=initial, t=1, U=interaction, formula="mirrored")
    selected = sorted(set(read_steps)) if read_steps else list(range(1, steps + 1))
    if selected[0] < 1 or selected[-1] > steps:
        raise ValueError("Read steps must be between one and steps.")
    reads = dict(steps=steps, read_steps=selected)

    def sector(w):
        return FermionicCoreSimulator(
            **model, core_size=w, device=device, max_sector_size=max_sector_size
        )

    if tdvp:
        if length != 60 or interaction != -2 or hole is not None or selected[-1] > 26:
            raise ValueError("TDVP requires the 60-site U=-2 chain through step 26.")
        matrix = references(tdvp)[0]
        target = {
            k: FermionicCoreResult(tuple(range(length)), np.diag(matrix[k - 1]), matrix[k - 1], {})
            for k in selected
        }
    elif reference:
        target = _reference(reference, model, reads)
    else:
        target = sector(length).run_trajectory(0.2, **reads)

    start = (length - width) // 2
    core = range(start, start + width)
    if sizes is None:
        sizes = [1] * length
    if sum(sizes) != length or min(sizes) < 1:
        raise ValueError("Positive block widths must sum to length.")

    def mps():
        return FermionicMpsSimulator(**model, blocks=_blocks(sizes), chi=chi, cutoff=1e-14)

    def record(label, rows, timer, blocks=None, cost=None, pilot=None):
        info = rows[selected[-1]].info
        history = info.get("fit_history")
        return dict(
            method=label,
            length=length,
            U=interaction,
            hole=hole,
            width=width if method != "placement" else None,
            chi=chi,
            core_chi=info.get("core_chi"),
            interface_chi=" ".join(map(str, info.get("interface_chi", ()))),
            work_factor=info.get("work_factor"),
            max_sweeps=info.get("max_sweeps"),
            rtol=info.get("rtol"),
            sweeps=sum(s["sweeps"] for s in history) if history else None,
            unconverged=sum(not s["converged"] for s in history) if history else None,
            steps=selected[-1],
            reads=len(rows),
            separation=separation,
            reference="tdvp" if tdvp else "full-circuit",
            blocks=" ".join(str(len(b)) for b in blocks) if blocks else None,
            compression_survival=info.get("compression_survival"),
            pilot_seconds=pilot,
            cut_cost=cost,
            seconds=timer["seconds"],
            gpu_pool_bytes=timer["gpu_pool_bytes"],
            **_score(rows, target, separation, None if method == "placement" else core),
        )

    if method == "placement":
        original = mps()
        start_time = perf_counter()
        chosen, info = original.optimize_blocks(
            0.2, steps=selected[-1], pilot_chi=pilot_chi, match_cost=match_cost
        )
        pilot = perf_counter() - start_time
        for label, solver, cost in (
            ("input", original, info["input_cost"]),
            ("placed", chosen, info["cost"]),
        ):
            with measure("cpu") as timer:
                rows = solver.run_trajectory(0.2, **reads)
            row = record(label, rows, timer, solver.blocks, cost, pilot if label == "placed" else 0)
            row["split_work"] = info["split_work" if label == "placed" else "input_split_work"]
            yield row
    elif method == "coupled":
        with measure("cpu") as timer:
            rows = mps().run_self_consistent(
                0.2,
                core=core,
                core_chi=core_chi,
                interface_chi=interface_chi,
                work_factor=work_factor,
                max_sweeps=max_sweeps,
                rtol=rtol,
                **reads,
            )
        yield record(method, rows, timer, _blocks(sizes))
    elif method == "embedded":
        for cap in dict.fromkeys((chi, core_chi)):
            with measure("cpu") as timer:
                rows = mps().run_embedded(
                    0.2, core=core, core_chi=cap, interface_chi=interface_chi, **reads
                )
            yield record(method, rows, timer, _blocks(sizes))
    elif method == "hybrid":
        if length < 16:
            raise ValueError("The width-14 hybrid benchmark requires at least 16 sites.")
        with measure(device) as timer:
            rows, _ = mps().run_hybrid(
                0.2,
                core=core,
                core_chi=core_chi,
                interface_chi=interface_chi,
                overlap=sector(14),
                bath_sites=2,
                mps_from=8,
                mps_until=14,
                density_width=15 if length == 16 else None,
                **reads,
            )
        yield record(method, rows, timer, _blocks(sizes))
    elif method == "schmidt":
        with measure(device) as timer:
            rows = sector(width).run_mps_bath(0.2, chi=chi, **reads)
        yield record(method, rows, timer)
    else:
        raise ValueError("Unknown benchmark.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("schmidt", "embedded", "placement", "hybrid", "coupled"))
    parser.add_argument("--length", type=int, default=10)
    parser.add_argument("--width", type=int, default=6)
    parser.add_argument("--chi", type=int, default=16)
    parser.add_argument("--core-chi", type=int, default=256)
    parser.add_argument("--interface-chi", type=int, nargs="+", help="One cap or left right")
    parser.add_argument("--work-factor", type=int, default=2)
    parser.add_argument("--max-sweeps", type=int, default=16)
    parser.add_argument("--rtol", type=float, default=1e-6)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--read-steps", type=int, nargs="+")
    parser.add_argument("--interaction", type=float, default=-2)
    parser.add_argument("--hole", type=int)
    parser.add_argument("--sizes", type=int, nargs="+")
    parser.add_argument("--pilot-chi", type=int, default=16)
    parser.add_argument("--no-cost-limit", dest="match_cost", action="store_false")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--max-sector-size", type=int, default=2**22)
    parser.add_argument("--separation", type=int, default=5)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--reference", type=Path, help="Exact chain NPZ from ccs_hubbard")
    source.add_argument("--tdvp", type=Path, help="Verified public 60-site Archive.zip")
    writer = None
    for row in study(**vars(parser.parse_args())):
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=row)
            writer.writeheader()
        writer.writerow(row)
        sys.stdout.flush()
