"""Reproduce the 4x4 bath study in Figures 2(c,d), 13 and Appendix C.

Run python -m examples.ccs_hubbard_bath OUTPUT --device cuda.
Save local observables as well as the four errors against the full circuit.
"""

import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np

from examples.ccs_hubbard import measure, quench

COMMON = (30, 60, 90, 120)


def tile_parents(width):
    """Appendix B.4 uses distance to the tile, then total distance and site index."""
    if not 4 <= width <= 16:
        raise ValueError("Each parent must contain between 4 and 16 sites.")
    for x, y in product((0, 2), repeat=2):
        tile = tuple(product(range(x, x + 2), range(y, y + 2)))

        def key(site):
            i, j = site
            distances = [abs(i - a) + abs(j - b) for a, b in tile]
            return min(distances), sum(distances), j * 4 + i

        yield tile, tuple(sorted(product(range(4), repeat=2), key=key)[:width])


def tile_readout(sim, time, order):
    """Take each site's two local moments only from the parent of its own tile."""
    index = {site: k for k, site in enumerate(sim.lattice.sites)}
    moments = np.empty((2, 16))
    largest = count = 0
    for tile, parent in tile_parents(sim.core_size):
        row = sim.run_parent(time / 3, parent, steps=3, bath_order=order)
        source = [row.sites.index(p) for p in tile]
        dest = [index[p] for p in tile]
        moments[0, dest] = row.spin_density[source]
        moments[1, dest] = row.double_occupancy[source]
        largest = max(largest, row.info["statevector_bytes"])
        count += row.info["regions"]
    return moments, largest, count


def errors(values, reference, signs):
    """Pool local squared errors over time and sites, spatial averages over time."""
    spin, doublon = np.moveaxis(np.asarray(values) - reference, -2, 0)

    def rms(x):
        return float(np.sqrt(np.mean(x**2)))

    return {
        "staggered_spin": rms((spin * signs).mean(axis=-1)),
        "mean_doublon": rms(doublon.mean(axis=-1)),
        "local_spin": rms(spin),
        "local_doublon": rms(doublon),
    }


def studies():
    """Use integer hundredths to identify common times without interpolation."""
    dense = tuple(range(6, 121, 6))
    double = (40, 80, 100, 120)
    yield "full32", 16, None, dense, "full32", None
    for order in range(4):
        yield f"11-h{order}", 11, order, dense, "full32", None
    for width in (10, 12):
        yield f"{width}-h0", width, 0, COMMON, "full32", None
    for scale in (None, 32, 256):
        suffix = "" if scale is None else f"-int12-{scale}"
        yield "12-h2" + suffix, 12, 2, COMMON, "full32", scale
    yield "full64", 16, None, double, "full64", None
    yield "F2", None, None, double, "full64", None


def run_study(device, output, repack="gate"):
    """Save all predictions and report each matched reference on its own time grid."""
    output.mkdir(parents=True, exist_ok=True)
    predictions = {}
    rows = []
    summaries = []
    for name, width, order, times, ref, scale in studies():
        sim, signs = quench(
            "square4",
            width,
            2**28,
            device=device,
            family="F2" if width is None else None,
            dtype="complex128" if ref == "full64" else "complex64",
            storage="native" if scale is None else "int12",
            scale_block=scale,
            repack=repack if scale else None,
        )
        predictions[name] = {}
        for tick in times:
            time = tick / 100
            with measure(device) as stats:
                if order is None:
                    result = sim.run(time / 3, steps=3)
                    local = np.stack((result.spin_density, result.double_occupancy))
                    size, regions = sim.statevector_bytes, result.info["distinct_circuits"]
                else:
                    local, size, regions = tile_readout(sim, time, order)
            predictions[name][tick] = local
            delta = errors(local, predictions[ref][tick], signs)
            rows.append(
                dict(
                    method=name, reference=ref, time=time, **delta,
                    ket_bytes=size, evolutions=regions, **stats,
                )
            )
        grids = [(name, times)]
        if name in ("11-h0", "11-h3"):
            grids.append((name + "-common", COMMON))
        for label, ticks in grids:
            values = np.stack([predictions[name][t] for t in ticks])
            reference = np.stack([predictions[ref][t] for t in ticks])
            summary = dict(
                method=label, reference=ref, points=len(ticks), **errors(values, reference, signs)
            )
            print(summary, flush=True)
            summaries.append(summary)
        spin, doublon = np.stack(list(predictions[name].values()), axis=1)
        np.savez(
            output / f"{name}.npz",
            times=np.array(times) / 100,
            sites=sim.lattice.sites,
            spin=spin,
            doublon=doublon,
            device=device,
            repack=repack if scale else "native",
            reference=ref,
        )
        for filename, records in (("times.csv", rows), ("summary.csv", summaries)):
            with (output / filename).open("w", newline="") as handle:
                writer = csv.DictWriter(handle, records[0])
                writer.writeheader()
                writer.writerows(records)


def compare(output, paper):
    """Match the saved errors with the log-scale markers in Figures 2 and 13."""
    from examples.ccs_hubbard_dynamics import _markers, paper_figures

    figure = paper_figures(paper)

    def markers(form, depth):
        for _ in range(depth):
            for key in ("/fzFrm0", "/fullpage"):
                form = form["/Resources"]["/XObject"][key]
        return _markers(form)

    fig2 = markers(figure(6, 2), 2)
    fig13 = markers(figure(20, 13), 1)
    with (output / "summary.csv").open() as handle:
        summaries = {r["method"]: r for r in csv.DictReader(handle)}
    with (output / "times.csv").open() as handle:
        series = {(r["method"], float(r["time"])): r for r in csv.DictReader(handle)}

    columns = ("staggered_spin", "mean_doublon", "local_spin", "local_doublon")
    with (output / "markers.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("panel", "method", "time", "observable", "pepsy", "paper", "difference"))

        def record(panel, names, times, col, target):
            for name, t, expected in zip(names, times, target, strict=True):
                row = summaries[name] if t is None else series[name, t / 100]
                value = float(row[col])
                writer.writerow(
                    (panel, name, row.get("time"), col, value, expected, value - expected)
                )

        # Panel 2c has just one labeled decade, so calibrate with the
        # adjacent 0.02 minor tick. The other panels have labeled decades.
        for i, col in enumerate(columns):
            c = 0.01 * 2 ** ((fig2[f"/M{8+i}"] - 102.534744) / (120.902272 - 102.534744))
            d = 0.01 * 10 ** ((fig2[f"/M{12+i}"] - 137.092731) / (137.092731 - 114.409497))
            record("2c", ("10-h0", "11-h0-common", "12-h0"), [None] * 3, col, c)
            record("2d", [f"11-h{h}" for h in range(4)], [None] * 4, col, d)
        curves = ("12-h2-int12-256", "12-h2-int12-32", "12-h2", "11-h3")
        for i in range(7):
            y = fig13[f"/M{i}"]
            target = 1e-8 * 10 ** ((y - 68.054566) / (89.326819 - 68.054566))
            if i < 3:
                col = ("staggered_spin", "local_spin", "local_doublon")[i]
                record("13a", ["11-h3"] * 20, range(6, 121, 6), col, target)
            else:
                record("13b", [curves[i - 3]] * 4, COMMON, "staggered_spin", target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--repack", choices=("gate", "spin"), default="gate")
    parser.add_argument("--compare-only", type=Path, metavar="PAPER", help="Score saved results")
    args = parser.parse_args()
    if args.compare_only:
        compare(args.output, args.compare_only)
    else:
        run_study(args.device, args.output, args.repack)
