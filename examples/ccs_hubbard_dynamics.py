"""Reproduce the vacancy and square trajectories in arXiv:2612.29058.

python -m examples.ccs_hubbard_dynamics square6-F3 --device cuda --paper paper.pdf
"""

import argparse
from collections import defaultdict
from copy import copy
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
import sys

import numpy as np

from examples.ccs_hubbard import measure, quench
from pepsy.optimizers import FermionicCoreResult


CASES = (
    "chain60",
    "chain60-hole",
    "square4-full",
    "square4-F2",
    *(f"square6-F{i}" for i in range(5)),
)
PAPER_SHA256 = "959141f708735d7f8c92e01f0e88c67b73d4c8d471edaa64e71865cdef6e6241"
SQUARE_TIMES = np.array([0, 0.2, 0.3, 0.4, 0.6, 0.8, 0.9, 1.0, 1.2])
SPIN_COLORS = ("#147692", "#fefefe", "#cc661f")
DOUBLON_COLORS = ("#815096", "#fefefe", "#388463")


def times(case):
    """The Figure 6 inset adds F4 at the last time only."""
    if case in ("chain60", "chain60-hole"):
        return np.arange(31) / 5
    if case == "square6-F4":
        return np.array([1.2])
    if case in ("square4-full", "square4-F2", "square6-F3"):
        return SQUARE_TIMES
    if case in CASES:
        return np.arange(7) / 5
    raise ValueError("Unknown Hubbard benchmark.")


def _product(sites, signs):
    """The square at zero time requires no coherent subsystem evolutions."""
    n = np.column_stack((signs > 0, signs < 0)).astype(float)
    vacancy = (max(sites)[0] // 2,) * 2
    n[sites.index(vacancy)] = 0
    return FermionicCoreResult(sites, n.ravel(), np.outer(n, n), {"time": 0.0})


def simulate(case, device, output=None):
    """Evolve raw FP64 moments. Time construction, evolution and any requested write."""
    grid = times(case)
    chain = case.startswith("chain")
    with measure(device) as stats:
        if chain:
            sim, _ = quench(case, 14, 2**26, family=None, device=device)
            rows = list(sim.run_trajectory(0.2, steps=30, read_steps=range(31)).values())
        else:
            lattice, family = case.split("-")
            if family == "full":
                sim, signs = quench(lattice, 16, 2**28, device=device)
            else:
                sim, signs = quench(lattice, None, 2**26, family=family, device=device)
            # Each square point starts again from the vacancy product.
            rows = [
                sim.run(t / 3, steps=3) if t else _product(sim.lattice.sites, signs) for t in grid
            ]
        if output:
            np.savez_compressed(
                output,
                case=case,
                time=grid,
                sites=rows[0].sites,
                occupations=[r.occupations for r in rows],
                joint_occupations=[r.joint_occupations for r in rows],
            )
    info = rows[-1].info
    cost = {key: info[key] for key in ("regions", "distinct_circuits", "statevector_bytes")}
    cost.update(**stats, **sim.backend_info())
    cost["evolutions"] = info["distinct_circuits"] * (1 if chain else int(np.count_nonzero(grid)))
    if device == "cuda":
        import cupy as cp

        cost["cupy_reserved_bytes"] = cp.get_default_memory_pool().total_bytes()
    if sys.platform == "linux":
        import resource

        cost["process_peak_rss_bytes"] = 1024 * resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rows, cost


def load_rows(case, path):
    """Check the observation grid and mode order before comparing a saved run."""
    with np.load(path, allow_pickle=False) as run:
        grid = times(case)
        side = 4 if case.startswith("square4") else 6
        sites = tuple(range(60)) if case.startswith("chain") else tuple(np.ndindex(side, side))
        n, pairs, ts = run["occupations"], run["joint_occupations"], run["time"]
        shape = (len(grid), 2 * len(sites))
        if (
            str(run["case"]) != case
            or not np.array_equal(run["sites"], sites)
            or ts.dtype.kind not in "iuf"
            or ts.shape != grid.shape
            or not np.allclose(ts, grid, atol=1e-12, rtol=0)
            or n.shape != shape
            or pairs.shape != (*shape, shape[1])
            or any(a.dtype.kind != "f" or not np.isfinite(a).all() for a in (n, pairs))
            or not np.allclose(pairs, pairs.transpose(0, 2, 1), atol=1e-12, rtol=0)
            or not np.allclose(n, pairs.diagonal(axis1=1, axis2=2), atol=1e-12, rtol=0)
        ):
            raise ValueError(f"Invalid {case} trajectory.")
    if case.startswith("chain"):
        initial = np.tile([0, 1, 1, 0], 30)
        if case.endswith("-hole"):
            initial[2 * 29] = 0
    else:
        initial = _product(sites, (-1) ** np.sum(sites, axis=1)).occupations
    totals = n.reshape(len(grid), -1, 2).sum(axis=1)
    if not np.allclose(totals, initial.reshape(-1, 2).sum(axis=0), rtol=0, atol=1e-9):
        raise ValueError(f"Invalid {case} spin populations.")
    if grid[0] == 0 and not np.allclose(pairs[0], np.outer(initial, initial), rtol=0, atol=1e-12):
        raise ValueError(f"Invalid {case} initial state.")
    return [FermionicCoreResult(sites, a, b, {}) for a, b in zip(n, pairs)]


def square_observables(rows):
    """Equations 3–5 in Figure 7 column order, including the spin diagonal."""
    positions = np.asarray(rows[0].sites)
    signs = (-1.0) ** positions.sum(axis=1)
    vacancy = positions.max() // 2
    r2 = ((positions - vacancy) ** 2).sum(axis=1)
    return np.array(
        [
            (
                r.double_occupancy.mean(),
                np.sqrt(r2 @ r.holon_density),
                signs @ r.spin_density / len(signs),
                signs @ r.spin_correlations @ signs / len(signs) ** 2,
            )
            for r in rows
        ]
    ).T


def _markers(form):
    """Accumulate the successive marker translations within each plotted series."""
    from pypdf.generic import ContentStream

    offsets = defaultdict(list)
    for args, op in ContentStream(form, None).operations:
        if op == b"cm":
            shift = args[4:]
        if op == b"Do" and args[0].startswith(("/M", "/P")):
            offsets[args[0]].append(shift)
    return {key: np.cumsum(np.array(value, float), axis=0)[:, 1] for key, value in offsets.items()}


def _cells(form, index, rows, cols):
    """Read the central RGB sample in each cell of an indexed heat map."""
    from pypdf.generic import NameObject, NumberObject

    obj = copy(form["/Resources"]["/XObject"][f"/I{index}"])
    palette = np.frombuffer(obj["/ColorSpace"][3].original_bytes, np.uint8).reshape(-1, 3)
    bits = obj["/BitsPerComponent"]
    width, height = obj["/Width"], obj["/Height"]
    if bits < 8:
        # PNG prediction acts on bytes. Describe packed rows in bytes so that
        # pypdf can decode a horizontal predictor even for sub-byte pixels.
        params = copy(obj["/DecodeParms"])
        params[NameObject("/Columns")] = NumberObject((width * bits + 7) // 8)
        params[NameObject("/BitsPerComponent")] = NumberObject(8)
        obj[NameObject("/DecodeParms")] = params
    raw = np.frombuffer(obj.get_data(), np.uint8).reshape(height, -1)
    y = ((np.arange(rows) + 0.5) * height / rows).astype(int)
    x = ((np.arange(cols) + 0.5) * width / cols).astype(int) * bits
    samples = raw[y[:, None], x // 8] >> (8 - bits - x % 8)
    return palette[samples & ((1 << bits) - 1)]


def _rgb(values, limit, colors=None):
    from matplotlib import colormaps
    from matplotlib.colors import LinearSegmentedColormap

    if colors is None:
        return colormaps["viridis"](values / limit, bytes=True)[..., :3]
    palette = LinearSegmentedColormap.from_list("signed", colors)
    return palette((values + limit) / (2 * limit), bytes=True)[..., :3]


def _mismatches(a, b):
    if a.shape != b.shape:
        raise ValueError("Unexpected paper grid.")
    return int(np.count_nonzero(np.any(a != b, axis=-1)))


def _chain(rows, fig5, fig16):
    y = _markers(fig5)
    # Each panel draws both CCS spins followed by both IBM spins.
    plotted = (np.stack([y[f"/M{i}"] for i in range(12)]) - 49.7088) / 73.44
    ix = np.array([0, 1, 4, 5, 8, 9])
    n = np.array([r.occupations[[40, 41, 58, 59, 80, 81]] for r in rows]).T
    densities = [
        _rgb(np.array([r.spin_density for r in rows]), 1, SPIN_COLORS),
        _rgb(np.array([r.holon_density for r in rows]), 1),
        _rgb(np.array([r.double_occupancy for r in rows]), 0.35),
    ]
    return {
        "fig5_ccs_max_abs": float(np.max(abs(n - plotted[ix]))),
        "fig5_ibm_rmse": float(np.sqrt(np.mean((n[:, 1:] - plotted[ix + 2, 1:]) ** 2))),
        "fig16_rgb_mismatches": [
            _mismatches(rgb, _cells(fig16, i, 31, 60)[::-1]) for i, rgb in enumerate(densities, 1)
        ],
    }


def _bounds(rgb, colors, limit, *, vector=False):
    """Invert a color to an interval, respecting saturation and duplicate RGB bins."""
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("signed", colors)
    palette = cmap(np.arange(cmap.N), bytes=not vector)[:, :3].astype(float)
    match = (abs(rgb[..., None, :] - palette) < 1e-9).all(axis=-1)
    if not match.any(axis=-1).all():
        raise ValueError("Unrecognized color in the published grid.")
    lo = match.argmax(axis=-1)
    hi = cmap.N - match[..., ::-1].argmax(axis=-1)
    return np.stack(
        (
            np.where(lo == 0, -np.inf, limit * (2 * lo / cmap.N - 1)),
            np.where(hi == cmap.N, np.inf, limit * (2 * hi / cmap.N - 1)),
        )
    )


def _spatial(rows, figure):
    from matplotlib.colors import LinearSegmentedColormap
    from pypdf.generic import ContentStream

    fig15 = figure(23, 15)
    # The PDF draws a right bond then a down bond at each site, omitting edges
    # outside the grid. Sites and bonds both use reflection-averaged moments.
    sites, bonds = [], []
    for args, op in ContentStream(fig15, None).operations:
        if op == b"RG":
            stroke = args
        elif op == b"rg":
            fill = args
        elif op == b"S":
            bonds.append(stroke)
        elif op == b"Do" and args[0].startswith("/P"):
            sites.append(fill)
            if len(sites) == 10 * 36:
                break
    order = np.arange(36).reshape(6, 6).T.ravel()
    edges = [(i, i + d) for i in range(36) for d in (1, 6) if i + d < 36 and (d == 6 or i % 6 < 5)]
    a, b = np.array(edges).T
    subset = [rows[i] for i in (0, 2, 4, 6, 8)]
    spin = np.stack([r.spin_density for r in subset])
    product = np.stack([r.spin_correlations for r in subset])
    d = np.stack([r.double_occupancy for r in subset])
    d -= d.mean(axis=1, keepdims=True)
    spin = (spin + spin[:, order]) / 2
    product = (product[:, a, b] + product[:, order[a], order[b]]) / 2
    d = (d + d[:, order]) / 2
    observed = np.stack([_cells(fig15, i, 6, 6) for i in range(1, 6)])
    # Markers and lines encode floating-point RGB values, unlike the raster cells.
    cmap = LinearSegmentedColormap.from_list("signed", SPIN_COLORS)
    site_colors = np.array(sites).reshape(10, 36, 3)
    bond_colors = np.array(bonds).reshape(10, 60, 3)

    def count(values, colors):
        delta = cmap((values + 1) / 2)[..., :3] - colors[:5]
        return int(np.count_nonzero(np.any(abs(delta) > 1e-9, axis=-1)))

    # Figure 12 plots signed differences. The Willow doublon map in Figure 15
    # subtracts its spatial mean, available from the Figure 7(e) markers.
    panel = figure(15, 12)["/Resources"]["/XObject"]["/fzFrm0"]
    fig12 = panel["/Resources"]["/XObject"]["/fullpage"]

    def maps(form, first, colors, limit):
        rgb = np.stack([_cells(form, i, 6, 6) for i in range(first, first + 4)])
        return _bounds(rgb.reshape(4, 36, 3), colors, limit)

    def disjoint(predicted, published):
        lo, hi = np.sort(predicted, axis=0)
        return int(np.count_nonzero((lo > published[1]) | (hi < published[0])))

    willow_spin = _bounds(site_colors[6:], SPIN_COLORS, 1, vector=True)
    willow_d = maps(fig15, 7, DOUBLON_COLORS, 0.1)
    y = _markers(figure(11, 7))["/M9"][[6, 12, 18, 24]]
    willow_d += ((y - 57.920297) * 0.12 / (127.990607 - 57.920297))[:, None]
    signs = (-1) ** np.sum(rows[0].sites, axis=1)
    local_d = d[1:] + np.array([r.double_occupancy.mean() for r in subset[1:]])[:, None]
    edges = _bounds(bond_colors[-1], SPIN_COLORS, 1, vector=True)
    return {
        "fig12_disjoint_bins": [
            disjoint(signs * (spin[1:] - willow_spin), maps(fig12, 1, SPIN_COLORS, 1)),
            disjoint(local_d - willow_d, maps(fig12, 5, DOUBLON_COLORS, 0.17)),
        ],
        "fig15_rgb_mismatches": [
            count(spin, site_colors),
            count(product, bond_colors),
            _mismatches(_rgb(d.reshape(5, 6, 6), 0.1, DOUBLON_COLORS), observed),
        ],
        "fig15_bonds_below_willow_bounds": [
            int(np.count_nonzero(product[-1] < edge)) for edge in edges
        ],
    }


def _square(case, values, fig7):
    # Calibrate from the first and last labelled y ticks, independently per panel.
    top = case == "square4-F2"
    if top:
        ticks = [
            (170.047378, 243.82384, 0, 0.09),
            (170.047373, 223.489784, 0, 1.6),
            (177.693639, 227.456304, 0.25, 0.75),
            (183.368971, 233.255843, 0.25, 0.75),
        ]
    else:
        ticks = [
            (57.920297, 127.990607, 0, 0.12),
            (57.920297, 113.160038, 0, 4),
            (59.013898, 128.420556, 0, 0.9),
            (73.036753, 116.874545, 0.25, 0.75),
        ]
    low, high, start, end = np.array(ticks).T[:, :, None]

    def scale(y):
        return start + (np.array(y) - low) * (end - start) / (high - low)

    def rmse(y):
        return np.sqrt(np.mean((values[:, 1:] - scale(y)) ** 2, axis=1)).tolist()

    markers = _markers(fig7)
    panels = range(0, 8, 2) if top else range(8, 16, 2)
    plotted = scale([markers[f"/M{i}"] for i in panels])
    # Experimental and continuous-time TDVP curves use a denser 0.05 grid.
    # The first Willow holon point is absent on 4x4, so index from the end.
    ix = np.rint(SQUARE_TIMES[1:] * 20).astype(int) - 25
    data = fig7.get_data().decode("latin1")
    # The last shape of each type belongs to the legend. Convert triangle
    # tips and square lower edges to centers in PDF points.
    triangles = re.findall(r"([\d.]+) m [\d.]+ [\d.]+ l [\d.]+ [\d.]+ l h B", data)
    tdvp = np.array(triangles[:-1], float).reshape(2, 4, 25)[int(not top)] - 1.55
    squares = re.findall(r"([\d.]+) 3.300000 3.300000 re S", data)
    pwp = np.array(squares[:-1], float).reshape(2, 13)[int(not top)] + 1.65
    pwp_ms = scale(pwp)[2, np.rint(SQUARE_TIMES[1:] * 10).astype(int)]
    result = {
        "fig7_ccs_max_abs": np.max(abs(values - plotted), axis=1).tolist(),
        "fig7_willow_rmse": rmse([markers[f"/M{i + 1}"][ix] for i in panels]),
        "fig7_tdvp_rmse": rmse(tdvp[:, ix]),
        "fig7_pwp_ms_rmse": float(np.sqrt(np.mean((values[2, 1:] - pwp_ms) ** 2))),
    }
    if top:
        paths = re.findall(r"0.1607843137 RG\s+/DeviceRGB cs\s+([\s\d.ml]+)\sS", data)
        result["fig7_full_rmse"] = rmse(
            [np.array(re.findall(r"([\d.]+) [ml]", path), float)[1:] for path in paths[:4]]
        )
    return result


def paper_figures(path):
    """Return a lookup by one-based page number and original PDF image number."""
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != PAPER_SHA256:
        raise ValueError("Expected the original arXiv:2612.29058 PDF.")
    from pypdf import PdfReader

    pdf = PdfReader(BytesIO(data))

    def figure(page, number):
        return pdf.pages[page - 1]["/Resources"]["/XObject"][f"/Im{number}"]

    return figure


def compare(case, rows, path):
    """Compare vector data and rendered color bins separately, using the pinned drawing."""
    figure = paper_figures(path)
    if case == "chain60-hole":
        return _chain(rows, figure(9, 5), figure(23, 16))
    values = square_observables(rows)
    metrics = {}
    if case.startswith("square6"):
        y = _markers(figure(10, 6))
        i = int(case[-1])
        inset = 0.682 + (y["/P0"][i] - 102.78351) * 0.01 / (141.03279 - 102.78351)
        metrics["fig6_inset_delta"] = float(values[2, -1] - inset)
        if i < 4:
            ms = 0.6 + (y[f"/M{i}"] - 40.726388) * 0.4 / (147.64261 - 40.726388)
            selected = np.searchsorted(times(case), np.arange(7) / 5)
            metrics["fig6_ccs_max_abs"] = float(np.max(abs(values[2, selected] - ms)))
    if case in ("square6-F3", "square4-F2"):
        metrics.update(_square(case, values, figure(11, 7)))
    if case == "square6-F3":
        metrics.update(_spatial(rows, figure))
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("--paper", type=Path, help="Local arXiv:2612.29058 PDF to score")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--device", choices=("cpu", "cuda"))
    group.add_argument("--archive", type=Path, help="Reuse a previous output instead of evolving")
    parser.add_argument("--output", type=Path, help="Save the raw moments as NPZ")
    args = parser.parse_args()
    if args.paper and args.case in ("chain60", "square4-full"):
        parser.error("The two Table II control runs are for resource measurements only.")
    if args.archive:
        if args.output:
            parser.error("--output requires a fresh simulation")
        rows, cost = load_rows(args.case, args.archive), {}
    else:
        rows, cost = simulate(args.case, args.device or "cpu", args.output)
    record = dict(case=args.case, time=times(args.case).tolist(), **cost)
    if not args.case.startswith("chain"):
        record["D_Rh_Ms_Sstag"] = square_observables(rows).tolist()
    if args.paper:
        record.update(compare(args.case, rows, args.paper))
    print(json.dumps(record, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
