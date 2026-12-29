"""OC-CCS benchmarks from Pérez, Bermejo and Cerezo, arXiv:2612.39709v2.

Use the extracted King archives, or seed zero and Figure 7 from the v2 PDF.
See examples/ccs_annealing.ipynb for a small offline example and the data URLs.
"""

import argparse
from itertools import combinations, product
from math import prod
from pathlib import Path
import re
from time import perf_counter

import autoray as ar
import numpy as np

from pepsy.operators import ClusterLattice
from pepsy.optimizers import CoherentCoreSimulator


# Table I and Appendix A. Entries are q, bath, dt (ns), reference chi, Fig. 7 column.
CASES = {
    ("cylinder", 2): (16, "isolated", 0.005, 1024, 0),
    ("cylinder", 7): (20, "conditional", 0.005, 1024, 1),
    ("cylinder", 20): (20, "conditional", 0.010, 724, 2),
    ("diamond", 20): (24, "conditional", 0.020, 1024, 3),
    ("dimer", 20): (20, "conditional", 0.010, 724, 4),
}
FOLDERS = {
    "cylinder": "2d_(8, 8)_precision256",
    "diamond": "diamond_(5, 5, 8)_precision256",
    "dimer": "3ddimer_(3, 3, 3)_precision256",
}


def grouped_boxes(name, cap):
    """Appendix D.1 boxes containing the two physical spins of each cell."""
    shape = (5, 5) if name == "diamond" else (3, 3, 3)
    for widths in product(*(range(1, n + 1) for n in shape)):
        if 2 * prod(widths) > cap:
            continue
        choices = []
        for axis, (n, w) in enumerate(zip(shape, widths)):
            starts = n if axis == 2 and w < n else n - w + 1
            choices.append([tuple((i + k) % n for k in range(w)) for i in range(starts)])
        for intervals in product(*choices):
            if name == "diamond":
                yield [x + 5 * z + 10 * y for x, y in product(*intervals) for z in (0, 1)]
            else:
                yield [
                    x + 3 * y + 9 * z + offset
                    for x, y, z in product(*intervals)
                    for offset in (0, 27)
                ]


def simulator(
    data,
    name,
    seed,
    cap,
    bath,
    *,
    to_backend=None,
    batch_size="auto",
    memory_budget="auto",
    cuda_fusion=True,
):
    """Load each undirected bond exactly once, preserving the paper's spin labels."""
    path = Path(data) / "instances" / FOLDERS[name] / f"seed{seed:02d}.npz"
    with np.load(path) as instance:
        edges = list(zip(instance["i"].astype(int), instance["j"].astype(int), strict=True))
        bonds = instance["Jij"]
    regions = None
    if name == "cylinder":
        lattice = ClusterLattice.square(8, 8, cyclic=(False, True))
        lookup = {
            frozenset((divmod(i, 8), divmod(j, 8))): v
            for (i, j), v in zip(edges, bonds, strict=True)
        }
        if len(edges) != len(lattice.edges) or set(lookup) != set(map(frozenset, lattice.edges)):
            raise ValueError("Expected the 120 bonds of the 8 by 8 cylinder.")
        bonds = [lookup[frozenset(e)] for e in lattice.edges]
    else:
        lattice = ClusterLattice(50 if name == "diamond" else 54, edges)
        regions = grouped_boxes(name, cap)
    return CoherentCoreSimulator(
        lattice=lattice,
        hamiltonian=bonds,
        core_size=cap,
        regions=regions,
        initial_state="ground",
        bath=bath,
        to_backend=to_backend,
        batch_size=batch_size,
        memory_budget=memory_budget,
        cuda_fusion=cuda_fusion,
    )


def figure7(pdf, column):
    """Read seed-zero scatter coordinates from the vector drawing, in pair order.

    The v2 Matplotlib PDF draws each panel's markers by successive translations.
    Tick marks at ±1 are inset from the frame, whose limits are ±1.04.
    """
    from pypdf import PdfReader

    page = PdfReader(pdf).pages[18]
    form = page["/Resources"]["/XObject"]["/Im7"]
    content = form.get_data().decode("latin1")
    boxes = re.findall(r"q ([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+) re W n /A3", content)
    if len(boxes) < 10 or not 0 <= column < 5:
        raise ValueError("Expected the Figure 7 layout of arXiv:2612.39709v2.")

    def coordinates(panel):
        x, y, w, h = map(float, boxes[panel])
        offsets = re.findall(rf"1 0 0 1 ([-.\d]+) ([-.\d]+) cm /M{panel} Do", content)
        if len(offsets) != (2016, 2016, 2016, 1225, 1431)[column]:
            raise ValueError("Unexpected number of points in Figure 7.")
        points = np.cumsum(np.array(offsets, float), axis=0)
        return ((points - [x + w / 2, y + h / 2]) * 2.08 / [w, h]).T

    ref, top = coordinates(column)
    check, log = coordinates(column + 5)
    np.testing.assert_allclose(ref, check, rtol=0, atol=1e-8)
    predictions = {"log": log}
    if column < 2:  # The remaining top panels show MPS-CCS.
        predictions["inverse"] = top
    return ref, predictions


def reference(data, name, duration, chi, seed):
    """Read the row-major strict upper triangle from the King MPS archive."""
    folder = FOLDERS[name].replace("3ddimer_", "3d_")
    root = Path(data) / "correlations" / "mps" / folder / f"{duration}ns" / f"chi{chi}"
    with np.load(root / "correlations_uppertriangular_20_seeds.npz") as archive:
        return archive["corrs"][seed]


def score(matrices, ref, predictions):
    """Equation 17 error in percent, Appendix G consistency and figure agreement."""
    output = {}
    for name, matrix in matrices.items():
        n = len(matrix)
        pairs = matrix[np.triu_indices(n, 1)]
        if ref.shape != pairs.shape or not np.linalg.norm(ref):
            raise ValueError("Expected a nonzero upper-triangle reference in pair order.")
        i, j, k = np.array(list(combinations(range(n), 3))).T
        minimum = min(
            np.min(1 + a * matrix[i, j] + b * matrix[j, k] + a * b * matrix[i, k])
            for a, b in product((-1, 1), repeat=2)
        )
        row = {
            "error_percent": float(100 * np.linalg.norm(pairs - ref) / np.linalg.norm(ref)),
            "min_G1": float(minimum),
        }
        if name in predictions:
            row["max_abs_vs_figure"] = float(np.max(np.abs(pairs - predictions[name])))
        output[name] = row
    return output


def benchmark(
    data,
    *,
    name="cylinder",
    duration=2,
    seed=0,
    pdf=None,
    core_size=None,
    bath=None,
    output=None,
    to_backend=None,
    batch_size="auto",
    memory_budget="auto",
    cuda_fusion=True,
):
    """Run one instance, returning the matrices and per-method measurements."""
    q, default_bath, dt, chi, column = CASES[name, duration]
    cap = q if core_size is None else core_size
    bath = bath or default_bath
    if pdf is not None:
        if seed != 0:
            raise ValueError("Figure 7 only contains seed zero.")
        ref, plotted = figure7(pdf, column)
        if cap != q or bath != default_bath:
            plotted = {}
    else:
        ref = reference(data, name, duration, chi, seed)
        plotted = {}
    schedule = np.loadtxt(Path(data) / "ADV1.csv")
    if (
        schedule[0, 0] != 0
        or schedule[-1, 0] != 1
        or not np.allclose(schedule[0, 1:], [5.596, 0.113])
    ):
        raise ValueError("Use the corrected ADV1 schedule in reduced time.")
    schedule[:, 0] *= duration
    sim = simulator(
        data,
        name,
        seed,
        cap,
        bath,
        to_backend=to_backend,
        batch_size=batch_size,
        memory_budget=memory_budget,
        cuda_fusion=cuda_fusion,
    )
    print(
        name,
        duration,
        "ns, seed",
        seed,
        bath,
        "q =",
        cap,
        len(sim.region_weights),
        "cores,",
        sim.uncovered_pairs,
        "uncovered pairs",
        sim.backend_info(),
        flush=True,
    )
    if sim.backend_device.startswith("cuda"):
        import torch

        torch.cuda.synchronize(sim.backend_device)
    t0 = perf_counter()
    result = sim.run(schedule, dt)
    if sim.backend_device.startswith("cuda"):
        torch.cuda.synchronize(sim.backend_device)
    print(f"{perf_counter() - t0:.2f} s, min inverse eigenvalue", result.inverse_min_eigenvalue)
    print("Execution plan", result.info["execution_plan"])
    # Only the final matrices cross to NumPy for scoring and archival.
    matrices = {key: ar.to_numpy(value) for key, value in result.matrices.items()}
    if output is not None:
        np.savez(output, **matrices)
    scores = score(matrices, ref, plotted)
    for method, record in (scores | result.failures).items():
        print(method, record)
    return result, scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "data", type=Path, help="Folder with instances/, ADV1.csv and optionally correlations/"
    )
    parser.add_argument("--name", choices=FOLDERS, default="cylinder")
    parser.add_argument("--duration", type=int, choices=(2, 7, 20), default=2)
    parser.add_argument("--seed", type=int, choices=range(20), default=0)
    parser.add_argument("--pdf", type=Path, help="Use Figure 7 of the v2 paper for seed 0")
    parser.add_argument(
        "--bath",
        choices=("conditional", "isolated", "mean-field", "self-consistent"),
        help="The two mean-field baths give zero field for this spin-flip symmetric preparation.",
    )
    parser.add_argument("--core-size", type=int)
    parser.add_argument("--backend", choices=("numpy", "torch-cpu", "torch-cuda"), default="numpy")
    parser.add_argument(
        "--batch-size", type=int, default=argparse.SUPPRESS, help="Maximum cores per batch"
    )
    parser.add_argument(
        "--memory-budget",
        type=int,
        default=argparse.SUPPRESS,
        help="Forward memory budget in bytes",
    )
    parser.add_argument("--cuda-fusion", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output", type=Path, help="Save matrices as NPZ")
    args = parser.parse_args()
    if (args.name, args.duration) not in CASES:
        parser.error("The cubic benchmarks use --duration 20.")
    backend = vars(args).pop("backend")
    if backend != "numpy":
        import torch

        from pepsy.backends import build_backend

        device = backend.removeprefix("torch-")
        if device == "cuda" and not torch.cuda.is_available():
            parser.error("Torch CUDA requires a visible GPU.")
        args.to_backend = build_backend(device, dtype=torch.complex128, set_default=False)
    benchmark(**vars(args))
