"""Compare compact and complete patch-window series on open scalar lattices."""

from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import product
from math import expm1, log

import numpy as np
import quimb.tensor as qtn
from quimb.tensor.belief_propagation import D1BP

from pepsy.boundary import PatchContract
from pepsy.bp import ScalarClusterCache


def make_model(shape, case, seed):
    """Specify spin weights exp(h*(1-2*s))/2 and bond weights exp(J*[s=t])."""
    rng = np.random.default_rng(seed)
    active = [
        p
        for p in np.ndindex(shape)
        if case != "hole" or any(p[a] not in (shape[a] // 2 - 1, shape[a] // 2) for a in (0, 1))
    ]
    fields = {p: 0.0 if case in {"uniform", "hole"} else rng.normal(scale=0.10) for p in active}
    couplings = {}
    for p in active:
        for axis in range(len(shape)):
            q = p[:axis] + (p[axis] + 1,) + p[axis + 1 :]
            if q not in fields:
                continue
            if case == "domains":
                preferred_axis = int(p[0] + q[0] >= shape[0])
                strength = (1.20 if axis == preferred_axis else 0.47) + rng.uniform(-0.08, 0.08)
            elif case == "frustrated":
                strength = rng.uniform(0.65, 1.25) * (-1 if rng.random() < 0.28 else 1)
            else:
                strength = 0.88
            couplings[p, q] = strength
    return fields, couplings


def make_network(fields, couplings):
    """Factor the bond weights into strictly positive tensors with virtual legs only."""
    adjacent = defaultdict(list)
    for index, ((p, q), strength) in enumerate(couplings.items()):
        weight = np.exp(abs(strength) * np.eye(2))
        spectrum, vectors = np.linalg.eigh(weight)
        root = (vectors * np.sqrt(spectrum)) @ vectors.T
        if strength < 0:
            root = root * np.exp(strength / 2)
        name = f"bond{index}"
        adjacent[p].append((name, root))
        adjacent[q].append((name, root[::-1] if strength < 0 else root))
    tensors = []
    for point, field in fields.items():
        edges = adjacent[point]
        data = np.zeros((2,) * len(edges))
        for spin in (0, 1):
            term = np.exp(field * (1 - 2 * spin)) / 2
            for _, root in edges:
                term = np.multiply.outer(term, root[spin])
            data += term
        tensors.append(qtn.Tensor(data, inds=[name for name, _ in edges]))
    network = qtn.TensorNetwork(tensors)
    return network, dict(zip(fields, network.tensor_map, strict=True))


def spin_layers(shape, fields, couplings):
    """Yield each spin layer's diagonal weights and incoming bond strengths."""
    cross_section = tuple(np.ndindex(shape[1:]))
    positions = {point: axis for axis, point in enumerate(cross_section)}
    width = len(cross_section)
    for layer in range(shape[0]):
        energy = np.zeros((2,) * width)
        for site, field in fields.items():
            if site[0] == layer and field != 0:
                dimensions = [1] * width
                dimensions[positions[site[1:]]] = 2
                energy += np.array([field, -field]).reshape(dimensions)
        for (p, q), strength in couplings.items():
            if p[0] == q[0] == layer:
                dimensions = [1] * width
                dimensions[positions[p[1:]]] = dimensions[positions[q[1:]]] = 2
                energy += (strength * np.eye(2)).reshape(dimensions)
        # A site removed by the mask is a dummy spin. Its two states sum to one.
        np.exp(energy, out=energy)
        energy /= 2**width
        strengths = tuple(
            couplings.get(((layer - 1, *point), (layer, *point)), 0.0)
            for point in cross_section
        )
        yield energy, strengths


def apply_spin_bonds(weights, strengths):
    """Apply the Kronecker product of the two-state bond matrices."""
    for axis, strength in enumerate(strengths):
        updated = weights * np.exp(strength)
        updated += np.flip(weights, axis)
        weights = updated
    return weights


def exact_spin_transfer(shape, fields, couplings):
    """Contract spin layers along the first axis without assembling a transfer matrix."""
    layers = iter(spin_layers(shape, fields, couplings))
    running, _ = next(layers)
    for diagonal, strengths in layers:
        running = apply_spin_bonds(running, strengths) * diagonal
    return float(running.sum())


def sliding_patches(shape, widths, sites):
    """Slide a bounding box at stride one, retaining the sites present inside it."""
    offsets = tuple(np.ndindex(widths))
    starts = [range(n - w + 1) for n, w in zip(shape, widths, strict=True)]
    windows = []
    for origin in product(*starts):
        coordinates = (tuple(a + b for a, b in zip(origin, p, strict=True)) for p in offsets)
        patch = frozenset(sites[p] for p in coordinates if p in sites)
        if patch:
            windows.append(patch)
    return tuple(dict.fromkeys(windows))


def level_shapes(shape, level, *, compact):
    """Maximal cuboids for all admitted side-increment orders through this level."""
    candidates = [
        widths
        for widths in product(*(range(2, min(n, level + 2) + 1) for n in shape))
        if sum(widths) <= 2 * len(shape) + level and (not compact or max(widths) - min(widths) <= 1)
    ]
    return tuple(
        widths
        for widths in candidates
        if not any(
            widths != other and all(a <= b for a, b in zip(widths, other, strict=True))
            for other in candidates
        )
    )


def guarded_wynn(logs):
    """Apply epsilon-2 to three log scalars with decreasing, same-sign increments."""
    if len(logs) < 3:
        return None
    previous = logs[-2] - logs[-3]
    current = logs[-1] - logs[-2]
    if abs(previous) >= 1e-13 and 0 < current / previous < 0.8:
        step = current**2 / (previous - current)
        if abs(step) < 10:
            return logs[-1] + step
    return None


def run_case(shape, case, seed, max_level, bp_sweeps):
    fields, couplings = make_model(shape, case, seed)
    network, sites = make_network(fields, couplings)
    exact = exact_spin_transfer(shape, fields, couplings)
    uniform = {
        (index, tid): np.full(2, 0.5) for index, ends in network.ind_map.items() for tid in ends
    }
    bp = D1BP(
        network,
        messages=uniform,
        update="parallel",
        normalize="L1",
        distance="L1",
        local_convergence=False,
        diis=False,
    )
    for _ in range(bp_sweeps):
        bp.iterate(tol=1e-12)
    messages = bp.messages
    cache = ScalarClusterCache()
    print(f"{case} {shape}, {len(sites)} sites, {bp_sweeps} BP sweeps, exact Z={float(exact):.8g}")
    print(f"{'cover':<9} {'L':>2} {'regions':>8} {'raw error':>12} {'Wynn error':>12}")
    for name in ("compact", "complete"):
        logs = []
        previous = ()
        for level in range(max_level + 1):
            widths = level_shapes(shape, level, compact=name == "compact")
            if widths == previous:
                continue
            previous = widths
            patches = tuple(region for w in widths for region in sliding_patches(shape, w, sites))
            plan = PatchContract(
                patches, boundary="bp", optimize="greedy", bp_options={"cache": cache}
            )
            scalar, report = plan.contract(network, messages=messages, return_report=True)
            logs.append(log(float(scalar)))
            raw = abs(expm1(logs[-1] - log(exact)))
            full_cover = shape in widths
            extrapolated = None if full_cover else guarded_wynn(logs)
            accelerated = (
                "" if extrapolated is None else f"{abs(expm1(extrapolated - log(exact))):.4%}"
            )
            print(
                f"{name:<9} {level:>2} {report.regions_contracted:>8} {raw:>12.4%} {accelerated:>12}"
            )
            if full_cover:
                break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--shape",
        nargs="+",
        type=int,
        default=(8, 6),
        help="Lattice side lengths, with the exact transfer direction first.",
    )
    parser.add_argument(
        "--case", choices=("uniform", "domains", "frustrated", "hole"), default="domains"
    )
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--max-level", type=int, default=3)
    parser.add_argument("--bp-sweeps", type=int, default=4)
    args = parser.parse_args()
    if len(args.shape) not in {2, 3} or min(args.shape) < 4 or args.max_level < 0:
        parser.error("Use two or three sides of at least four and a nonnegative level.")
    if args.bp_sweeps < 1:
        parser.error("Use at least one BP sweep.")
    run_case(tuple(args.shape), args.case, args.seed, args.max_level, args.bp_sweeps)


if __name__ == "__main__":
    main()
