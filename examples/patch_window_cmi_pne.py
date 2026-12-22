"""Benchmark window selection, CMI boundaries, and a BP-free PNE join."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from itertools import combinations, permutations, product
from math import exp, fsum, log, prod
from pathlib import Path
from time import perf_counter

import numpy as np
import quimb.tensor as qtn
from quimb.tensor.belief_propagation import D1BP

from pepsy.boundary import PatchContract
from pepsy.bp import ScalarClusterCache, partitioned_expand

from patch_window_series import (
    apply_spin_bonds,
    exact_spin_transfer,
    level_shapes,
    make_model,
    make_network,
    sliding_patches,
    spin_layers,
)


def entropy(weights):
    probabilities = weights[weights > 0] / weights.sum()
    return -float(probabilities @ np.log(probabilities))


def conditional_information(weights, nleft, nright):
    """Evaluate I(left; right | shared) on axes ordered left, shared, right."""
    left = tuple(range(nleft))
    right = tuple(range(weights.ndim - nright, weights.ndim))
    return max(
        0.0,
        fsum(
            (
                entropy(weights.sum(axis=left)),
                entropy(weights.sum(axis=right)),
                -entropy(weights.sum(axis=left + right)),
                -entropy(weights),
            )
        ),
    )


def tensor_subset(network, tids):
    return qtn.TensorNetwork([network.tensor_map[tid] for tid in sorted(tids)])


def local_window_score(network, patch, seams, messages):
    """Score the dependence between the outer internal seams of a four-layer window."""
    local = tensor_subset(network, patch)
    for index in local.outer_inds():
        (tid,) = patch.intersection(network.ind_map[index])
        local.add_tensor(qtn.Tensor(messages[index, tid], inds=(index,)))
    left, middle, right = seams
    # Average over two complementary subsets of the middle seam. Conditioning
    # on the whole seam would make the two ends independent by construction.
    scores = []
    for shared in (middle[::2], middle[1::2]):
        joint = local.contract(output_inds=(*left, *shared, *right), optimize="greedy").data
        scores.append(conditional_information(joint, len(left), len(right)))
    return fsum(scores) / len(scores)


def metrics(value, exact, started, report=None):
    result = dict(
        estimate=float(value),
        signed_error=float(value) / exact - 1,
        seconds=perf_counter() - started,
    )
    if report is not None:
        result.update(
            jobs=report.contractions,
            flops=sum(r.flops for r in report.region_costs),
            log2_peak_entries=report.peak_memory_log2,
        )
    return result


def compare_windows(shape, network, sites, bonds, exact, promotions):
    setup = perf_counter()
    bp = D1BP(
        network,
        messages={
            (ix, tid): np.full(2, 0.5) for ix, ends in network.ind_map.items() for tid in ends
        },
        update="parallel",
        normalize="L1",
        distance="L1",
        local_convergence=False,
        diis=False,
    )
    for _ in range(4):
        bp.iterate(tol=1e-12)
    setup_seconds = perf_counter() - setup
    cache = ScalarClusterCache()

    def evaluate(patches):
        started = perf_counter()
        plan = PatchContract(patches, boundary="bp", bp_options={"cache": cache})
        value, report = plan.contract(network, messages=bp.messages, return_report=True)
        return metrics(value, exact, started, report)

    compact = tuple(
        patch
        for widths in level_shapes(shape, 2, compact=True)
        for patch in sliding_patches(shape, widths, sites)
    )
    families = []
    candidates = []
    for axis in range(len(shape)):
        widths = tuple(4 if i == axis else 2 for i in range(len(shape)))
        families.append(sliding_patches(shape, widths, sites))
        for origin in np.ndindex(tuple(n - w + 1 for n, w in zip(shape, widths, strict=True))):
            points = [
                tuple(s + i for s, i in zip(origin, offset, strict=True))
                for offset in np.ndindex(widths)
            ]
            if not all(point in sites for point in points):
                continue
            seam_indices = defaultdict(list)
            for point in points:
                offset = point[axis] - origin[axis]
                if offset < 3:
                    neighbor = point[:axis] + (point[axis] + 1,) + point[axis + 1 :]
                    seam_indices[offset].append(bonds[point, neighbor])
            center = np.array(origin) + (np.array(widths) - 1) / 2
            candidates.append(
                (
                    frozenset(sites[p] for p in points),
                    tuple(seam_indices[i] for i in range(3)),
                    center,
                    axis,
                    origin,
                )
            )

    results = {
        "compact": evaluate(compact),
        "union": evaluate((*compact, *(p for group in families for p in group))),
    }
    started = perf_counter()
    directional = [evaluate((*compact, *family)) for family in families]
    mean = exp(fsum(log(row["estimate"]) for row in directional) / len(directional))
    results["orientation_mean"] = metrics(mean, exact, started)
    for key in ("jobs", "flops"):
        results["orientation_mean"][key] = sum(row[key] for row in directional)
    results["orientation_mean"]["log2_peak_entries"] = max(
        row["log2_peak_entries"] for row in directional
    )

    centers = np.stack([row[2] for row in candidates])
    spread = [int(np.argmin(np.linalg.norm(centers - centers.mean(axis=0), axis=1)))]
    count = min(len(candidates), promotions)
    for _ in range(1, count):
        distances = np.linalg.norm(centers[:, None] - centers[spread], axis=-1).min(axis=1)
        distances[spread] = -1
        spread.append(int(np.argmax(distances)))

    started = perf_counter()
    scores = [
        local_window_score(network, patch, seams, bp.messages) for patch, seams, *_ in candidates
    ]
    probe_seconds = perf_counter() - started
    ranked = np.argsort(-np.round(scores, 12), kind="stable")[:count]
    for name, order in (("spread", spread), ("cmi", ranked)):
        results[name] = evaluate((*compact, *(candidates[i][0] for i in order)))
        results[name]["placements"] = [(candidates[i][3], candidates[i][4]) for i in order]
    results["cmi"].update(
        probe_jobs=2 * len(candidates),
        probe_seconds=probe_seconds,
        selected_scores=[scores[i] for i in ranked],
    )
    return dict(bp_seconds=setup_seconds, results=results)


def cut_covers(entries, overlap):
    """Find candidate covers with the same marginal sizes on each cut."""
    if len(entries) <= overlap + 1:
        return ()
    covers = []
    for order in permutations(range(len(next(iter(entries))))):
        points = sorted(entries, key=lambda point: tuple(point[i] for i in order))
        start = (len(points) - overlap) // 2
        end = start + overlap
        indices = [entries[p] for p in points]
        covers.append((tuple(indices[:start]), tuple(indices[start:end]), tuple(indices[end:])))
        if len(order) == 1 and overlap:
            # A one-dimensional frontier has no other axis order. Swap a
            # neighbor into the shared set without widening either marginal.
            for i in (start - 1, end - 1):
                swapped = indices.copy()
                swapped[i], swapped[i + 1] = swapped[i + 1], swapped[i]
                covers.append(
                    (tuple(swapped[:start]), tuple(swapped[start:end]), tuple(swapped[end:]))
                )
    # Canonicalize permutation within groups and left/right reversal.
    unique = {}
    for left, shared, right in covers:
        x, y = sorted((tuple(sorted(left)), tuple(sorted(right))))
        unique.setdefault((x, tuple(sorted(shared)), y), (left, shared, right))
    return tuple(unique.values())


def slab_windows(shape, sites):
    return sliding_patches(shape, (2, *shape[1:]), sites)


def compare_cmi_sweeps(shape, network, sites, bonds, exact):
    cuts = [
        {p[1:]: ix for (p, q), ix in bonds.items() if p[0] == step + 1 < q[0]}
        for step in range(shape[0] - 2)
    ]
    overlap = 2 if len(shape) == 2 else 4
    results = {}
    for name, width, limit in (
        ("disjoint", 0, 1),
        ("fixed", overlap, 1),
        ("adaptive", overlap, None),
        ("wide", 2 * overlap, 1),
    ):
        started = perf_counter()
        groups = {
            step: [
                (left + shared, shared + right)
                for left, shared, right in cut_covers(entries, width)[:limit]
            ]
            for step, entries in enumerate(cuts)
        }
        plan = PatchContract(slab_windows(shape, sites), boundary="cmi", max_frontier_entries=16384)
        value, report = plan.contract(network, boundary_groups=groups, return_report=True)
        results[name] = metrics(value, exact, started, report)
    return results


def seam_halves(shape, fields, couplings, cut):
    layers = tuple(spin_layers(shape, fields, couplings))
    left = layers[0][0]
    for diagonal, strengths in layers[1:cut]:
        left = diagonal * apply_spin_bonds(left, strengths)
    right = layers[-1][0]
    for i in range(len(layers) - 1, cut, -1):
        right = layers[i - 1][0] * apply_spin_bonds(right, layers[i][1])
    return left, right, layers[cut][1]


def projected_join(left, right, strengths, projected):
    """Apply rank-one uniform virtual projectors to a subset of crossing bonds."""
    axes = tuple(sorted(projected))
    other = tuple(j for j in range(len(strengths)) if j not in projected)
    scale = prod((1 + exp(strengths[j])) / 2 for j in axes)
    residual = apply_spin_bonds(right.sum(axis=axes), tuple(strengths[j] for j in other))
    return scale * float(np.sum(left.sum(axis=axes) * residual))


def complementary_join(left, right, strengths, groups):
    """Contract the PNE residue independently in the even/odd virtual basis."""
    change_of_basis = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    for axis in range(len(strengths)):
        left = np.moveaxis(np.tensordot(change_of_basis, left, axes=(1, axis)), 0, axis)
        right = np.moveaxis(np.tensordot(change_of_basis, right, axes=(1, axis)), 0, axis)
    weights = left * right
    for axis, strength in enumerate(strengths):
        eigenvalues = np.array([exp(strength) + 1, exp(strength) - 1])
        weights *= eigenvalues.reshape((1,) * axis + (2,) + (1,) * (weights.ndim - axis - 1))
    for group in groups:
        weights[tuple(0 if j in group else slice(None) for j in range(weights.ndim))] = 0
    return float(weights.sum())


def pne_join(left, right, strengths, groups):
    """Use the combinatorial PNE for disjoint multi-index cut partitions."""
    return fsum(
        (-1) ** (size + 1) * projected_join(left, right, strengths, frozenset().union(*chosen))
        for size in range(1, len(groups) + 1)
        for chosen in combinations(groups, size)
    )


def ordered_phase_join(left, right, strengths, active):
    """Project the fused seam onto the two fully aligned spin configurations."""
    # The positive bond factors are symmetric square roots for these controls.
    # A normalized virtual row for either spin has norm sqrt(exp(J)) before
    # normalization. The overlap of the two rows is exp(-J).
    inactive = tuple(j for j in range(len(strengths)) if j not in active)
    strengths = tuple(strengths[j] for j in sorted(active))
    gram_overlap = exp(-fsum(strengths))
    gram = np.array([[1.0, gram_overlap], [gram_overlap, 1.0]])

    def amplitudes(weights):
        weights = weights.sum(axis=inactive)
        values = []
        for spin in (0, 1):
            value = weights
            for strength in strengths:
                row = np.full(2, exp(-strength / 2))
                row[spin] = exp(strength / 2)
                value = np.tensordot(row, value, axes=(0, 0))
            values.append(float(value))
        return values

    return float(amplitudes(left) @ np.linalg.solve(gram, amplitudes(right)))


def compare_pne(shape, fields, couplings, network, sites, bonds, exact):
    started = perf_counter()
    cut = shape[0] // 2
    left, right, strengths = seam_halves(shape, fields, couplings, cut)
    half_seconds = perf_counter() - started
    bond_ids = {p[1:]: ix for (p, q), ix in bonds.items() if p[0] == cut - 1 < q[0]}
    spin_axis = {bond_ids[p]: i for i, p in enumerate(np.ndindex(shape[1:])) if p in bond_ids}
    active = frozenset(spin_axis.values())
    covers = cut_covers(bond_ids, overlap=2 if len(shape) == 2 else 4)

    # Use an unconditioned two-layer neighborhood on the left side. Keep
    # the crossing variables open and sum all other open virtual variables.
    started = perf_counter()
    halo = tensor_subset(network, [tid for p, tid in sites.items() if cut - 2 <= p[0] < cut])
    for ix in halo.outer_inds():
        if ix not in spin_axis:
            halo.add_tensor(qtn.Tensor(np.ones(2), inds=(ix,)))
    probes = {}

    def score(cover):
        first, shared, second = cover
        for a, b in product(first, second):
            key = (min(a, b), tuple(sorted(shared)), max(a, b))
            if key not in probes:
                outputs = (key[0], *key[1], key[2])
                joint = halo.contract(output_inds=outputs, optimize="greedy").data
                probes[key] = conditional_information(joint, 1, 1)
        return max(
            probes[min(a, b), tuple(sorted(shared)), max(a, b)] for a, b in product(first, second)
        )

    chosen = min(covers, key=score)
    probe_seconds = perf_counter() - started
    results = {}
    started = perf_counter()
    results["all_projected"] = metrics(
        projected_join(left, right, strengths, active), exact, started
    )
    if not any(fields.values()) and all(j > 0 for j in couplings.values()):
        started = perf_counter()
        results["two_phase_modes"] = metrics(
            ordered_phase_join(left, right, strengths, active), exact, started
        )
    for name, (a, shared, c) in (("fixed", covers[0]), ("cmi", chosen), ("cmi_refined", chosen)):
        started = perf_counter()
        partitions = (a, c)
        if name == "cmi_refined":
            partitions = tuple(
                part
                for group in partitions
                for part in (group[: len(group) // 2], group[len(group) // 2 :])
                if part
            )
        groups = tuple(frozenset(spin_axis[ix] for ix in group) for group in partitions)
        estimate = pne_join(left, right, strengths, groups)
        results[name] = metrics(estimate, exact, started)
        results[name].update(
            shared=list(shared),
            score=score((a, shared, c)),
            terms=2 ** len(groups) - 1,
            max_active_legs=len(active) - min(map(len, groups)),
        )
        if name != "fixed":
            residue = complementary_join(left, right, strengths, groups)
            np.testing.assert_allclose(estimate + residue, exact, rtol=5e-12, atol=0)
            results[name].update(
                residue_fraction=residue / exact,
                reconstruction_error=abs((estimate + residue) / exact - 1),
            )
    if len(shape) == 2 or prod(shape) <= 48:
        a, _, c = chosen
        public = partitioned_expand(
            network,
            partitions=(a, c),
            form="combinatorial",
            norm="1norm",
            projectors={ix: np.full((2, 2), 0.5) for ix in (*a, *c)},
            run_bp=False,
            optimize="greedy",
        )
        np.testing.assert_allclose(public.estimate, results["cmi"]["estimate"], rtol=5e-12, atol=0)
        results["cmi"]["public_difference"] = abs(public.estimate / results["cmi"]["estimate"] - 1)
    results["cmi"].update(probe_seconds=probe_seconds, probe_jobs=len(probes))
    return dict(half_seconds=half_seconds, results=results)


def run_case(shape, case, seed, promotions):
    fields, couplings = make_model(shape, case, seed)
    network, sites = make_network(fields, couplings)
    bonds = dict(zip(couplings, (f"bond{i}" for i in range(len(couplings))), strict=True))
    exact = exact_spin_transfer(shape, fields, couplings)
    windows = compare_windows(shape, network, sites, bonds, exact, promotions)
    cmi = compare_cmi_sweeps(shape, network, sites, bonds, exact)
    pne = compare_pne(shape, fields, couplings, network, sites, bonds, exact)
    return dict(shape=shape, case=case, seed=seed, exact=exact, windows=windows, cmi=cmi, pne=pne)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dimension", type=int, choices=(2, 3))
    parser.add_argument("--case", choices=("uniform", "hole", "domains", "frustrated"))
    parser.add_argument("--promotions", type=int, default=8)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.promotions < 1:
        parser.error("--promotions must be positive")
    rows = []
    for shape in ((10, 8), (6, 5, 4)):
        if args.dimension and len(shape) != args.dimension:
            continue
        for case in ("uniform", "hole", "domains", "frustrated"):
            if args.case and case != args.case:
                continue
            for seed in (17, 83, 117) if case in {"domains", "frustrated"} else (17,):
                result = run_case(shape, case, seed, args.promotions)
                rows.append(result)
                print(f"{shape} {case} {seed}", flush=True)
                for name, methods in (
                    ("windows", result["windows"]["results"]),
                    ("CMI sweep", result["cmi"]),
                    ("PNE join", result["pne"]["results"]),
                ):
                    errors = ", ".join(
                        f"{k}={abs(row['signed_error']):.4%}" for k, row in methods.items()
                    )
                    print(f"  {name}: {errors}", flush=True)
                if args.output:
                    args.output.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
