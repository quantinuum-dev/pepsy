"""Test environment-weighted PEPO fits and Patchwork targets on matched 4×4 snapshots."""

import argparse
import csv
import itertools
import json
import math
from pathlib import Path

import numpy as np
import quimb.tensor as qtn
from scipy.linalg import expm
from scipy.optimize import least_squares

from pepsy.bp import (
    ReducedEnvironmentUpdateProblem,
    exact_reduced_update_problem,
    loop_cluster_reduced_update_problem,
    prepare_reduced_bond_pair,
    su_cluster_reduced_update_problem,
)
from pepsy.operators import gate_simple, square_lattice_dmt_regions
from pepsy.optimizers._pepo_dmt import _factor_jacobian
from pepo_dmt_ising_4x4_su import PAIR, REGION, SHAPE, absorb_gauges
from pepo_dmt_ising_4x4_trajectory import restore_network
from pepo_dmt_ising_4x5 import pepo_density, vector_density, vector_gate


PROBE_STEPS = (1, 4, 10, 20)
PAULI = np.array([np.eye(2), [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], np.diag([1, -1])])
TRIPLE_BASIS = np.array([np.kron(np.kron(a, b), c) for a, b, c in itertools.product(PAULI, repeat=3)]) / 8


def load_patchwork(path):
    panels = {}
    with path.open() as stream:
        for row in csv.DictReader(stream):
            method = int(row["cover"]), int(row["depth"])
            point = int(row["step"]), bool(int(row["probe"]))
            region = tuple(divmod(int(row[axis]) - 1, SHAPE[1]) for axis in ("i", "j", "k"))
            moments = np.array([float(row[f"p{i}"]) for i in range(64)])
            panels.setdefault(method, {}).setdefault(point, {})[region] = np.einsum(
                "a,aij->ij", moments, TRIPLE_BASIS,
            )
    return panels


def rms_panels(actual, reference):
    return float(np.sqrt(np.mean([np.linalg.norm(actual[r] - reference[r])**2 for r in reference])))


def regional_map(pair, region):
    """Exact single-layer map of the reduced pair to one unnormalized RDM."""
    active = {pair.left_tid, pair.right_tid}
    tensors = [t for tid, t in pair.tn.tensor_map.items() if tid not in active]
    tensors.extend((pair.q_left, pair.q_right))
    for fused, original, dims in (
        (pair.physical_left_ind, pair.physical_left_original_inds, pair.physical_left_original_dims),
        (pair.physical_right_ind, pair.physical_right_original_inds, pair.physical_right_original_dims),
    ):
        dimension = math.prod(dims)
        tensors.append(qtn.Tensor(np.eye(dimension).reshape(dimension, *dims), inds=(fused, *original)))
    for site in pair.tn.gen_site_coos():
        if site not in region:
            indices = (pair.tn.upper_ind(*site), pair.tn.lower_ind(*site))
            tensors.append(qtn.Tensor(np.eye(2), inds=indices))
    external = (pair.reduced_left_ind, pair.physical_left_ind,
                pair.physical_right_ind, pair.reduced_right_ind)
    observed = tuple(ix for site in region for ix in (pair.tn.upper_ind(*site), pair.tn.lower_ind(*site)))
    data = qtn.tensor_contract(*tensors, output_inds=(*observed, *external), optimize="greedy").data
    return data.reshape(4**len(region), math.prod(pair.theta_shape))


def flatten_panel(panel, sites):
    return panel.reshape((2,) * (2 * sites)).transpose(
        tuple(i for site in range(sites) for i in (site, site + sites)),
    ).ravel()


def project_su_pair(pair, physical):
    """Express the gate_simple update in the pre-gate QR/LQ exterior bases."""
    factors = []
    for site, q, reduced, physical_inds in (
        (pair.where[0], pair.q_left, pair.reduced_left_ind, pair.physical_left_original_inds),
        (pair.where[1], pair.q_right, pair.reduced_right_ind, pair.physical_right_original_inds),
    ):
        exterior = tuple(ix for ix in q.inds if ix != reduced)
        bond = physical.bond(*pair.where)
        basis = q.transpose(*exterior, reduced).data.reshape(-1, q.ind_size(reduced))
        data = physical[site].transpose(*exterior, *physical_inds, bond).data
        data = data.reshape(basis.shape[0], 4 * physical.bond_size(*pair.where))
        np.testing.assert_allclose(basis @ (basis.conj().T @ data), data, atol=2e-12, rtol=1e-10)
        factors.append(basis.conj().T @ data)
    left, right = factors
    rank = physical.bond_size(*pair.where)
    return left.reshape(-1, rank), right.reshape(-1, 4, rank).transpose(2, 1, 0).reshape(rank, -1)


def feasible_factors(left, right, hard, reference):
    """Find factors satisfying the exact triple before optimizing the metric."""
    def unpack(real):
        x, y = np.split(real, 2)
        x, y = np.split(x + 1j * y, [left.size])
        return x.reshape(left.shape), y.reshape(right.shape)

    def residual(real):
        a, b = unpack(real)
        delta = hard @ (a @ b).ravel() - reference
        return np.concatenate((delta.real, delta.imag))

    seed = np.concatenate((left.ravel(), right.ravel()))
    seed = np.concatenate((seed.real, seed.imag))
    fit = least_squares(residual, seed, jac=lambda x: _factor_jacobian(hard, *unpack(x)),
                        max_nfev=80, gtol=1e-13, ftol=1e-13, xtol=1e-13)
    return unpack(fit.x), float(np.linalg.norm(residual(fit.x)))


def metric_weight(problem):
    """Factor the small virtual environment, leaving physical identities implicit."""
    left, p, q, right = problem.target.shape
    environment = problem.environment
    data = environment if isinstance(environment, np.ndarray) else environment.data
    metric = data.transpose(2, 3, 0, 1).reshape(left * right, left * right)
    eigenvalues, basis = np.linalg.eigh(metric)
    if eigenvalues.min() < -1e-10 * eigenvalues.max():
        raise ValueError("Open norm environment has a material negative eigenvalue")
    root = np.sqrt(np.maximum(eigenvalues, 0.))[:, None] * basis.conj().T

    def weight(x):
        grouped = x.reshape(left, p, q, right, -1).transpose(0, 3, 1, 2, 4)
        return (root @ grouped.reshape(left * right, -1)).reshape(problem.target.size, -1)

    return weight


def calibrated_loop_metric(problem):
    """Test loop inclusion–exclusion after giving its terms a common target norm."""
    pair, target = problem.pair, problem.target
    total = np.zeros_like(problem.environment.data)
    for term in problem.terms:
        env, *_ = pair._cluster_environment_from_tids(term.cluster_tids, optimize="greedy")
        regional = ReducedEnvironmentUpdateProblem(pair, env, target)
        if regional.target_norm <= 0:
            raise ValueError("Loop region has a nonpositive target norm")
        total += term.count * env.data / regional.target_norm
    l, r = total.shape[:2]
    matrix = total.transpose(2, 3, 0, 1).reshape(l * r, l * r)
    values, vectors = np.linalg.eigh((matrix + matrix.conj().T) / 2)
    psd = (vectors * np.maximum(values, 0.)) @ vectors.conj().T
    data = psd.reshape(l, r, l, r).transpose(2, 3, 0, 1)
    return ReducedEnvironmentUpdateProblem(pair, data, target), int(np.count_nonzero(values < 0))


def constrained_sweeps(problem, factors, hard, reference, *, soft=None, sweeps=4):
    """Solve each factor update in the nullspace of the hard regional map."""
    left, right = factors
    weight = metric_weight(problem)
    flat_target = problem.target.ravel()
    scale = np.sqrt(problem.target_norm)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Compression metric has a nonpositive target norm")
    target = weight(flat_target)[:, 0] / scale
    if soft is not None:
        soft_map, soft_target = soft
        target = np.concatenate((target, soft_target))
    np.testing.assert_allclose(np.linalg.norm(weight(flat_target))**2, problem.target_norm, rtol=1e-10)
    accepted = 0
    for _ in range(sweeps):
        previous = accepted
        for update_left in (False, True):
            # Balance the fixed factor so the pseudoinverse is taken in an orthonormal basis.
            if update_left:
                q, r = np.linalg.qr(right.T)
                left, right = left @ r.T, q.T
                design = np.kron(np.eye(left.shape[0]), right.T)
            else:
                q, r = np.linalg.qr(left)
                left, right = q, r @ right
                design = np.kron(left, np.eye(right.shape[1]))
            start = (left if update_left else right).ravel()
            constraint = hard @ design
            u, singular, vh = np.linalg.svd(constraint, full_matrices=True)
            rank = np.count_nonzero(singular > singular[0] * 1e-11)
            free = vh[rank:].conj().T
            correction = vh[:rank].conj().T @ (
                (u[:, :rank].conj().T @ (reference - constraint @ start)) / singular[:rank]
            )
            feasible = start + correction
            objective = weight(design) / scale
            if soft is not None:
                objective = np.concatenate((objective, soft_map @ design))
            response = np.linalg.lstsq(objective @ free, target - objective @ feasible, rcond=1e-11)[0]
            trial = feasible + free @ response
            if (np.linalg.norm(constraint @ trial - reference) < 1e-8
                    and np.linalg.norm(objective @ trial - target)
                    < np.linalg.norm(objective @ start - target) - 1e-12):
                if update_left:
                    left = trial.reshape(left.shape)
                else:
                    right = trial.reshape(right.shape)
                accepted += 1
        if accepted == previous:
            break
    return left, right


def compare_bond(state, gauges, gate, exact_panels, patchwork_panels):
    pair = prepare_reduced_bond_pair(state, gauges, where=PAIR, which="both", run_bp=False)
    gate_pair = gate, gate.conj()
    options = dict(optimize="greedy", max_peak_memory_log2=26)
    exact = exact_reduced_update_problem(pair, gate_pair, psd_project=False, **options)
    su_norm = su_cluster_reduced_update_problem(pair, gate_pair, which="both", radius=0, **options)
    plaquette = su_cluster_reduced_update_problem(
        pair, gate_pair, which="both", radius=4, cluster_mode="loopunion", fillin=True, **options,
    )
    loop = loop_cluster_reduced_update_problem(
        pair, gate_pair, which="both", base_radius=4, max_loop_size=6,
        cluster_mode="loopunion", fillin=True, include_full_system=False, **options,
    )
    calibrated_loop, clipped = calibrated_loop_metric(loop)
    su_gauges = dict(gauges)
    su = gate_simple(state, gate, PAIR, gauges=su_gauges, max_bond=4, cutoff=0.,
                     renorm=False, smudge=0., inplace=False)
    su = absorb_gauges(su, su_gauges)
    factors = project_su_pair(pair, su)
    prefactor = 10 ** float(state.exponent)
    hard = regional_map(pair, REGION)
    before = pair.theta_array()
    np.testing.assert_allclose(prefactor * (hard @ before.ravel()),
                               flatten_panel(pepo_density(pair.reconstruct_tn(), REGION), 3),
                               atol=1e-11)
    reference = hard @ exact.target.ravel()
    hard_scale = np.linalg.norm(reference)
    hard, reference = hard / hard_scale, reference / hard_scale
    seed, mismatch = feasible_factors(*factors, hard, reference)
    if mismatch > 1e-8:
        raise ValueError(f"Reduced-basis RDM feasibility residual {mismatch:.3g}")

    nearby = [r for r in exact_panels if set(PAIR) <= set(r) and r != REGION]
    patch_targets = {r: patchwork_panels[r] for r in nearby}
    held_out = {r: panel for r, panel in exact_panels.items() if r != REGION and r not in nearby}

    def score(factors):
        left, right = factors
        theta = (left @ right).reshape(exact.target.shape)
        rank = left.shape[1]
        physical = pair.reconstruct_tn(left.reshape(exact.target.shape[:2] + (rank,)),
                                        right.reshape((rank,) + exact.target.shape[2:]))
        panels = {region: pepo_density(physical, region) for region in exact_panels}
        trace = np.trace(panels[REGION])
        normalized = {r: p / trace for r, p in panels.items()}
        return {
            "hs_relative": float(np.sqrt(max(0., exact.cost(theta) / exact.target_norm))),
            "hard_relative": float(np.linalg.norm(hard @ theta.ravel() - reference)),
            "normalized_rdm_rms": rms_panels(normalized, exact_panels),
            "held_out_rdm_rms": rms_panels(normalized, held_out),
            "patch_target_rms": rms_panels(normalized, patch_targets),
        }

    result = {"simple_update": score(factors), "feasible_seed": score(seed)}
    metrics = (("su_norm", su_norm), ("plaquette", plaquette), ("loop6", loop),
               ("calibrated_loop6", calibrated_loop), ("exact_norm", exact))
    for name, environment in metrics:
        if environment.target_norm <= 0:
            result[name] = {"status": "nonpositive target norm after PSD projection",
                            "clipped_eigenvalues": environment.clipped_eigenvalues}
            continue
        candidate = constrained_sweeps(environment, seed, hard, reference)
        result[name] = score(candidate)
        if name == "exact_norm":
            exact_factors = candidate
    result["calibrated_loop6"]["clipped_eigenvalues"] = clipped
    result["exact_refit"] = score(constrained_sweeps(exact, exact_factors, hard, reference))
    auxiliary_map = np.concatenate([regional_map(pair, r) for r in nearby])
    # The hard triple fixes the incoming PEPO trace. Restore that scale on auxiliary targets.
    trace = np.trace(pepo_density(pair.reconstruct_tn(), REGION)) / prefactor
    for name, target_panels in (("patchwork", patchwork_panels), ("oracle", exact_panels)):
        target = trace * np.concatenate([flatten_panel(target_panels[r], 3) for r in nearby])
        for beta in (.01, .1):
            factor = np.sqrt(beta / len(nearby)) / abs(trace)
            candidate = constrained_sweeps(
                exact, exact_factors, hard, reference, soft=(factor * auxiliary_map, factor * target),
            )
            result[f"{name}_{beta:g}"] = score(candidate)
    # Choose by the available patch targets and the compression budget alone.
    baseline = result["exact_refit"]
    admissible = ["exact_refit", *(
        name for name in ("patchwork_0.01", "patchwork_0.1")
        if result[name]["hs_relative"] <= 1.05 * baseline["hs_relative"]
        and result[name]["hard_relative"] < 1e-8
    )]
    result["budget_selection"] = min(admissible, key=lambda name: result[name]["patch_target_rms"])
    return result


def run(patchwork, checkpoint, output):
    state = qtn.PEPO_product_operator([[.5 * (np.eye(2) + PAULI[1])] * 4 for _ in range(4)])
    sites = tuple(state.gen_site_coos())
    edges = tuple(tuple(sorted(edge)) for edge in state.gen_bond_coos())
    neighbors = {site: sorted(b if a == site else a for a, b in edges if site in (a, b))
                 for site in sites}
    triples = tuple(tuple(sites[i] for i in r) for r in
                    square_lattice_dmt_regions(*SHAPE, region_size=3, map_mode="row-major"))
    x_half = expm(.5j * .25 * .7 * PAULI[1])
    zz = expm(1j * .25 * np.diag([1., -1., -1., 1.]))
    half_field = [(x_half, (site,)) for site in sites]
    schedule = half_field + [(zz, pair) for pair in edges] + half_field
    su = dict(max_bond=4, cutoff=1e-12, cutoff_mode="rel", renorm=False, strip_exponent=True, smudge=0.)
    vector = np.full(2**16, 2**-8, dtype=complex)
    gauges = {}
    references = {}
    snapshots = {}
    for step in range(21):
        references[step, False] = {r: vector_density(vector, r, SHAPE) for r in triples}
        if step in PROBE_STEPS:
            probed = vector_gate(vector, zz, PAIR, SHAPE)
            references[step, True] = {r: vector_density(probed, r, SHAPE) for r in triples}
            snapshots[f"plain_t{step / 4:g}"] = (step, state.copy(), dict(gauges))
        if step == 20:
            break
        gate_simple(state, schedule, gauges=gauges, **su)
        for gate, where in schedule:
            vector = vector_gate(vector, gate, where, SHAPE)

    with np.load(checkpoint, allow_pickle=False) as stored:
        protected, protected_gauges = state.copy(), {}
        restore_network(stored, "protected", protected, protected_gauges, sites, edges, neighbors)
        np.testing.assert_allclose(vector, stored["vector"], atol=1e-12)
        snapshots["protected_t5"] = (20, protected, protected_gauges)

    summary = {}
    for (cover, depth), readout in patchwork.items():
        assert set(readout) == set(references)
        assert all(set(panels) == set(triples) for panels in readout.values())
        np.testing.assert_allclose(rms_panels(readout[0, False], references[0, False]), 0., atol=1e-12)
        summary[f"l{cover}_k{depth}"] = {
            "trajectory_rms": [rms_panels(readout[t, False], references[t, False]) for t in range(21)],
            "probe_rms": {str(t): rms_panels(readout[t, True], references[t, True]) for t in PROBE_STEPS},
            "final_min_eig": min(float(np.linalg.eigvalsh(p)[0]) for p in readout[20, False].values()),
        }
    results = {"patchwork": summary, "bond_probes": {}}
    output.write_text(json.dumps(results, indent=2) + "\n")
    for label, (step, incoming, weights) in snapshots.items():
        print(f"Fitting {label}", flush=True)
        results["bond_probes"][label] = compare_bond(
            incoming, weights, zz, references[step, True], patchwork[6, 3][step, True],
        )
        output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("patchwork", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(load_patchwork(args.patchwork), args.checkpoint, args.output)
