"""Track all connected three-site densities during a 4×4 open Ising quench.

The CSV reports raw and trace-normalized errors against a statevector.
Both PEPO trajectories retain their physical scale during the evolution.
Use --resume with the same output path to continue from the numeric checkpoint.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import quimb.tensor as qtn
from scipy.linalg import expm

from pepsy.operators import gate_simple, renorm_gauge, square_lattice_dmt_regions
from pepsy.optimizers import PepoOptimizer
from pepo_dmt_ising_4x4_su import SHAPE, absorb_gauges, regauge_pair, weight_active_pair
from pepo_dmt_ising_4x5 import pepo_density, vector_density, vector_gate


def protected_gate(state, gauges, gate, pair, region, chi, tolerance):
    """Fit one hard region in SU coordinates and retain the explicit bond gauges."""
    weighted = weight_active_pair(state, gauges, pair)
    optimizer = PepoOptimizer(
        weighted, [(gate, pair)], chi=chi, mode="dmt", regions=[region],
        dmt_tolerance=tolerance, dmt_max_nfev=40, dmt_max_map_elements=4_194_304,
        dmt_refine_method="als", dmt_refine_sweeps=1,
    )
    try:
        fitted = optimizer.run()
    except ValueError as exc:
        if not str(exc).startswith("PEPO DMT could not satisfy constraints"):
            raise
        return None, None, exc
    output, output_gauges = regauge_pair(state, gauges, fitted, pair)
    renorm_gauge(output, output_gauges, pair, smudge=0.)
    return output, output_gauges, optimizer.get_step_records()[0]["max_density_residual"]


def regional_errors(state, gauges, targets):
    physical = absorb_gauges(state, gauges)
    panels = [pepo_density(physical, region) for region in targets]
    trace = np.trace(panels[0])
    errors = np.array([np.linalg.norm(panel - target)
                       for panel, target in zip(panels, targets.values())])
    normalized_rms = float("nan")
    if abs(trace) > np.finfo(float).eps:
        normalized = [np.linalg.norm(panel / trace - target)**2
                      for panel, target in zip(panels, targets.values())]
        normalized_rms = float(np.sqrt(np.mean(normalized)))
    return {
        "max_rdm_error": float(errors.max()),
        "rms_rdm_error": float(np.sqrt(np.mean(errors**2))),
        "normalized_rms_rdm_error": normalized_rms,
        "trace_error": float(abs(trace - 1.)),
    }


def site_indices(state, site, neighbors):
    return tuple(state.bond(site, other) for other in neighbors[site]) + (
        state.upper_ind(*site), state.lower_ind(*site),
    )


def save_period(path, row, vector, states, sites, edges, neighbors, regions_seen, chi, tolerance):
    arrays = {
        "row": json.dumps(row), "vector": vector, "regions_seen": regions_seen,
        "chi": chi, "tolerance": tolerance,
    }
    for name, state, gauges in states:
        arrays[f"{name}_exponent"] = state.exponent
        for i, site in enumerate(sites):
            tensor = state[site]
            canonical = site_indices(state, site, neighbors)
            arrays[f"{name}_site_{i}"] = tensor.data
            arrays[f"{name}_order_{i}"] = [canonical.index(index) for index in tensor.inds]
        for i, edge in enumerate(edges):
            bond = state.bond(*edge)
            if bond in gauges:
                arrays[f"{name}_weight_{i}"] = gauges[bond]
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez(stream, **arrays)
    temporary.replace(path)


def restore_network(stored, name, state, gauges, sites, edges, neighbors):
    state.exponent = float(stored[f"{name}_exponent"])
    for i, site in enumerate(sites):
        indices = site_indices(state, site, neighbors)
        order = stored.get(f"{name}_order_{i}", range(len(indices)))
        state[site].modify(data=stored[f"{name}_site_{i}"], inds=tuple(indices[j] for j in order))
    for i, edge in enumerate(edges):
        key = f"{name}_weight_{i}"
        if key in stored:
            gauges[state.bond(*edge)] = stored[key]


def run(output, steps, chi, tolerance, resume=False):
    lx, ly = SHAPE
    dt, field = .25, .7
    x = np.array([[0., 1.], [1., 0.]], dtype=complex)
    x_half = expm(.5j * dt * field * x)
    zz = expm(1j * dt * np.diag([1., -1., -1., 1.]))
    local = (np.eye(2) + x) / 2
    plain = qtn.PEPO_product_operator([[local] * ly for _ in range(lx)])
    sites = tuple(plain.gen_site_coos())
    edges = tuple(tuple(sorted(edge)) for edge in plain.gen_bond_coos())
    neighbors = {site: sorted(b if a == site else a for a, b in edges if site in (a, b))
                 for site in sites}
    regions = tuple(
        tuple(sites[i] for i in support)
        for support in square_lattice_dmt_regions(lx, ly, region_size=3, map_mode="row-major")
    )
    choices = {pair: tuple(region for region in regions if set(pair) <= set(region))
               for pair in edges}
    half_field = [(x_half, (site,)) for site in sites]
    schedule = half_field + [(zz, pair) for pair in edges] + half_field
    su = dict(max_bond=chi, cutoff=1e-12, cutoff_mode="rel", renorm=False,
              strip_exponent=True, smudge=0.)
    plain_gauges, protected_gauges = {}, {}
    protected = plain.copy()
    fitted_regions = set()
    vector = np.full(2 ** len(sites), 2 ** (-len(sites) / 2), dtype=complex)
    checkpoint = output.with_suffix(".npz")
    first_step = 0
    pending_row = None
    if resume:
        with np.load(checkpoint, allow_pickle=False) as stored:
            if int(stored["chi"]) != chi or float(stored["tolerance"]) != tolerance:
                raise ValueError("Resume with the checkpoint's bond cap and tolerance")
            row = json.loads(str(stored["row"]))
            first_step = row["step"] + 1
            vector = stored["vector"]
            fitted_regions = {region for region, seen in zip(regions, stored["regions_seen"]) if seen}
            restore_network(stored, "plain", plain, plain_gauges, sites, edges, neighbors)
            restore_network(stored, "protected", protected, protected_gauges, sites, edges, neighbors)
        if steps < first_step - 1:
            raise ValueError("The checkpoint has already passed the requested final step")
        with output.open(newline="") as stream:
            recorded = [int(r["step"]) for r in csv.DictReader(stream)]
        if recorded == list(range(first_step - 1)):
            pending_row = row
        elif recorded != list(range(first_step)):
            raise ValueError("The trajectory CSV and checkpoint disagree")

    fields = ("step", "time", "plain_max_rdm_error", "plain_rms_rdm_error", "plain_trace_error",
              "plain_normalized_rms_rdm_error",
              "protected_max_rdm_error", "protected_rms_rdm_error", "protected_trace_error",
              "protected_normalized_rms_rdm_error",
              "protected_updates", "su_fallback_updates", "max_constraint_residual",
              "unique_protected_regions")
    with output.open("a" if resume else "x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        if not resume:
            writer.writeheader()
            stream.flush()
        if pending_row is not None:
            writer.writerow(pending_row)
            stream.flush()
        for step in range(first_step, steps + 1):
            successful = fallback = 0
            max_residual = 0.
            if step:
                gate_simple(plain, schedule, gauges=plain_gauges, **su)
                for gate, where in schedule:
                    vector = vector_gate(vector, gate, where, SHAPE)
                if step == 1 and chi >= 4:
                    # Each ZZ gate acts on a fresh bond in the first period.
                    protected, protected_gauges = plain.copy(), dict(plain_gauges)
                else:
                    gate_simple(protected, half_field, gauges=protected_gauges, **su)
                    for index, pair in enumerate(edges):
                        available = choices[pair]
                        region = available[(step - 2 + index) % len(available)]
                        candidate, candidate_gauges, residual = protected_gate(
                            protected, protected_gauges, zz, pair, region, chi, tolerance,
                        )
                        if candidate is None:
                            gate_simple(protected, zz, pair, gauges=protected_gauges, **su)
                            fallback += 1
                            print(f"step={step} pair={pair} region={region}: {residual}",
                                  file=sys.stderr, flush=True)
                        else:
                            protected, protected_gauges = candidate, candidate_gauges
                            max_residual = max(max_residual, residual)
                            successful += 1
                            fitted_regions.add(region)
                    gate_simple(protected, half_field, gauges=protected_gauges, **su)

            targets = {region: vector_density(vector, region, SHAPE) for region in regions}
            plain_result = regional_errors(plain, plain_gauges, targets)
            protected_result = regional_errors(protected, protected_gauges, targets)
            row = {
                "step": step, "time": step * dt,
                **{f"plain_{name}": value for name, value in plain_result.items()},
                **{f"protected_{name}": value for name, value in protected_result.items()},
                "protected_updates": successful,
                "su_fallback_updates": fallback,
                "max_constraint_residual": max_residual,
                "unique_protected_regions": len(fitted_regions),
            }
            save_period(
                checkpoint, row, vector, (("plain", plain, plain_gauges),
                                          ("protected", protected, protected_gauges)),
                sites, edges, neighbors, [region in fitted_regions for region in regions],
                chi, tolerance,
            )
            writer.writerow(row)
            stream.flush()
            print(f"t={step * dt:.2f} plain RMS={plain_result['rms_rdm_error']:.4g} "
                  f"protected RMS={protected_result['rms_rdm_error']:.4g} "
                  f"fits={successful} SU fallbacks={fallback}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--chi", type=int, default=4)
    parser.add_argument("--tolerance", type=float, default=1e-7)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.steps < 1 or not 1 <= args.chi <= 4:
        parser.error("require steps >= 1 and 1 <= chi <= 4")
    if not 1e-14 < args.tolerance < 1.:
        parser.error("require 1e-14 < tolerance < 1")
    run(args.output, args.steps, args.chi, args.tolerance, args.resume)
