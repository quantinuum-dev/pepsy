"""Compare PEPO replay against exact Ising pair densities on an open square."""

import argparse
from collections import Counter
import json
from time import perf_counter
import warnings

import numpy as np
import quimb.tensor as qtn
from scipy.linalg import expm

from pepsy.operators import PauliPEPO
from pepsy.optimizers import PepoOptimizer
from pepo_dmt_ising_4x5 import pepo_density, vector_density, vector_gate


def _cone_density(edge, gates, steps):
    # Each ZZ layer commutes internally, so one step expands the backward
    # light cone by at most one edge. Evolve its induced subgraph exactly.
    sites = sorted(
        {
            site
            for _, where in gates
            for site in where
            if min(abs(site[0] - x) + abs(site[1] - y) for x, y in edge) <= steps
        }
    )
    index = {site: (0, i) for i, site in enumerate(sites)}
    shape = (1, len(sites))
    psi = np.full(2 ** len(sites), 2.0 ** (-len(sites) / 2), dtype=complex)
    for gate, where in gates:
        if all(s in index for s in where):
            psi = vector_gate(psi, gate, tuple(index[s] for s in where), shape)
    return vector_density(psi, tuple(index[s] for s in edge), shape)


def compare(
    steps=2,
    chi=8,
    alpha=0.6,
    iterations=3,
    truncation="optimized",
    max_weighted_norm_ratio=None,
    protection="pair",
    max_weighted_error_ratio=None,
    bp_schedule="global",
    size=4,
    by_entropy=False,
    loop_correction=None,
    loop_radius=0,
    loop_su=False,
    trace_environment="bp",
    boundary_chi=None,
):
    """Apply Strang steps for H = -sum ZZ - 0.7 sum X, starting from all plus."""
    if steps < 1 or size not in (4, 6) or (size == 6 and steps > 2):
        raise ValueError(
            "Use positive steps on 4x4 or one to two steps on 6x6 for exact references"
        )
    if (loop_su or loop_radius) and not loop_correction:
        raise ValueError("loop_su and loop_radius require loop_correction")
    shape = (size, size)
    dt = 0.25
    x = np.array([[0.0, 1.0], [1.0, 0.0]])
    z = np.diag([1.0, -1.0])
    field = expm(0.5j * dt * 0.7 * x)
    zz = expm(1j * dt * np.kron(z, z))
    local = ((np.eye(2) + x) / 2).astype(complex)
    state = qtn.PEPO_product_operator([[local] * size for _ in range(size)])
    edges = [tuple(sorted(bond)) for bond in state.gen_bond_coos()]
    layer = [(field, (s,)) for s in state.gen_site_coos()]
    gates = (layer + [(zz, edge) for edge in edges] + layer) * steps
    if size == 4:
        psi = np.full(2**16, 2.0**-8, dtype=complex)
        for gate, sites in gates:
            psi = vector_gate(psi, gate, sites, shape)
        targets = [vector_density(psi, edge, shape) for edge in edges]
    else:
        targets = [_cone_density(edge, gates, steps) for edge in edges]
    if by_entropy:
        # The statevector is pure. Group symmetry-equivalent bonds by
        # the reference pair's Renyi-2 entropy with the rest of the grid.
        entropy = np.round(-np.log2(np.sum(np.abs(targets) ** 2, axis=(1, 2))), 9)
    results = {}
    for label, mode, env in (
        ("simple-update", "simple-update", "su"),
        ("weighted-su", "weighted-svd", "su"),
        ("weighted-bp", "weighted-svd", "bp"),
        ("su", "protected-svd", "su"),
        ("bp", "protected-svd", "bp"),
    ):
        if mode == "simple-update":
            opt = PepoOptimizer(state, gates, mode=mode, chi=chi)
        else:
            use_loop = env == "bp" or loop_su
            use_bp = env == "bp" or (mode == "protected-svd" and trace_environment == "bp")
            opt = PepoOptimizer(
                PauliPEPO.from_pepo(state),
                gates,
                mode=mode,
                chi=chi,
                environment=env,
                pauli_weight=alpha,
                bp_iterations=iterations,
                bp_schedule=bp_schedule if use_bp else "global",
                loop_correction=loop_correction if use_loop else None,
                loop_radius=loop_radius if use_loop else 0,
                trace_environment=trace_environment if mode == "protected-svd" else None,
                boundary_chi=boundary_chi if mode == "protected-svd" else None,
                protection=protection if mode == "protected-svd" else None,
                truncation=truncation if mode == "protected-svd" else None,
                max_weighted_error_ratio=max_weighted_error_ratio
                if mode == "protected-svd"
                else None,
                max_weighted_norm_ratio=max_weighted_norm_ratio
                if mode == "protected-svd"
                else None,
            )
        # Report every exhausted budget below instead of a warning per edge.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Belief propagation did not converge")
            try:
                start = perf_counter()
                output = opt.run()
                elapsed = perf_counter() - start
            except (FloatingPointError, np.linalg.LinAlgError, ValueError, RuntimeError) as exc:
                # An infeasible pair or over-budget patch affects this
                # trajectory only. Configuration errors above still raise.
                results[label] = dict(error=str(exc))
                continue
        if isinstance(output, PauliPEPO):
            output = output.to_pepo()
        panels = [pepo_density(output, edge) for edge in edges]
        traces = np.trace(panels, axis1=1, axis2=2)
        if (
            not np.isfinite(panels).all()
            or not np.isfinite(traces).all()
            or np.any(np.abs(traces) < 1e-14)
        ):
            results[label] = dict(error="Unresolved physical density")
            continue
        normalized = np.asarray(panels) / traces[:, None, None]
        errors = np.linalg.norm(normalized - targets, axis=(1, 2))
        adjoint = normalized.conj().swapaxes(1, 2)
        data = dict(
            replay_seconds=elapsed,
            max_bond=output.max_bond(),
            rms_pair_error=float(np.sqrt(np.mean(errors**2))),
            max_trace_error=float(max(abs(traces - 1))),
            max_pair_hermiticity_error=float(
                np.linalg.norm(normalized - adjoint, axis=(1, 2)).max()
            ),
            min_hermitian_pair_eigenvalue=float(
                np.linalg.eigvalsh((normalized + adjoint) / 2).min()
            ),
        )
        if by_entropy:
            data["pairs_by_entropy"] = [
                dict(
                    renyi2_bits=float(value),
                    pairs=int(np.count_nonzero(entropy == value)),
                    rms_pair_error=float(np.sqrt(np.mean(errors[entropy == value] ** 2))),
                )
                for value in np.unique(entropy)
            ]
        reports = opt.get_step_records()
        if reports:
            if loop_correction and (env == "bp" or loop_su):
                measured = [r for r in reports if "loop_error" in r]
                data.update(
                    loop_correction=loop_correction,
                    loop_radius=loop_radius,
                    loop_evaluated=len(measured),
                    loop_refined=sum(r["loop_updates"] > 0 for r in measured),
                    loop_peak_log2=max((r["loop_peak_log2"] for r in measured), default=None),
                )
            for field in ("trace", "norm"):
                if f"{field}_checks" in reports[0]:
                    data[f"{field}_checks"] = sum(r[f"{field}_checks"] for r in reports)
                    data[f"{field}_local_solves"] = sum(
                        r[f"{field}_schedule"] == "local" for r in reports
                    )
            data.update(
                splits=len(reports),
                max_weighted_norm_ratio=max(r["weighted_norm_ratio"] for r in reports),
                norm_unconverged=sum(not r["norm_converged"] for r in reports)
                if env == "bp"
                else None,
            )
            if mode == "protected-svd":
                data.update(
                    max_protected_residual=max(
                        (
                            r["protected_residual"]
                            for r in reports
                            if r["protected_residual"] is not None
                        ),
                        default=None,
                    ),
                    trace_environment=trace_environment,
                    trace_unconverged=sum(not r["trace_converged"] for r in reports)
                    if trace_environment == "bp"
                    else None,
                )
                if trace_environment in ("exact", "boundary-mps"):
                    data.update(
                        boundary_chi=boundary_chi,
                        boundary_hits=sum(r.get("boundary_hits", 0) for r in reports),
                        trace_peak_log2=max(r["trace_peak_log2"] for r in reports),
                    )
                if protection == "adaptive":
                    data.update(
                        protection_counts=dict(Counter(r["effective_protection"] for r in reports)),
                        max_pair_residual=max(r["pair_residual"] for r in reports),
                        max_frozen_trace_error=max(r["trace_error"] for r in reports),
                    )
        results[label] = data
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--size",
        type=int,
        choices=(4, 6),
        default=4,
        help="For 6 use --chi 4 and at most two steps",
    )
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument(
        "--by-entropy", action="store_true", help="Group errors by exact pair entropy"
    )
    parser.add_argument("--chi", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=0.6)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--truncation", default="optimized")
    parser.add_argument("--max-weighted-norm-ratio", type=float)
    parser.add_argument("--max-weighted-error-ratio", type=float)
    parser.add_argument("--protection", choices=("pair", "trace", "adaptive"), default="pair")
    parser.add_argument("--bp-schedule", choices=("global", "local"), default="global")
    parser.add_argument("--loop-correction", choices=("plaquette", "full"))
    parser.add_argument("--loop-radius", type=int, default=0)
    parser.add_argument("--loop-su", action="store_true", help="Also refine both SU variants")
    parser.add_argument(
        "--trace-environment", choices=("bp", "su", "exact", "boundary-mps"), default="bp"
    )
    parser.add_argument("--boundary-chi", type=int)
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2))
