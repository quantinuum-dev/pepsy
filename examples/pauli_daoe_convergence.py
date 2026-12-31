"""Compare fixed, adaptive and extrapolated DAOE on mapped Ising rectangles.

Print one JSON record per step, bond cap and method. Run with one BLAS thread.
"""

import argparse
import json

import numpy as np
from scipy.linalg import expm

from pepsy.operators import PauliDampingMPO, square_lattice_dmt_regions
from pepsy.optimizers import PauliDMT, extrapolate_daoe

if __package__:
    from .pauli_daoe_2d import _initial, bench
else:
    from pauli_daoe_2d import _initial, bench


def _vector_model(sites, edges, field, dt):
    """Accumulate the commuting ZZ phase independently in the binary basis."""
    n = len(sites)
    index = {site: n - 1 - i for i, site in enumerate(sites)}
    bits = np.arange(2**n, dtype=np.int32)
    diagonal = np.zeros_like(bits)
    for a, b in edges:
        if a in index and b in index:
            diagonal += 1 - 2 * (((bits >> index[a]) ^ (bits >> index[b])) & 1)
    return dict(n=n, field_gate=field, zz_phase=np.exp(-1j * dt * diagonal))


def _cone_pair(pair, edges, vectors, field, dt, step):
    # In the adjoint circuit only ZZ gates incident to the current support
    # can spread it. They commute, so each period adds at most one shell.
    sites = set(pair)
    for _ in range(step):
        sites |= {i for edge in edges if sites.intersection(edge) for i in edge}
    sites = sorted(sites)
    model = _vector_model(sites, edges, field, dt)
    psi = bench.ref.product_vector([vectors[i] for i in sites])
    for _ in range(step):
        psi = bench.vector_step(psi, model)
    return bench.ref.vector_marginal(psi, tuple(sites.index(i) for i in pair), len(sites))


def _references(edges, vectors, field, dt, steps, pure_weight):
    n = len(vectors)
    if n <= 20:
        model = _vector_model(range(n), edges, field, dt)
        psi = bench.ref.product_vector(vectors)
    for step in range(1, steps + 1):
        if n <= 20:
            psi = bench.vector_step(psi, model)
            pairs = [bench.ref.vector_marginal(psi, pair, n) for pair in edges]
            kind = "statevector"
        elif step <= 2:
            pairs = [_cone_pair(pair, edges, vectors, field, dt, step) for pair in edges]
            kind = "light-cone"
        else:
            yield None, None
            continue
        yield kind, pure_weight * np.stack(pairs) + (1 - pure_weight) * np.eye(4) / 4


def _rms(a, b):
    return float(np.linalg.norm(a - b) / np.sqrt(len(a)))


def study(
    *,
    shape=(4, 5),
    steps=12,
    chis=(24, 32),
    gammas=(0.005, 0.01, 0.02),
    budget=0.05,
    max_weight=3,
    dt=0.2,
    alpha=0.5,
    check_regions=False,
):
    """Use a held-out zero run and fit only the fixed positive strengths."""
    if min(shape) < 2 or steps < 1 or not np.isfinite(dt) or dt <= 0:
        raise ValueError("Both sides must be at least two, with positive steps and dt")
    chis = tuple(chis)
    if len(chis) < 2 or any(a >= b for a, b in zip(chis, chis[1:])) or chis[0] < 1:
        raise ValueError("Choose at least two strictly increasing positive bond caps")
    gammas = tuple(sorted(gammas))
    if (
        len(gammas) < 3
        or len(set(gammas)) != len(gammas)
        or not all(np.isfinite(g) and g > 0 for g in gammas)
    ):
        raise ValueError("Use at least three distinct positive fixed strengths")
    if not 0 < budget <= 1 or not 0 <= max_weight < np.prod(shape):
        raise ValueError("Use a positive budget up to one and a nontrivial weight threshold")
    pure_weight = 0.6
    mapper, edges, vectors, rho = bench.small.grid_input(*shape, "snake-row-major", pure_weight)
    pairs = [tuple(sorted(edge)) for edge in edges]
    n = len(vectors)
    corners = square_lattice_dmt_regions(*shape, mapper=mapper, region_shape="L")
    field = expm(-0.5j * dt * (1.05 * bench.ref.X + 0.5 * bench.ref.Z))
    zz = expm(-1j * dt * np.kron(bench.ref.Z, bench.ref.Z))
    fields = [(field, (i,)) for i in range(n)]
    gates = fields + [(zz, edge) for edge in edges] + fields
    initial = _initial(dict(initial=rho), alpha)
    runs = {}
    for chi in chis:
        runs[chi] = []
        for gamma, limit in [(0.0, None), *((g, None) for g in gammas), (gammas[-1], budget)]:
            driver = PauliDMT(
                initial,
                gates,
                max_bond=chi,
                regions=corners,
                pauli_weight=alpha,
                check_regions=check_regions,
                cutoff=1.0e-12,
                max_refinement_sweeps=0,
            )
            runs[chi].append((driver, PauliDampingMPO(n, max_weight, gamma), limit))

    refs = _references(pairs, vectors, field, dt, steps, pure_weight)
    for step, (kind, reference) in enumerate(refs, 1):
        previous = {}
        for chi, group in runs.items():
            measurements = []
            for driver, damping, limit in group:
                state = driver.run(
                    daoe=damping, daoe_diagnostics=True, daoe_max_relative_change=limit
                )
                physical = state if alpha == 1 else driver.physical_state
                panels = bench.ref.Marginals(bench.ref.pauli_cores(physical))
                values = np.stack([panels.region(pair) for pair in pairs])
                method = (
                    "adaptive" if limit is not None else ("fixed" if damping.gamma else "undamped")
                )
                info = dict(
                    method=method,
                    gamma_cap=damping.gamma,
                    gamma=0.0,
                    budget=limit,
                    residual_budget=driver.summary.min_residual_rank_budget,
                )
                events = driver.get_daoe_reports()
                if events:
                    (event,) = events
                    info.update(
                        gamma=event["gamma"],
                        change=event["filter_relative_change"],
                        norm_before=event["norm_before"],
                        norm_filtered=event["norm_filtered"],
                        hs_norm=event["norm_after"],
                        recompression_ratio=event["recompression_norm_ratio"],
                    )
                else:
                    info["hs_norm"] = float(physical.norm())
                measurements.append((values, info))
            # Fit matrix entries before any norm or averaging. The two
            # endpoints (undamped and adaptive) are independent controls.
            fixed = np.stack([v for v, _ in measurements[1:-1]])
            fit = extrapolate_daoe(gammas, fixed)
            near = extrapolate_daoe(gammas[:-1], fixed[:-1])
            measurements.append(
                (
                    fit.estimate,
                    dict(
                        method="extrapolated",
                        gamma_cap=None,
                        gamma=None,
                        gammas=fit.gammas,
                        weights=fit.weights,
                        condition_number=fit.condition_number,
                        fit_rms=fit.fit_rms,
                        amplification=fit.amplification,
                        fit_window_delta=_rms(fit.estimate, near.estimate),
                    ),
                )
            )
            for values, info in measurements:
                key = info["method"], info["gamma_cap"]
                prior = previous.get(key)
                yield dict(
                    shape=list(shape),
                    step=step,
                    chi=chi,
                    alpha=alpha,
                    dt=dt,
                    max_weight=max_weight,
                    reference=kind,
                    pair_rms=_rms(values, reference) if reference is not None else None,
                    previous_chi=prior[0] if prior else None,
                    chi_delta=_rms(values, prior[1]) if prior else None,
                    undamped_delta=_rms(values, measurements[0][0]),
                    trace_error=float(max(abs(np.trace(values, axis1=1, axis2=2) - 1))),
                    **info,
                )
                previous[key] = chi, values


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", type=int, nargs=2, default=(4, 5))
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--chis", nargs="+", type=int, default=[24, 32])
    parser.add_argument("--gammas", nargs="+", type=float, default=[0.005, 0.01, 0.02])
    parser.add_argument("--budget", type=float, default=0.05)
    parser.add_argument("--max-weight", type=int, default=3)
    parser.add_argument("--dt", type=float, default=0.2)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--check-regions", action="store_true")
    for record in study(**vars(parser.parse_args())):
        print(json.dumps(record, allow_nan=False), flush=True)
