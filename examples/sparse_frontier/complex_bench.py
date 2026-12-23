"""Complex scalar and PEPS norm comparisons, preserving phase through pruning."""
import warnings
from itertools import combinations, product
from pathlib import Path

import numpy as np
import quimb.tensor as qtn
from bp_basis import TOL, gauges
from grid_cases import write
from k_chi import bp_strings, dense, sparse
from matched_3d import timed
from positive_bench import DEGREES, SAMPLES, make_jobs, norm_check, report, sample, summarize

from pepsy.bp import LoopSeriesCache, one_norm_bp


def fixed_point(t):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Belief propagation did not converge.*",
                                category=UserWarning)
        return one_norm_bp(t, method="d1bp", max_iterations=1000, diis=False,
                           tol=TOL, tol_abs=TOL)


def rotated(t, messages):
    """Normalize each site by its complex vacuum. Return the BP product too."""
    frames = gauges(t, messages)
    sites = {}
    z = 10.**t.exponent
    for tid, tensor in t.tensor_map.items():
        data = tensor.data
        for ix in tensor.inds:
            data = np.tensordot(data, frames[ix, tid], axes=(0, 0))
        vacuum = data.flat[0]
        sites[tid] = data / vacuum
        z *= vacuum
    return z, sites


def loop_sum(t, messages, degree, cache):
    """Explicit P + Q expansion by total number of excited edges, through eight."""
    if not 4 <= degree <= 8:
        raise ValueError("Only cutoffs 4 through 8 on open square grids are supported")
    base, sites = rotated(t, messages)
    terms = cache.terms_for(t, degree)
    plaquettes = []
    total = 1.
    for term in terms:
        labels = {ix: j for j, ix in enumerate(term.edges)}
        args = []
        for tid in sorted(term.tids):
            inds = t.tensor_map[tid].inds
            select = tuple(slice(1, None) if ix in labels else 0 for ix in inds)
            args.extend((sites[tid][select], [labels[ix] for ix in inds if ix in labels]))
        value = np.einsum(*args, [], optimize="greedy")
        total += value
        if term.degree == 4:
            plaquettes.append((term.tids, value))
    count = len(terms)
    # Through degree eight, the only disconnected graphs are two disjoint
    # squares. Squares touching at a vertex already occur as connected terms.
    if degree == 8:
        for (a, x), (b, y) in combinations(plaquettes, 2):
            if a.isdisjoint(b):
                total += x*y
                count += 1
    return base*total, {"terms": count}


def evaluate(spec, plan, t, bp, cache, original):
    method, degree, _, chi, _ = spec
    if method == "bp":
        return bp.contract(), {}
    if method == "loops":
        return loop_sum(t, bp.messages, degree, cache)
    if method == "mps":
        return dense(t, plan, chi)
    if method == "strings":
        return bp_strings(t, plan, None if original else bp.messages)
    if not original:
        return sparse(t, plan, bp.messages)
    value, trace = plan.contract(t, basis="original", pivot=True, return_report=True)
    return value, {"unresolved": sum(r.unresolved for r in trace)}


def study(side):
    flat = side == 6
    template = qtn.TN2D_from_fill_fn(np.ones, side, side, 3 if flat else 9)
    grid = "flat" if flat else "norm"
    plans = make_jobs(template)
    cache = LoopSeriesCache()
    warm, _ = sample(template, 3107, "complex_uniform")
    warm.contract(all, optimize="greedy")
    bp = fixed_point(warm)
    assert bp.converged
    setup = []
    for degree in DEGREES:
        terms, ms = timed(cache.terms_for, warm, degree)
        setup.append(dict(grid=grid, degree=degree, connected=len(terms), enumeration_ms=ms))
    for spec, plan in plans.items():
        evaluate(spec, plan, warm, bp, cache, False)
    if flat:
        raw, _ = sample(template, 3107, "gaussian")
        for spec, plan in plans.items():
            if spec[0] in ("strings", "sparse"):
                evaluate(spec, plan, raw, None, cache, True)
    jobs = list(plans)
    rng = np.random.default_rng(104)
    rows, attempts = [], []
    for seed, family in product(range(SAMPLES), ("complex_uniform", "gaussian")):
        t, ket = sample(template, seed, family)
        z, exact_ms = timed(t.contract, all, optimize="greedy")
        check = norm_check(ket, z) if ket is not None else None
        if ket is not None:
            assert z.real > 0 and abs(z.imag/z.real) < 1.e-11
        bp, bp_ms = timed(fixed_point, t)
        attempts.append(dict(grid=grid, family=family, seed=seed, converged=bp.converged,
                             iterations=bp.iterations, ms=bp_ms))
        # Use a single policy over the entire centered flat ensemble. Its
        # K and sparse timings are independent of the failed BP attempts.
        original = flat and family == "gaussian"
        if bp.converged:
            base, _ = rotated(t, bp.messages)
            assert abs(base/bp.contract()-1.) < 1.e-9
        rng.shuffle(jobs)
        for spec in jobs:
            method, degree, k, chi, b = spec
            needs_bp = method in ("bp", "loops") or (not original and method != "mps")
            if needs_bp and not bp.converged:
                continue
            (v, info), ms = timed(evaluate, spec, plans[spec], t, bp, cache, original)
            err = abs(v / z - 1.)
            assert np.isfinite(err)
            if (method == "mps" and chi == 81) or (flat and k == 4096):
                assert err < 1.e-9, (family, seed, spec, err)
            rows.append(dict(grid=grid, family=family, seed=seed, method=method,
                             degree=degree, k=k, chi=chi, b=b, exact_real=z.real,
                             exact_imag=z.imag, exact_ms=exact_ms, norm_check=check,
                             real=v.real, imag=v.imag, relative_error=err,
                             imag_relative=abs(v.imag)/abs(z), uses_bp=needs_bp,
                             bp_ms=bp_ms if needs_bp else 0., sweep_ms=ms,
                             total_ms=ms+(bp_ms if needs_bp else 0.),
                             terms=info.get("terms"), unresolved=info.get("unresolved")))
        print(grid, seed, family, bp.converged, bp.iterations, flush=True)
    return rows, attempts, setup


def main():
    warnings.simplefilter("error", np.exceptions.ComplexWarning)
    rows, attempts, setup = [], [], []
    for side in (6, 4):
        data, solves, init = study(side)
        rows.extend(data)
        attempts.extend(solves)
        setup.extend(init)
        write("complex.csv", rows)
        write("complex_bp.csv", attempts)
        write("complex_setup.csv", setup)
        write("complex_summary.csv", summarize(rows))
    output = Path(__file__).with_name("results") / "complex.html"
    output.write_text(report(summarize(rows)))
    print(len(rows), "evaluations,", sum(r["unresolved"] or 0 for r in rows),
          "unresolved steps")


if __name__ == "__main__":
    main()
