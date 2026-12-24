"""Compare scalar contractions on positive flat grids and fused PEPS norms."""
import json
from collections import defaultdict
from itertools import product
from pathlib import Path

import autoray as ar
import numpy as np
import quimb.tensor as qtn
from bp_basis import solve
from grid_cases import order_for, write
from k_chi import bp_strings, dense, sparse
from matched_3d import loop, timed
from sparse_paths import SparsePathPlan

from pepsy.bp import LoopSeriesCache

KS = (16, 64, 256, 1024, 4096)
CHIS = (1, 2, 4, 8, 16, 32, 64, 81)
DEGREES = (4, 6, 7, 8)
BEAM = 8192
SAMPLES = 12


def sample(template, seed, family):
    """Copy the topology so index names stay fixed for loop geometry reuse."""
    if family not in ("uniform", "lognormal", "complex_uniform", "gaussian"):
        raise ValueError("Unknown input distribution")
    t = template.copy()
    rng = np.random.default_rng(seed)
    ket = []
    for j, site in enumerate(t.tensors):
        n = site.ndim
        norm = site.shape[0] == 9
        shape = (3,)*n + ((2,) if norm else ())
        if family in ("complex_uniform", "gaussian"):
            draw = rng.random if family == "complex_uniform" else rng.standard_normal
            data = (draw(shape) + 1j * draw(shape)) / np.sqrt(2)
        else:
            data = rng.random(shape) if family == "uniform" else rng.lognormal(0., 1.25, shape)
        if norm:
            ket.append(qtn.Tensor(data, inds=(*site.inds, f"p{j}")))
            # Pair ket and bra virtual legs before fusing each dimension 3 x 3.
            axes = np.arange(2*n).reshape(2, n).T.ravel()
            data = np.tensordot(data, data.conj(), axes=(-1, -1)).transpose(axes).reshape(site.shape)
        site.modify(data=data)
    return t, qtn.TensorNetwork(ket) if ket else None


def norm_check(ket, exact):
    """Validate fusion independently against all 2**16 amplitudes."""
    data = ket.contract(all, optimize="greedy").data
    if isinstance(data, ar.lazy.LazyArray):
        data = data.compute()
    diff = abs(np.vdot(data, data) / exact - 1.)
    assert abs(diff) < 1.e-11
    return diff


def make_jobs(template):
    flat = template.num_tensors == 36
    order = order_for(6) if flat else tuple(template.tensor_map)
    opts = dict(order=order, axis="spatial" if flat else 1, beam=BEAM, max_window=4)
    jobs = {("bp", 0, 0, 0, 0): None}
    for degree in DEGREES:
        jobs["loops", degree, 0, 0, 0] = None
    for k, chi in zip(KS, (4, 8, 16, 32, 64), strict=True):
        jobs["strings", 0, k, 0, 0] = SparsePathPlan(template, k=k, **opts)
        jobs["sparse", 0, k, chi, 2*chi] = SparsePathPlan(
            template, k=k, chi=chi, b=2*chi, **opts)
    # Isolate the simultaneous state and row caps at fixed K.
    for k in (256, 1024):
        jobs["wide", 0, k, 81, 729] = SparsePathPlan(template, k=k, chi=81, b=729, **opts)
    for chi in CHIS:
        jobs["mps", 0, 0, chi, 0] = jobs["strings", 0, KS[0], 0, 0]
    return jobs


def evaluate(spec, plan, t, bp, cache):
    method, degree, k, chi, b = spec
    if method == "bp":
        return float(bp.contract()), {}
    if method == "loops":
        value, count = loop(t, bp, degree, cache)
        return value, {"terms": count}
    if method == "mps":
        return dense(t, plan, chi)
    if method == "strings":
        return bp_strings(t, plan, bp.messages)
    value, info = sparse(t, plan, bp.messages)
    assert info["transitions"] <= (7 if plan.d == 3 else 5) * chi * b
    assert info["retained"] <= k
    return value, info


def study(side):
    flat = side == 6
    template = qtn.TN2D_from_fill_fn(np.ones, side, side, 3 if flat else 9)
    grid = "flat" if flat else "norm"
    plans, plan_ms = timed(make_jobs, template)
    cache = LoopSeriesCache()
    warm, _ = sample(template, 3107, "uniform")
    warm.contract(all, optimize="greedy")
    bp = solve(warm)
    setup = []
    for degree in DEGREES:
        terms, ms = timed(cache.terms_for, warm, degree)
        setup.append(dict(grid=grid, degree=degree, terms=len(terms), enumeration_ms=ms,
                          all_plans_ms=plan_ms))
    for spec, plan in plans.items():
        evaluate(spec, plan, warm, bp, cache)
    jobs = list(plans)
    rng = np.random.default_rng(104)
    rows = []
    for seed, family in product(range(SAMPLES), ("uniform", "lognormal")):
        t, ket = sample(template, seed, family)
        exact, exact_ms = timed(t.contract, all, optimize="greedy")
        exact = float(exact)
        check = norm_check(ket, exact) if ket is not None else None
        bp, bp_ms = timed(solve, t)
        rng.shuffle(jobs)
        for spec in jobs:
            method, degree, k, chi, b = spec
            (v, info), sweep_ms = timed(evaluate, spec, plans[spec], t, bp, cache)
            err = float(v / exact - 1.)
            assert np.isfinite(err)
            if ((method == "mps" and chi == 81)
                    or (flat and k == 4096 and method in ("sparse", "strings"))):
                assert abs(err) < 1.e-11, (grid, seed, family, spec, err)
            solve_ms = bp_ms if method != "mps" else 0.
            rows.append(dict(grid=grid, family=family, seed=seed, method=method,
                             degree=degree, k=k, chi=chi, b=b, exact=exact,
                             exact_ms=exact_ms, norm_check=check, value=v, relative_error=err,
                             bp_steps=bp.iterations, bp_ms=solve_ms, sweep_ms=sweep_ms,
                             total_ms=solve_ms+sweep_ms,
                             **{key: info.get(key) for key in (
                                 "terms", "retained", "states", "transitions", "unresolved")}))
        print(grid, seed, family, bp.iterations, "BP steps", flush=True)
    return rows, setup


def summarize(rows):
    keys = ("grid", "family", "method", "degree", "k", "chi", "b")
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[key] for key in keys)].append(r)
    out = []
    for spec, group in sorted(groups.items()):
        err = np.abs([r["relative_error"] for r in group])
        ms = [r["total_ms"] for r in group]
        row = dict(zip(keys, spec, strict=True))
        row.update(samples=len(group), rmse_pct=100*np.sqrt(np.mean(err**2)),
                   median_pct=100*np.median(err), worst_pct=100*max(err),
                   total_ms=np.median(ms), p90_ms=np.percentile(ms, 90),
                   exact_ms=np.median([r["exact_ms"] for r in group]),
                   unresolved=sum(r["unresolved"] or 0 for r in group))
        out.append(row)
    return out


def report(summary):
    """Embed measured results in the offline comparison page."""
    page = Path(__file__).with_name("positive_template.html").read_text()
    payload = json.dumps(summary, allow_nan=False).replace("<", r"\u003c")
    return page.replace('type="application/json">[]', 'type="application/json">' + payload)


def warm_loop_dispatch():
    """Initialize lazy reduction before eager BP caches a NumPy expression."""
    _ = ar.get_namespace("autoray.lazy").tensordot
    qtn.Tensor(np.ones((3,)*3), inds=tuple("abc")).vector_reduce("b", np.ones(3))


def main():
    warm_loop_dispatch()
    rows, setups = [], []
    for side in (6, 4):
        results, setup = study(side)
        rows.extend(results)
        setups.extend(setup)
        write("positive.csv", rows)
        write("positive_summary.csv", summarize(rows))
        write("positive_setup.csv", setups)
    output = Path(__file__).with_name("results") / "positive.html"
    output.write_text(report(summarize(rows)))
    print(len(rows), "evaluations,", sum(r["unresolved"] or 0 for r in rows),
          "unresolved steps")


if __name__ == "__main__":
    main()
