"""Independent K and chi sweeps with paired exact references. Run standalone."""
import gc
import tracemalloc
from collections import defaultdict
from functools import partial
from math import fsum, log10

import autoray as ar
import numpy as np
import quimb.tensor as qtn
from bp_basis import gauges, solve, weighted_sum
from grid_cases import networks, order_for, write
from matched_3d import draw, loop, random_template, timed
from matched_mps import boundary_mps
from sparse_paths import SparsePathPlan, _kernel

from pepsy.bp import LoopSeriesCache

KS = (64, 256, 1024, 4096)
CHIS = (4, 8, 16, 32, 64)
BEAM = 4096


def merge_strings(outputs, values):
    """Combine signed contributions before measuring any importance."""
    labels, inverse = np.unique(outputs.ravel(), return_inverse=True)
    return labels, weighted_sum(inverse, values.ravel())


def select_strings(totals, scores, k):
    """Reserve the vacuum and break exact ties by increasing packed label."""
    scale = abs(totals[0])
    if not np.isfinite(scale) or scale == 0.:
        raise FloatingPointError("Invalid vacuum in complete-assignment baseline")
    ids = np.flatnonzero(totals[1:]) + 1
    if len(ids) >= k:
        ids = ids[np.argsort(-scores[ids], kind="stable")[:k-1]]
    return np.r_[0, ids], scale


def bp_strings(tn, plan, messages):
    """Retain complete BP-basis assignments, always reserving zero.

    Match the sparse MPS site order, frame and digit permutations. Expand
    only the stored assignments, then sum coincident outputs before top-K.
    """
    d = plan.d
    frames = gauges(tn, messages) if messages is not None else None
    keys, weights = np.array([0]), np.ones(1)
    scales = [float(tn.exponent)]
    peak = 1
    for m in plan.layout:
        if d**(m.before - m.old + m.new) > np.iinfo(np.int64).max:
            raise ValueError("Packed baseline requires int64 labels")
        block = _kernel(tn, m, frames)
        size = d**(m.before - m.left - m.old)
        left, right = divmod(keys, size)
        left, local = divmod(left, d**m.old)
        outputs = (left[:, None] * d**m.new + m.targets[local]) * size + right[:, None]
        values = weights[:, None] * block[m.sources[local]]
        labels, totals = merge_strings(outputs, values)
        assert labels[0] == 0
        ids, scale = select_strings(totals, abs(totals), plan.k)
        keys, weights = labels[ids], totals[ids] / scale
        scales.append(log10(scale))
        peak = max(peak, len(keys))
    return weights[0].item() * 10.**fsum(scales), {"retained": peak}


def sparse(tn, plan, messages):
    value, trace = plan.contract(tn, messages=messages, incremental=True, return_report=True,
                                 basis="original" if messages is None else "bp")
    assert all(r.retained <= plan.k and r.pending <= plan.beam for r in trace)
    assert all(plan.chi is None or r.peak_states <= plan.chi for r in trace)
    return value, {
        "retained": max(r.retained for r in trace),
        "states": max(r.peak_states for r in trace),
        "transitions": max(r.transitions for r in trace),
        "chi_dropped": sum(r.chi_dropped for r in trace),
        "chi_cuts": sum(r.chi_cuts for r in trace),
        "unresolved": sum(r.unresolved for r in trace),
    }


def dense(tn, plan, chi):
    trace = []
    value = boundary_mps(tn, plan, chi, trace=trace)
    return value, {"states": max(x[0] for x in trace),
                   "transitions": max(x[1] for x in trace)}


def evaluate(tn, name, plan, chi, cache, bp):
    if name == "sparse":
        return sparse(tn, plan, bp.messages)
    if name == "strings":
        return bp_strings(tn, plan, bp.messages)
    if name == "mps":
        return dense(tn, plan, chi)
    if name == "bp":
        return float(bp.contract()), {}
    if name in ("loop4", "loop6"):
        value, count = loop(tn, bp, int(name[-1]), cache[name])
        return value, {"terms": count}
    raise ValueError(name)


def peak_mib(call, tn, needs_bp, expected):
    # Separate from timing and include the solve in all BP-dependent runs.
    gc.collect()
    tracemalloc.start()
    try:
        value, _ = call(solve(tn) if needs_bp else None)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    np.testing.assert_allclose(value, expected, rtol=1.e-11, atol=0.)
    return peak / 2**20


def study(case, samples, order, axis):
    def plan(k, chi=None):
        return SparsePathPlan(samples[0][1], k=k, chi=chi, beam=BEAM, order=order,
                              axis=axis, max_window=7)

    plans = {(k, c): plan(k, c) for k in KS for c in (*CHIS, None)}
    caches = {name: LoopSeriesCache() for name in ("loop4", "loop6")}
    jobs = [("bp", None, None), ("loop4", None, None), ("loop6", None, None)]
    jobs.extend(("strings", k, None) for k in KS)
    jobs.extend(("mps", None, c) for c in CHIS)
    jobs.extend(("sparse", k, c) for k, c in plans)
    rows = []
    rng = np.random.default_rng(344)
    # Warm the dispatch paths and loop geometry. None of this is timed.
    warm = samples[0][1]
    b = solve(warm)
    for method in ("bp", "loop4", "loop6", "strings", "mps", "sparse"):
        evaluate(warm, method, plans[64, 4], 4, caches, b)
    for i, (seed, t) in enumerate(samples):
        z, exact_ms = timed(t.contract, all, optimize="greedy")
        bp, setup_ms = timed(solve, t)
        rng.shuffle(jobs)
        for name, k, chi in jobs:
            p = plans[k, chi] if name == "sparse" else plans[k or 64, None]
            call = partial(evaluate, t, name, p, chi, caches)
            (v, counts), ms = timed(call, bp)
            assert np.isfinite(v)
            if name == "sparse" and chi is None and case == "6x6" and k == 4096:
                assert abs(v/z-1) < 1.e-11
            rows.append({
                "case": case, "seed": seed, "method": name, "k": k, "chi": chi,
                "beam": BEAM if name == "sparse" else None, "exact": float(z),
                "exact_ms": exact_ms, "value": v, "err": v/z - 1.,
                "bp_ms": setup_ms if name != "mps" else 0., "sweep_ms": ms,
                "total_ms": ms + (setup_ms if name != "mps" else 0.), "peak_mib": None,
                **{s: counts.get(s) for s in
                   ("retained", "states", "transitions", "chi_dropped", "chi_cuts",
                    "unresolved", "terms")},
            })
        print(case, seed, "done", flush=True)
    # Profile one fixed input for every method, after all timed repeats.
    t = samples[0][1]
    for r in rows[:len(jobs)]:
        name, k, chi = r["method"], r["k"], r["chi"]
        p = plans[k, chi] if name == "sparse" else plans[k or 64, None]
        call = partial(evaluate, t, name, p, chi, caches)
        r["peak_mib"] = peak_mib(call, t, name != "mps", r["value"])
    return rows


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["case"], r["method"], r["k"], r["chi"]].append(r)
    result = []
    for (case, name, k, chi), group in sorted(groups.items(), key=lambda item: (
            *item[0][:2], item[0][2] or 0, item[0][3] or 99999)):
        errors = np.asarray([r["err"] for r in group])
        summary = {"case": case, "method": name, "k": k, "chi": chi,
                   "samples": len(group), "rmse_pct": np.sqrt(np.mean(errors**2))*100,
                   "max_err_pct": 100*max(abs(errors)), "peak_mib": group[0]["peak_mib"]}
        for field in ("total_ms", "sweep_ms", "retained", "states", "transitions",
                      "chi_dropped", "chi_cuts", "unresolved", "terms"):
            data = [r[field] for r in group if r[field] is not None]
            summary[field] = np.median(data) if field.endswith("_ms") else max(data, default=None)
        result.append(summary)
    return result


def main():
    # As in matched_3d, initialize lazy reduction dispatch before BP.
    _ = ar.get_namespace("autoray.lazy").tensordot
    qtn.Tensor(np.ones((3,)*3), inds=tuple("abc")).vector_reduce("b", np.ones(3))
    rows = study("6x6", list(enumerate(networks())), order_for(6), "spatial")
    write("k_chi.csv", rows)
    write("k_chi_summary.csv", summarize(rows))
    cube = random_template((3, 3, 3), 3)
    samples = [(s, draw(cube, s)) for s in range(900, 905)]
    rows.extend(study("3x3x3", samples, tuple(cube.tensor_map), "auto"))
    write("k_chi.csv", rows)
    write("k_chi_summary.csv", summarize(rows))
    print(len(rows), "paired runs,", sum(r["unresolved"] or 0 for r in rows),
          "unresolved steps")


if __name__ == "__main__":
    main()
