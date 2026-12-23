"""Matched 2D/3D scalar benchmarks. Run as a standalone process."""
from time import perf_counter

import autoray as ar
import numpy as np
import quimb.tensor as qtn
from bp_basis import TOL, solve
from grid_cases import write
from matched_mps import boundary_mps
from sparse_paths import SparsePathPlan

from pepsy.boundary import PatchContract
from pepsy.bp import LoopSeriesCache, loop_series_expand


def timed(fn, *args, **kwargs):
    start = perf_counter()
    x = fn(*args, **kwargs)
    return x, 1000 * (perf_counter() - start)


def random_template(shape, d):
    make = qtn.TN2D_from_fill_fn if len(shape) == 2 else qtn.TN3D_from_fill_fn
    return make(np.ones, *shape, d)


def draw(template, seed):
    rng = np.random.default_rng(seed)
    t = template.copy()
    for site in t.tensors:
        site.modify(data=rng.random(site.shape))
    return t


def loop(t, b, degree, cache):
    res = loop_series_expand(t, degree, norm="1norm", messages=b.messages, run_bp=False,
                             cache=cache, tol=TOL, optimize="greedy")
    assert not res.skipped_terms and res.terms
    return float(res.estimate), len(res.terms)


def setup(t):
    order = tuple(next(iter(t.tag_map[t.site_tag(*pos)])) for pos in sorted(t.gen_site_coos()))
    return (PatchContract([(i,) for i in order], boundary="exact"),
            {k: SparsePathPlan(t, k=k, order=order, max_window=7) for k in (64, 256, 1024)})


def trial(t, reference, plans, caches):
    z, ms = reference
    row = {"exact": float(z), "exact_ms": ms}
    b, setup_ms = timed(solve, t)
    val, ms = timed(b.contract)
    row.update(bp_setup_ms=setup_ms, bp_ms=setup_ms+ms, bp_err=float(val/z-1),
               bp_iterations=b.iterations)
    for degree, cache in caches.items():
        (value, count), ms = timed(loop, t, b, degree, cache)
        tag = f"loop{degree}"
        row.update({tag+"_terms": count, tag+"_ms": setup_ms+ms, tag+"_err": value/z-1})
    for chi in (2, 4, 8, 16, 32, 64):
        value, ms = timed(boundary_mps, t, plans[256], chi)
        tag = f"mps{chi}"
        row.update({tag+"_ms": ms, tag+"_err": value/z-1})
    for k, plan in plans.items():
        tag = f"k{k}"
        (value, stats), ms = timed(plan.contract, t, messages=b.messages,
                                   return_report=True, incremental=True)
        row.update({tag+"_ms": setup_ms+ms, tag+"_err": value/z-1,
                    tag+"_sweep_ms": ms, tag+"_unresolved": sum(r.unresolved for r in stats),
                    tag+"_reused": sum(r.reused for r in stats),
                    tag+"_projected": sum(r.projected for r in stats)})
        if k == 256:
            (full, baseline), old_ms = timed(plan.contract, t, messages=b.messages, return_report=True)
            diff = abs((full - value) / z)
            row.update(full_sweep_ms=old_ms, width=max(r.width for r in stats),
                       full_cores=sum(r.width for r in stats), local_change=diff,
                       full_unresolved=sum(r.unresolved for r in baseline))
            if not (row["full_unresolved"] or row["k256_unresolved"]):
                assert diff < 1.e-10, diff
    return row


def benchmark():
    # Force the lazy vector contraction once before Quimb caches eager expressions.
    _ = ar.get_namespace("autoray.lazy").tensordot
    qtn.Tensor(np.ones((3,)*3), inds=tuple("abc")).vector_reduce("b", np.ones(3))
    cases = [
        ("random_8x8_D2", random_template((8, 8), 2), True),
        ("random_4x4x4_D2", random_template((4, 4, 4), 2), True),
        ("random_3x3x3_D3", random_template((3, 3, 3), 3), True),
        ("ising_8x8_b044", qtn.TN2D_classical_ising_partition_function(8, 8, beta=.44), False),
        ("ising_4x4x4_b022", qtn.TN3D_classical_ising_partition_function(4, 4, 4, beta=.22), False),
    ]
    rows = []
    for name, template, random in cases:
        # Ising constructors may reuse a lazy expression from the dispatch above.
        for tensor in template.tensors:
            if not isinstance(tensor.data, np.ndarray):
                tensor.modify(data=tensor.data.compute())
        print("warming", name, flush=True)
        (exact, plans), plan_ms = timed(setup, template)
        caches = {d: LoopSeriesCache() for d in (4, 6)}
        warm = draw(template, 899) if random else template.copy()
        pilot = trial(warm, timed(exact.contract, warm), plans, caches)
        print("first loop calls", pilot["loop4_ms"], pilot["loop6_ms"], flush=True)
        for i in range(5 if random else 3):
            t = draw(template, 900+i) if random else template.copy()
            before = [a.copy() for a in t.arrays]
            record = trial(t, timed(exact.contract, t), plans, caches)
            rows.append({"case": name, "seed": 900+i if random else "", "repeat": i,
                         "plan_ms": plan_ms, "first_loop4_ms": pilot["loop4_ms"],
                         "first_loop6_ms": pilot["loop6_ms"], **record})
            for a, ref in zip(t.arrays, before, strict=True):
                np.testing.assert_array_equal(a, ref)
            print(name, i, "K256",record["k256_err"],"delta",record["local_change"],flush=True)
        write("matched_3d.csv", rows)
    summarize(rows)


def summarize(rows, filename="matched_3d_summary.csv"):
    summary = []
    for name in dict.fromkeys(r["case"] for r in rows):
        group = [r for r in rows if r["case"] == name]
        for method in ("exact", "bp", "loop4", "loop6", "mps2", "mps4", "mps8", "mps16", "mps32", "mps64",
                       "k64", "k256", "k1024"):
            err = np.array([float(r.get(method+"_err", 0.)) for r in group])
            summary.append({"case": name, "method": method, "repeats": len(group),
                            "relative_rmse": np.mean(err**2)**.5,
                            "median_ms": np.median([float(r[method+"_ms"]) for r in group])})
    write(filename, summary)


if __name__ == "__main__":
    benchmark()
