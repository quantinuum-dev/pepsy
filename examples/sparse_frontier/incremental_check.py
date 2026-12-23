"""Check incremental projection against dense enumeration and full sweeps."""

import numpy as np
from bp_basis import gauges, solve
from dense_reference import layout, prepare, run
from grid_cases import cases, make, networks, order_for, write
from matched_3d import timed
from sparse_paths import SparsePathPlan


def replay():
    first = next(networks())
    order = order_for(6)
    cuts = layout(first, order)
    plans = {
        k: SparsePathPlan(first, k=k, order=order, axis="spatial")
        for k in (64, 256, 1024, 2187)
    }
    rows = []
    for t, seed, family, budgets in cases():
        z = float(t.contract(all, optimize="greedy"))
        b = solve(t)
        ref = prepare(t, order, gauges(t, b.messages))
        for k in budgets:
            prev = run(ref, cuts, k) / z - 1.
            v, report = plans[k].contract(
                t, messages=b.messages, return_report=True, incremental=True
            )
            diff = abs(v / z - 1.0 - prev)
            uncertain = sum(r.unresolved for r in report)
            if not uncertain:
                assert diff < 1.0e-11, (family, seed, k, diff)
            rows.append(
                {
                    "seed": seed,
                    "family": family,
                    "k": k,
                    "relative_error": v / z - 1.0,
                    "enumerated_error": prev,
                    "change": diff,
                    "unresolved": uncertain,
                }
            )
    print(
        "6x6",
        len(rows),
        "max change",
        max(r["change"] for r in rows),
        "unresolved",
        sum(bool(r["unresolved"]) for r in rows),
    )
    write("incremental_replay.csv", rows)


def long_cuts():
    order = order_for(24)
    plan = SparsePathPlan(make((24, 24), 911), k=256, order=order)
    rows = []
    for i, seed in enumerate([911, 912, 913, 914]):
        t = make((24, 24), seed)
        b, bp_ms = timed(solve, t)
        pair = {}
        for local in (bool(i % 2), not bool(i % 2)):
            pair[local] = timed(
                plan.contract,
                t,
                messages=b.messages,
                return_report=True,
                incremental=local,
            )
        (ref, full), ms_full = pair[False]
        (v, trace), ms_local = pair[True]
        change = abs(v / ref - 1.0)
        assert change < 1.0e-11 and not any(r.unresolved for r in full + trace)
        if i:
            row = {
                "seed": seed,
                "k": 256,
                "full": ref,
                "incremental": v,
                "change": change,
                "full_ms": ms_full,
                "incremental_ms": ms_local,
                "bp_ms": bp_ms,
                "width": max(r.width for r in trace),
                "full_cores": sum(r.width for r in full),
                "projected": sum(r.projected for r in trace),
                "reused": sum(r.reused for r in trace),
                "unresolved": sum(r.unresolved for r in trace),
            }
            rows.append(row)
            print(row)
    write("incremental_check.csv", rows)
    print(
        "medians",
        {
            key: np.median([r[key] for r in rows])
            for key in ("full_ms", "incremental_ms", "bp_ms", "projected", "reused")
        },
    )


if __name__ == "__main__":
    long_cuts()
    replay()
