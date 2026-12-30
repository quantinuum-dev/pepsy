"""Test one complete period on identical, unmodified SU inputs."""

import csv
from su_gate import (
    PAIRS,
    RX,
    apply_gate,
    cover,
    evaluate,
    rotate,
    dense,
    lattice,
    log_row,
    metrics,
)
from su_ref import snapshots


def compare():
    states = snapshots([(5, 0), (6, 0)])
    s, edges, p, _, y = lattice(4, True)
    exact, step, _ = dense(s, edges, y)
    plans = {name: cover(p, name) for name in ["square", "mixed"]}
    with open("su_5.csv") as f:
        baseline = {int(r["period"]): r for r in csv.DictReader(f)}
    with open("replay.csv", "w") as f:
        for i in range(1, 7):
            exact = step(exact)
            if i < 5:
                continue
            # Each snapshot includes the first RX. Invert that layer to
            # compute the exact target from the same saved physical state.
            core, gauges, _ = states[i, 0]
            prev = rotate(evaluate(core, gauges).conj()).conj()
            target = step(prev)
            for name in ("su", "square", "mixed"):
                if name == "su":
                    row = {
                        key: float(baseline[i][key])
                        for key in ("fidelity", "step_fidelity", "mz2", "exact_mz2")
                    }
                else:
                    v, w = core.copy(), dict(gauges)
                    for where in PAIRS:
                        v, w, _ = apply_gate(v, w, where, plans[name], 5)
                    for site in s:
                        v.gate_(RX, site, contract=True)
                    measured = metrics(evaluate(v, w), exact, prev, target, True)
                    row = {
                        key: measured[key]
                        for key in ("fidelity", "step_fidelity", "mz2", "exact_mz2")
                    }
                assert 0 <= row["step_fidelity"] <= 1 + 1e-12
                print(i, name, row, flush=True)
                log_row(f, dict(period=i, method=name, **row))


if __name__ == "__main__":
    compare()
