"""Quimb gate-by-gate controls for the 4x4 periodic quench."""

import argparse
import csv
import sys

import numpy as np
from quimb.tensor.belief_propagation import D2BP

from audit import (
    RX,
    lattice,
    dense,
    groups,
    phase,
    readout,
    metrics,
    rotate,
    check_graph,
)


def solve(bp):
    info = {}
    opts = dict(tol=1e-10, tol_rolling_diff=0.0, info=info)
    bp.run(max_iterations=200, diis=True, damping=0.0, **opts)
    retried = not info["converged"]
    if retried:
        bp.run(max_iterations=600, diis=False, damping=0.5, **opts)
    return info["iterations"] + 200 * retried, retried, info["max_mdiff"]


def run(method, write, reverse=False):
    sites, edges, p, _, y = lattice(4, True)
    exact, _, _ = dense(sites, edges, y)
    prev = exact
    torus = set.union(*groups(True))
    zz = phase(torus)
    gates = [
        (divmod(int(a), 4), divmod(int(b), 4)) for group in groups(True) for a, b in sorted(group)
    ]
    if reverse:
        gates.reverse()
    g = np.diag(np.exp(0.25j * np.array([1, -1, -1, 1])))
    gauges = {}
    for i in range(1, 7):
        exact = rotate(zz * rotate(exact))
        target = rotate(zz * rotate(prev))
        for s in sites:
            p.gate_(RX, s, contract=True)
        iterations = retries = failed = 0
        worst = 0.0
        if method != "su":
            bp = D2BP(
                p,
                update="parallel",
                diis=True,
                optimize="greedy",
                local_convergence=False,
                inplace=True,
            )
        for j, pair in enumerate(gates):
            opts = dict(max_bond=min(4, 2**i), cutoff=0.0, renorm=False)
            if method == "su":
                p.gate_simple_(g, pair, gauges, **opts)
            else:
                if j == 0 or (i > 2 and method == "gate"):
                    n, retry, residual = solve(bp)
                    iterations += n
                    retries += retry
                    failed += int(residual > 1e-10)
                    worst = max(worst, residual)
                bp.gate_(g, pair, **opts)
        for s in sites:
            p.gate_(RX, s, contract=True)
        check_graph(p, torus)
        out = p.copy()
        if method == "su":
            assert len(gauges) == 32
            out.gauge_simple_insert(gauges)
        v = readout(out, "greedy")
        result = metrics(v, exact, prev, target, True)
        if i <= 2:
            assert abs(1 - result["fidelity"]) < 1e-10, result
        write(
            dict(
                method=method,
                reverse=reverse,
                period=i,
                iterations=iterations,
                retries=retries,
                failed=failed,
                residual=worst,
                **result,
            )
        )
        sys.stdout.flush()
        prev = v


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("methods", choices=["gate", "period", "su"], nargs="+")
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    fields = (
        "method reverse period iterations retries failed residual fidelity step_fidelity "
        "norm_ratio relative_squared_error translation_fidelity mz2 exact_mz2"
    )
    writer = csv.DictWriter(sys.stdout, fieldnames=fields.split())
    writer.writeheader()
    for method in args.methods:
        run(method, writer.writerow, reverse=args.reverse)
