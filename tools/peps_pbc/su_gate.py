"""Sequential 4x4 quench. Keep SU gauges and refit only the current pair."""

import argparse
from contextlib import nullcontext
import csv
from pathlib import Path
from time import perf_counter
import numpy as np
import cotengra as ctg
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
from pepsy.boundary import PatchContract
from pepsy.bp import (
    prepare_reduced_bond_pair,
    solve_reduced_als,
    ReducedEnvironmentUpdateProblem,
)
from pepsy.bp.reduced_update import _local_svd_reduced_state

ZZ = np.diag(np.exp(0.25j * np.array([1, -1, -1, 1])))
EDGES = set.union(*groups(True))
PAIRS = [(divmod(int(a), 4), divmod(int(b), 4)) for group in groups(True) for a, b in sorted(group)]
SHAPES = {"square": (2, 2), "mixed": ((2, 3), (3, 2)), "bands": ((2, 4), (4, 2))}


def cover(core, name):
    opt = ctg.ReusableRandomGreedyOptimizer(
        max_repeats=12 if name == "bands" else 8, parallel=False, seed=42
    )
    return PatchContract.from_sliding_windows(
        core, SHAPES[name], periodic=True, boundary="su", optimize=opt
    )


def su_seed(pair, target):
    # QR of each fixed exterior with the missing sqrt(lambda) inserted.
    # Its triangular part takes reduced coefficients into the SU norm.
    def weight(q, ind):
        q = q.copy()
        for ix in q.inds:
            if ix != ind:
                q.multiply_index_diagonal_(ix, np.sqrt(pair.su_gauges[ix].real))
        mat = np.moveaxis(q.data, q.inds.index(ind), -1).reshape(-1, q.ind_size(ind))
        return np.linalg.qr(mat, mode="r")

    a = weight(pair.q_left, pair.reduced_left_ind)
    b = weight(pair.q_right, pair.reduced_right_ind)
    t = np.einsum("Aa,aijb,Bb->AijB", a, target, b, optimize=True)
    u, s, vh = np.linalg.svd(t.reshape(2 * len(a), -1), full_matrices=False)
    left = (u[:, :4] * np.sqrt(s[:4])).reshape(len(a), -1)
    right = (np.sqrt(s[:4])[:, None] * vh[:4]).reshape(-1, len(b)).T
    return (
        np.linalg.solve(a, left).reshape(-1, 2, 4),
        np.linalg.solve(b, right).T.reshape(4, 2, -1),
    )


def inner(e, x, y):
    return np.einsum("abAB,aijb,AijB->", e, x, y.conj(), optimize=True)


def target_pair(core, gauges, where):
    pair = prepare_reduced_bond_pair(core, gauges, where=where, run_bp=False)
    target = np.einsum("ijpq,apqb->aijb", ZZ.reshape(2, 2, 2, 2), pair.theta_array())
    return pair, target, su_seed(pair, target)


def reconstruct(core, pair, sol):
    return _local_svd_reduced_state(core, pair, sol, inplace=False, materialize_physical=False)[:2]


def fit(pair, target, seed, e, sweeps):
    obj = ReducedEnvironmentUpdateProblem(pair, e, target)
    sol = solve_reduced_als(
        obj,
        max_bond=4,
        max_iterations=sweeps,
        solver="normal",
        tol=0.0,
        initial_factors=seed,
    )
    start = np.einsum("aik,kjb->aijb", *seed)
    before = inner(e, start - target, start - target).real
    after = inner(e, sol.theta() - target, sol.theta() - target).real
    np.testing.assert_allclose(
        [sol.costs[0], sol.costs[-1]], [before, after], rtol=1e-7, atol=1e-11
    )
    assert after <= before + 1e-10, (before, after)
    return sol, before, after


def apply_gate(core, gauges, where, plan, sweeps):
    pair, target, seed = target_pair(core, gauges, where)
    env, diag = plan.contract_open(pair, return_report=True, psd_project=True)
    e = env.data
    m = e.reshape(64, 64)
    assert np.linalg.norm(m - m.conj().T) < 1e-11 * np.linalg.norm(m)
    assert np.linalg.eigvalsh(m)[0] > -1e-11 * np.linalg.norm(m)
    sol, before, after = fit(pair, target, seed, e, sweeps)
    p, w = reconstruct(core, pair, sol)
    return (
        p,
        w,
        dict(
            raw_min=diag.raw_min_eigenvalue,
            clipped=diag.clipped_eigenvalues,
            before=before,
            after=after,
        ),
    )


def evaluate(p, gauges):
    out = p.copy()
    out.gauge_simple_insert(gauges)
    return readout(out, "greedy")


def log_row(file, row):
    w = csv.DictWriter(file, fieldnames=list(row), lineterminator="\n")
    if file.tell() == 0:
        w.writeheader()
    w.writerow(row)
    file.flush()


def run(name, sweeps, output, touching=False, refresh=False):
    sites, edges, p, _, y = lattice(4, True)
    exact, _, _ = dense(sites, edges, y)
    prev = exact
    zz = phase(EDGES)
    gauges = {}
    plan = cover(p, name) if name != "su" else None
    if touching:
        per_gate = {}
        for where in PAIRS:
            pins = set(p.ind_map[p.bond(*where)])
            windows = [r for r in plan.patches if pins <= r]
            assert len(windows) == {"square": 2, "mixed": 7, "bands": 3}[name]
            per_gate[where] = PatchContract(windows, boundary="su", optimize=plan.optimize)
        name += "_touching"
    if refresh:
        name += "_refresh"
    with (
        open(output / f"{name}_{sweeps}.csv", "w") as periods,
        (
            open(output / f"{name}_{sweeps}_gates.csv", "w") if plan is not None else nullcontext()
        ) as gates,
    ):
        for i in range(1, 7):
            clock = perf_counter()
            exact = rotate(zz * rotate(exact))
            target = rotate(zz * rotate(prev))
            for k in sites:
                p.gate_(RX, k, contract=True)
            for j, where in enumerate(PAIRS):
                if refresh and i > 2 and j % 8 == 0:
                    p.gauge_all_simple_(
                        gauges=gauges, max_iterations=5, tol=0.0, sweep_order="fixed"
                    )
                if i < 3 or plan is None:
                    p.gate_simple_(
                        ZZ,
                        where,
                        gauges,
                        max_bond=min(4, 2**i),
                        cutoff=0.0,
                        renorm=False,
                    )
                else:
                    chosen = per_gate[where] if touching else plan
                    p, gauges, row = apply_gate(p, gauges, where, chosen, sweeps)
                    log_row(gates, dict(period=i, gate=j, **row))
            for k in sites:
                p.gate_(RX, k, contract=True)
            check_graph(p, EDGES)
            assert len(gauges) == 32
            v = evaluate(p, gauges)
            row = metrics(v, exact, prev, target, True)
            if i <= 2:
                assert abs(1 - row["fidelity"]) < 1e-11
            log_row(
                periods,
                dict(
                    method=name,
                    period=i,
                    sweeps=sweeps if plan is not None else 0,
                    **row,
                ),
            )
            print(
                name,
                i,
                row["fidelity"],
                row["step_fidelity"],
                row["mz2"],
                perf_counter() - clock,
                flush=True,
            )
            prev = v


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("methods", nargs="+", choices=[*SHAPES, "su"])
    parser.add_argument("--sweeps", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path("."))
    parser.add_argument(
        "--touching",
        action="store_true",
        help="Use only windows containing both endpoints.",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Run five SU gauge sweeps before each matching.",
    )
    args = parser.parse_args()
    if args.touching and "su" in args.methods:
        parser.error("--touching selects patch windows and requires a window shape")
    for name in args.methods:
        run(name, args.sweeps, args.output, args.touching, args.refresh)
