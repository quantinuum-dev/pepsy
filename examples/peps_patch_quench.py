"""Benchmark simultaneous PEPO compression on the uniform Ising quench.

Example: python examples/peps_patch_quench.py --d 6 --warm-start --correction
The default 4x4 open system compares every period to the dense circuit.
Periodic D=6 dense readout can require tens of GB. Use --profile for timings.
"""

import argparse
import csv
from itertools import product
import sys

import cotengra as ctg
import numpy as np
import quimb.tensor as qtn

from pepsy.optimizers import PepsOptimizer


def lattice(n, periodic):
    sites = tuple(product(range(n), repeat=2))
    edges = [
        (a, ((a[0] + dx) % n, (a[1] + dy) % n))
        for a in sites
        for dx, dy in ((1, 0), (0, 1))
        if periodic or (a[0] + dx < n and a[1] + dy < n)
    ]
    # H = 2 sum X - sum ZZ, dt = 1/4. RX(.5), RZZ(-.5), RX(.5).
    y = np.array([np.cos(np.pi / 36), np.sin(np.pi / 36)], dtype=complex)
    r = np.eye(2) * np.cos(0.25) - 1j * np.array([[0.0, 1.0], [1.0, 0.0]]) * np.sin(
        0.25
    )
    f = np.array([[1, 1], [1, -1]]) * np.sqrt(
        np.array([np.cos(0.25), 1j * np.sin(0.25)])
    )
    ps, op = [], []
    for i in range(n):
        ps.append([])
        op.append([])
        for j in range(n):
            z = sum(periodic or ok for ok in (i + 1 < n, j + 1 < n, i > 0, j > 0))
            ps[i].append(y.reshape((1,) * z + (2,)))
            # The diagonal Ising factor multiplies each incident virtual edge.
            g = sum(
                np.multiply.outer(factors(f[s], z), np.outer(r[:, s], r[s]))
                for s in range(2)
            )
            op[i].append(g)
    state = qtn.PEPS(ps, shape="urdlp")
    operator = qtn.PEPO(op, shape="urdlbk", cyclic=periodic)
    assert len(state.inner_inds()) == len(operator.inner_inds()) == len(edges)
    return sites, edges, state, operator, y


def factors(v, k):
    a = v
    for _ in range(k - 1):
        a = np.multiply.outer(a, v)
    return a


def dense(sites, edges, y):
    n = len(sites)
    codes = np.arange(2**n, dtype=np.int64)
    z = 1.0 - 2 * ((codes[:, None] >> np.arange(n - 1, -1, -1)) & 1)
    zz = sum(z[:, sites.index(a)] * z[:, sites.index(b)] for a, b in edges)
    phase = np.exp(0.25j * zz)
    mz = z.mean(axis=1)

    def rx(vec):
        for i in range(n):
            a = vec.reshape(-1, 2, 2**i)
            vec = (np.cos(0.25) * a - 1j * np.sin(0.25) * a[:, ::-1]).reshape(-1)
        return vec

    def step(vec):
        return rx(phase * rx(vec))

    def observe(v):
        v = v / np.linalg.norm(v)
        prob = abs(v) ** 2
        return prob @ (mz**2)

    return factors(y, n).ravel(), step, observe


def vector(p, sites):
    inds = tuple(p.site_ind(*s) for s in sites)
    opt = (
        "greedy"
        if p.is_cyclic_x()
        else ctg.RandomGreedyOptimizer(max_repeats=128, parallel=False, seed=42)
    )
    v = p.contract(output_inds=inds, optimize=opt).data.reshape(-1)
    return v / np.linalg.norm(v)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=4)
    parser.add_argument("--d", type=int, default=6)
    parser.add_argument("--periods", type=int, default=6)
    parser.add_argument("--pbc", action="store_true")
    parser.add_argument("--warm-start", action="store_true")
    parser.add_argument("--correction", action="store_true")
    parser.add_argument("--retry-iterations", type=int, default=200)
    parser.add_argument("--profile", action="store_true", help="Skip dense readout")
    parser.add_argument("--final-only", action="store_true", help="Only measure the last state")
    cover = parser.add_mutually_exclusive_group()
    cover.add_argument("--ell", type=int)
    cover.add_argument("--window", nargs=2, type=int, action="append")
    args = parser.parse_args()
    if args.size < (3 if args.pbc else 2) or min(args.d, args.periods) < 1:
        parser.error("Use a positive cap and length, and at least 3 sites per periodic axis or 2 per open axis")
    if not args.profile and args.size > 4:
        parser.error("Use --profile on larger systems to avoid exponential dense readout")
    sites, edges, state, operator, y = lattice(args.size, args.pbc)
    if not args.profile:
        ref, step, observe = dense(sites, edges, y)
    fit = PepsOptimizer(state, chi=args.d, contraction_opt="greedy")
    ell = args.ell
    if args.window is None and ell is None:
        ell = 2
    for i in range(1, args.periods + 1):
        out = fit.run_patch(
            operator, max_region_size=ell, window_shape=args.window,
            bp_options=dict(tol=1e-10, max_iterations=200, diis=True, update="parallel"),
            retry_iterations=args.retry_iterations, warm_start=args.warm_start, correction=args.correction,
            bp_convergence="warn", timing=True,
        )
        timing = fit.get_timing()
        record = fit.last_result
        bp = record["boundary_info"] or {}
        second = (record["correction"] or {}).get("boundary_info", {})
        row = dict(
            step=i, D=out.max_bond(), cuts=record["compressed_bonds"],
            update_s=timing["total_seconds"], env_s=timing["seconds"].get("patch_environments", 0),
            bp_s=timing["seconds"].get("patch_boundary", 0), iterations=bp.get("iterations", 0),
            warm=bp.get("warm_started"), retry=bp.get("retried"), residual=bp.get("max_mdiff"),
            correction_iterations=second.get("iterations"), correction_residual=second.get("max_mdiff"),
            fidelity=None, mz2=None, exact_mz2=None,
        )
        if not args.profile:
            ref = step(ref)
            if not args.final_only or i == args.periods:
                v = vector(out, sites)
                row.update(fidelity=abs(np.vdot(ref, v))**2 / np.vdot(ref, ref).real,
                           mz2=observe(v), exact_mz2=observe(ref))
        if i == 1:
            writer = csv.DictWriter(sys.stdout, fieldnames=row)
            writer.writeheader()
        writer.writerow(row)
        sys.stdout.flush()


if __name__ == "__main__":
    main()
