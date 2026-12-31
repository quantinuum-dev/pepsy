"""Matched all-site Z benchmark on a 3 by 2 open Ising ladder. See ccs_ladder.jl."""

import argparse
import csv
import resource
from statistics import median
import sys
from time import perf_counter

import numpy as np
import quimb.tensor as qtn

from pepsy.bp import compute_local_expectation_open_loop_series
from pepsy.operators import ClusterLattice, rxx, rz
from pepsy.optimizers import CoherentCoreSimulator


EDGES = ((0, 1), (2, 3), (4, 5), (0, 2), (1, 3), (2, 4), (3, 5))
FIELD, COUPLING = 0.37, -0.43
Z = np.diag([1.0, -1.0])


def dense(steps):
    """Independent bit-index reference in the computational basis."""
    x = np.arange(64)
    signs = 1 - 2 * ((x[:, None] >> np.arange(6)) & 1)
    phases = np.exp(-0.5j * FIELD * signs.sum(axis=1))
    state = np.eye(1, 64, dtype=complex).ravel()
    c, s = np.cos(COUPLING / 2), -1j * np.sin(COUPLING / 2)
    for _ in range(steps):
        state *= phases
        for a, b in EDGES:
            state = c * state + s * state[x ^ (1 << a) ^ (1 << b)]
    return abs(state) ** 2 @ signs


def ccs(steps, width):
    gates = [("rz", FIELD, i) for i in range(6)]
    gates += [("rxx", COUPLING, i, j) for i, j in EDGES]
    model = CoherentCoreSimulator(
        np.tile([1.0, 0.0], (6, 1)),
        gates,
        lattice=ClusterLattice.square(3, 2),
        core_size=width,
    )
    return model.run(steps=steps).z


def loops(steps, degree, bond=2):
    """PEPS gate splits followed by BP with an excited-edge cutoff."""
    coords = [divmod(i, 2) for i in range(6)]
    state = qtn.PEPS.product_state({c: np.array([1.0, 0.0], complex) for c in coords})
    for _ in range(steps):
        for c in coords:
            state.gate_(rz(FIELD), c, contract=True)
        for i, j in EDGES:
            state.gate_(
                rxx(COUPLING), (coords[i], coords[j]), contract="split", max_bond=bond, cutoff=1e-14
            )
    terms = {(c,): Z for c in coords}
    values = compute_local_expectation_open_loop_series(
        state,
        terms,
        gloops=degree,
        tol=1e-11,
        return_all=True,
        optimize="greedy",
    )
    return np.array([values[k].real for k in terms])


def _columns():
    # Factor each horizontal XX into a sum of two products. Each rung
    # thus has four virtual labels on the ket and four on the bra.
    x = np.array([[0, 1], [1, 0]])
    factors = (np.eye(2) * np.sqrt(np.cos(COUPLING / 2)), x * np.sqrt(-1j * np.sin(COUPLING / 2)))
    link = np.array([np.kron(a, b) for a in factors for b in factors])
    local = np.asarray(rxx(COUPLING)).reshape(4, 4) @ np.kron(rz(FIELD), rz(FIELD))

    def fold(u):
        # Axes are incoming and outgoing time, left and right space.
        return np.einsum("lroi,LRpj->ijoplLrR", u, u.conj()).reshape(
            16, 16, u.shape[0] ** 2, u.shape[1] ** 2
        )

    edge = fold((link @ local)[None, ...])[:, :, 0]
    middle = fold(link[:, None] @ link[None, :] @ local)
    return edge, middle


def _boundary(edge, final, steps, rank):
    # The open physical leg of the temporal MPS is a pair of horizontal
    # labels at one time step. Only its time bonds are truncated.
    tensors = [edge[0], *([edge] * (steps - 2)), np.einsum("ijl,j->il", edge, final)]
    mps = qtn.MatrixProductState(tensors, shape="lrp")
    mps.compress(max_bond=rank, cutoff=0)
    mps.permute_arrays("lrp")
    arrays = list(mps.arrays)
    arrays[0] = arrays[0][None, :, :]
    arrays[-1] = arrays[-1][:, None, :]
    return arrays


def temporal(steps, rank):
    """Contract the folded circuit along space with two temporal boundary MPSs."""
    edge, middle = _columns()
    trace = np.eye(4).ravel()
    observables = [np.kron(Z, np.eye(2)).ravel(), np.kron(np.eye(2), Z).ravel()]
    identity = _boundary(edge, trace, steps, rank)

    def contract(left, final, right):
        env = np.zeros((1, 16, 1), complex)
        env[0, 0, 0] = 1
        for a, b in zip(left, right, strict=True):
            env = np.einsum("aib,acl,ijlr,bdr->cjd", env, a, middle, b, optimize="greedy")
        return env.ravel() @ final

    norm = contract(identity, trace, identity)
    if abs(norm) < 1e-12:
        raise FloatingPointError("Vanishing temporal contraction norm.")
    result = []
    for column in range(3):
        for observable in observables:
            if column == 1:
                value = contract(identity, observable, identity)
            else:
                measured = _boundary(edge, observable, steps, rank)
                value = (
                    contract(measured, trace, identity)
                    if column == 0
                    else contract(identity, trace, measured)
                )
            result.append((value / norm).real)
    return np.array(result)


METHODS = dict(
    dense=dense,
    ccs4=lambda t: ccs(t, 4),
    ccs6=lambda t: ccs(t, 6),
    temporal4=lambda t: temporal(t, 4),
    temporal16=lambda t: temporal(t, 16),
    bp=lambda t: loops(t, 0),
    loop4=lambda t: loops(t, 4),
    loop7=lambda t: loops(t, 7),
)


def score(paths, steps):
    expected = dense(steps)
    seen = set()
    for path in paths:
        with open(path, newline="") as file:
            for name, count, seconds, rss, *values in csv.reader(file):
                data = np.array(values, float)
                if (
                    name in seen
                    or int(count) != steps
                    or data.shape != (6,)
                    or not np.isfinite(data).all()
                ):
                    raise ValueError(
                        "Expected unique methods with six finite Z values at this depth."
                    )
                seen.add(name)
                delta = data - expected
                yield (
                    name,
                    steps,
                    np.sqrt(np.mean(delta**2)),
                    abs(delta).max(),
                    float(seconds),
                    int(rss) / 2**20,
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=4)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--method", choices=METHODS)
    mode.add_argument("--score", nargs="+")
    args = parser.parse_args()
    if args.steps < 2:
        parser.error("Use at least two time steps.")
    writer = csv.writer(sys.stdout)
    if args.score:
        writer.writerow(("method", "steps", "rmse", "max_error", "median_s", "peak_rss_mib"))
        writer.writerows(score(args.score, args.steps))
    else:
        run = METHODS[args.method]
        z = run(args.steps)
        times = []
        for _ in range(3):
            start = perf_counter()
            run(args.steps)
            times.append(perf_counter() - start)
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        writer.writerow(
            (
                args.method,
                args.steps,
                median(times),
                peak * (1 if sys.platform == "darwin" else 1024),
                *z,
            )
        )


if __name__ == "__main__":
    main()
