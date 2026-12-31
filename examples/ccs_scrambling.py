"""Compare stochastic cores with dense physical-frame six-qubit scrambling echoes."""

import argparse
import csv
import sys

import numpy as np

from pepsy.optimizers import OtocCoreSimulator


def circuit(seed, cycles=6):
    rng = np.random.default_rng(seed)
    edges = (((0, 1), (2, 3), (4, 5)), ((0, 2), (1, 3)), ((2, 4), (3, 5)))
    gates = []
    for layer in range(cycles):
        for i in range(6):
            half = rng.choice([1, 2, 3]) * np.pi / 8
            phase = np.exp(1j * rng.uniform(-np.pi, np.pi))
            axis = np.array([[0, phase.conjugate()], [phase, 0]])
            gates.append((np.cos(half) * np.eye(2) - 1j * np.sin(half) * axis, (i,)))
        for bond in edges[layer % 3]:
            mat = np.diag([1, 1j, 1j, np.exp(-0.35j)])
            gates.append((mat[[0, 2, 1, 3]], bond))
    return gates


def exact(gates):
    """Build the full unitary in hardware order, keeping every SWAP."""
    u = np.eye(64, dtype=complex)
    for op, sites in gates:
        columns = u.reshape((2,) * 6 + (64,))
        leading = tuple(range(len(sites)))
        view = np.moveaxis(columns, sites, leading)
        result = op @ view.reshape(len(op), -1)
        u = np.moveaxis(result.reshape(view.shape), leading, sites).reshape(64, 64)
    # Probe Z on site 0 and butterfly X on site 5.
    bm = (u.conj().T @ u[np.arange(64) ^ 1]) * np.repeat([1, -1], 32)
    square = bm @ bm
    return square[0, 0].real, (square @ square)[0, 0].real


def study(seeds, histories, pairs):
    for seed in range(seeds):
        gates = circuit(seed)
        reference = exact(gates)
        for width in (3, 4, 5, 6):
            sim = OtocCoreSimulator(6, gates, core_size=width, probe=0, butterfly=5)
            count = 1 if width == 6 else histories
            out = sim.run(
                histories=count,
                seed=seed,
                pauli_pairs=pairs,
                cut=len(gates) // 2 if pairs else None,
            )
            if width == 6:
                np.testing.assert_allclose([out["c2"], out["c4"]], reference, atol=1e-12, rtol=0)
            yield dict(
                seed=seed,
                width=width,
                histories=count,
                pairs_per_history=pairs,
                c2=out["c2"],
                c4=out["c4"],
                c2_exact=reference[0],
                c4_exact=reference[1],
                c4_diag=out.get("c4_diag"),
                c4_off=out.get("c4_off"),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--histories", type=int, default=16)
    parser.add_argument("--pairs", type=int, default=8)
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("Use at least one seed.")
    writer = None
    for row in study(**vars(args)):
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=row)
            writer.writeheader()
        writer.writerow(row)


if __name__ == "__main__":
    main()
