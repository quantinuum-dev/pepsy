"""Seeded scrambling ladders with independent physical-frame statevector checks."""

import argparse
import csv
import sys
from time import perf_counter

import numpy as np

from pepsy.optimizers import OtocCoreSimulator


def ladder(size, cycles, seed):
    """Random single-spin rotations and phased iSWAPs on a two-leg ladder."""
    if size < 4 or size % 2 or cycles < 1:
        raise ValueError("Use an even size >= 4 and positive cycles.")
    rng = np.random.default_rng(seed)
    gates = []
    swap = np.diag([1, 1j, 1j, np.exp(-0.35j)])[[0, 2, 1, 3]]
    for layer in range(cycles):
        for i in range(size):
            angle = rng.choice([1, 2, 3]) * np.pi / 8
            phase = np.exp(1j * rng.uniform(-np.pi, np.pi))
            axis = np.array([[0, phase.conjugate()], [phase, 0]])
            gates.append((np.cos(angle) * np.eye(2) - 1j * np.sin(angle) * axis, (i,)))
        if layer % 3 == 0:
            gates.extend((swap, (i, i + 1)) for i in range(0, size, 2))
        else:
            first = 2 * (layer % 3 - 1)
            for i in range(first, size - 2, 4):
                gates.extend((swap, (j, j + 2)) for j in (i, i + 1))
    return gates


def physical_echo(size, gates):
    """Compute powers two and four of U† X_last U Z_first on |0>, keeping SWAPs."""
    if not 1 <= size <= 20:
        raise ValueError("Physical reference requires 1 to 20 spins.")
    state = np.zeros(1 << size, complex)
    state[0] = 1

    def apply(vector, matrix, sites):
        # Use bit masks in physical order, independent of the moving-label
        # transformation and the conditional core contraction.
        indices = np.arange(len(vector))
        mask = sum(1 << site for site in sites)
        base = indices[indices & mask == 0]
        offsets = [0]
        for site in sites:
            offsets = [x + (bit << site) for x in offsets for bit in (0, 1)]
        rows = np.array(offsets)[:, None] + base
        vector[rows] = matrix @ vector[rows]

    values = []
    for power in range(1, 5):
        state[1::2] *= -1
        for op, sites in gates:
            apply(state, op, sites)
        state = np.roll(state, len(state) // 2)
        for op, sites in reversed(gates):
            apply(state, op.conj().T, sites)
        if power % 2 == 0:
            values.append(state[0].real)
    return np.array(values)


def study(size, cycles, seed, widths, histories, repeats, batch_size, reference=True):
    if repeats < 2:
        raise ValueError("Use at least two independent Sobol scrambles.")
    gates = ladder(size, cycles, seed)
    target = physical_echo(size, gates) if reference else (None, None)
    if reference:
        full = OtocCoreSimulator(size, gates, probe=0, butterfly=size - 1).run()
        np.testing.assert_allclose([full["c2"], full["c4"]], target, atol=1e-11, rtol=0)
    for width in widths:
        start = perf_counter()
        sim = OtocCoreSimulator(size, gates, probe=0, butterfly=size - 1, core_size=width)
        means = []
        for rep in range(repeats):
            result = sim.run(histories=histories, seed=[seed, rep], batch_size=batch_size)
            means.append([result["c2"], result["c4"]])
        seconds = perf_counter() - start
        # The samples inside one scrambled Sobol set are correlated.
        # Estimate the sampling error across independent scrambles.
        mean = np.mean(means, axis=0)
        se = np.std(means, axis=0, ddof=1) / np.sqrt(repeats)
        yield dict(
            size=size,
            cycles=cycles,
            seed=seed,
            width=width,
            batch=batch_size,
            histories=histories,
            repeats=repeats,
            seconds=seconds,
            contacts=len(result["contacts"][0]),
            c2=mean[0],
            c4=mean[1],
            c2_se=se[0],
            c4_se=se[1],
            c2_exact=target[0],
            c4_exact=target[1],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=12)
    parser.add_argument("--cycles", type=int, default=12)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--widths", type=int, nargs="+", default=[6, 8, 10])
    parser.add_argument("--histories", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--no-reference", action="store_true")
    args = parser.parse_args()
    writer = None
    for seed in range(args.seeds):
        for row in study(
            args.size,
            args.cycles,
            seed,
            args.widths,
            args.histories,
            args.repeats,
            args.batch_size,
            not args.no_reference,
        ):
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            sys.stdout.flush()
