"""Measure native CCS, Pauli DMT, MPS and PEPO on the same open Ising ladder."""

import argparse
import csv
import resource
from statistics import median
import sys
from time import perf_counter

import numpy as np
import quimb.tensor as qtn

from examples.ccs_ladder import COUPLING, FIELD, Z
from examples.pepo_dmt_ising_4x5 import pepo_density
from pepsy.operators import ClusterLattice, PauliMPO, rxx, rz
from pepsy.optimizers import CoherentCoreSimulator, MpsOptimizer, PauliDMT, PepoOptimizer


def edges(size):
    if size < 4 or size > 20 or size % 2:
        raise ValueError("Use an even number of spins from 4 through 20.")
    return [(i, i + 1) for i in range(0, size, 2)] + [(i, i + 2) for i in range(size - 2)]


def reference(size, steps):
    """Independent bit-index evolution and all local Z and edge ZZ measurements."""
    bonds = edges(size)
    indices = np.arange(1 << size)
    z = 1 - 2 * ((indices[:, None] >> np.arange(size)) & 1)
    phases = np.exp(-0.5j * FIELD * z.sum(axis=1))
    state = np.zeros(len(indices), dtype=complex)
    state[0] = 1
    values = []
    for _ in range(steps):
        state *= phases
        for i, j in bonds:
            partner = state[indices ^ (1 << i) ^ (1 << j)]
            state = np.cos(COUPLING / 2) * state - 1j * np.sin(COUPLING / 2) * partner
        p = abs(state) ** 2
        values.append([*(p @ z), *(p @ (z[:, i] * z[:, j]) for i, j in bonds)])
    return np.asarray(values)


def _pauli_z(cores, support):
    panel = np.ones(1)
    for i, core in enumerate(cores):
        panel = panel @ core[:, :, 3 if i in support else 0]
    return panel.item() * 2 ** len(cores)


def simulate(method, cap, size, steps):
    """Return normalized local moments, maximum raw scale drift and elapsed seconds."""
    bonds = edges(size)
    supports = [(i,) for i in range(size)] + bonds
    gates = [(rz(FIELD), (i,)) for i in range(size)]
    gates.extend((rxx(COUPLING).reshape(4, 4), b) for b in bonds)
    observables = {s: Z if len(s) == 1 else np.kron(Z, Z) for s in supports}
    coords = [divmod(i, 2) for i in range(size)]
    start = perf_counter()
    if method == "ccs":
        sim = CoherentCoreSimulator(
            np.tile([1.0, 0.0], (size, 1)),
            gates,
            lattice=ClusterLattice.square(size // 2, 2),
            core_size=cap,
        )
    elif method == "mps":
        state = qtn.MPS_computational_state("0" * size, dtype="complex128")
        sim = MpsOptimizer(state, gates, chi=cap, mode="swap")
    elif method == "dmt":
        zero = np.array([0.5, 0.0, 0.0, 0.5])[None, None, :]
        rho = PauliMPO.from_pauli_cores([zero] * size)
        # Every ladder bond fits in a contiguous triple in row order.
        sim = PauliDMT(rho, gates, max_bond=cap, cutoff=1e-14)
    elif method == "pepo":
        local = np.diag([1.0, 0.0]).astype(complex)
        rho = qtn.PEPO_product_operator([[local, local] for _ in range(size // 2)])
        physical = [(g, tuple(coords[i] for i in s)) for g, s in gates]
        sim = PepoOptimizer(rho, physical, chi=cap, mode="simple-update", cutoff=1e-14)
    else:
        raise ValueError("Unknown method.")
    values, drift = [], []
    for _ in range(steps):
        if method == "ccs":
            row = sim.run()
            values.append([*row.z, *(row.correlation_matrix[i, j] for i, j in bonds)])
        elif method == "mps":
            sim.run(cutoff=1e-14, stabilize_unitary=True)
            state = sim.p.copy()
            measurements = state.compute_local_expectation(
                observables, return_all=True, normalized=True, route="canonical"
            )
            values.append([measurements[s] for s in supports])
        elif method == "dmt":
            cores = sim.run().to_pauli_cores()
            trace = _pauli_z(cores, ())
            drift.append(abs(trace - 1))
            values.append([_pauli_z(cores, s) / trace for s in supports])
        else:
            state = sim.run()
            measured = []
            for s, op in observables.items():
                panel = pepo_density(state, tuple(coords[i] for i in s))
                trace = np.trace(panel)
                drift.append(abs(trace - 1))
                measured.append(np.trace(op @ panel) / trace)
            values.append(measured)
    seconds = perf_counter() - start
    raw = np.asarray(values)
    if not np.isfinite(raw).all():
        raise FloatingPointError("Invalid ladder measurements.")
    # A truncated density operator can lose Hermiticity. Include the
    # imaginary residual in every error, and report it separately.
    return raw, max(drift, default=None), seconds


def benchmark(method, cap, size, steps, repeats):
    if steps < 1 or repeats < 1:
        raise ValueError("Use positive steps and repeats.")
    exact = reference(size, steps)
    warm, _, _ = simulate(method, cap, size, steps)
    times = []
    for _ in range(repeats):
        output, drift, elapsed = simulate(method, cap, size, steps)
        np.testing.assert_allclose(output, warm, atol=1e-10, rtol=0)
        times.append(elapsed)
    diff = output - exact
    return dict(
        size=size,
        steps=steps,
        method=method,
        cap=cap,
        z_rmse=np.sqrt(np.mean(abs(diff[:, :size]) ** 2)),
        zz_rmse=np.sqrt(np.mean(abs(diff[:, size:]) ** 2)),
        max_error=abs(diff).max(),
        max_imag=abs(diff.imag).max(),
        trace_drift=drift,
        median_seconds=median(times),
        process_peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("ccs", "mps", "dmt", "pepo"))
    parser.add_argument("cap", type=int, help="Core width for CCS, bond cap otherwise")
    parser.add_argument("--size", type=int, default=8)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--repeats", type=int, default=3)
    row = benchmark(**vars(parser.parse_args()))
    writer = csv.DictWriter(sys.stdout, fieldnames=row)
    writer.writeheader()
    writer.writerow(row)
