"""Quench a seeded 4x4 transverse-field Ising PEPS and compare with exact evolution.

Requires SciPy and either Torch or JAX. Prints checkpoints to stdout, with
exact 16-spin readouts. The default takes 20 explicit midpoint steps on CPU.
"""

import argparse
from math import isqrt
from time import perf_counter

import numpy as np
import quimb.tensor as qtn
from scipy import sparse
from scipy.sparse.linalg import expm_multiply

from pepsy.optimizers.peps import PepsTDVP, SimpleUpdateGen
from peps_tdvp_xxz import COORDS, EDGES, initial_arrays, peps_from_arrays


def local_hamiltonian(field):
    x = np.array([[0.0, 1.0], [1.0, 0.0]])
    z = np.diag([1.0, -1.0])
    return qtn.LocalHam2D(4, 4, -np.kron(z, z), H1=-field * x)


def prepare_initial_state(field):
    hadamard = np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2)
    arrays = initial_arrays(21)
    # Start near |+> with active D=4 bonds, then prepare at the initial field.
    rotated = tuple(
        array[..., ::-1] @ hadamard if sum(site) % 2 else array @ hadamard
        for site, array in zip(COORDS, arrays)
    )
    driver = SimpleUpdateGen(
        peps_from_arrays(rotated),
        local_hamiltonian(field),
        tau=0.08,
        D=4,
        cutoff=0.0,
        ordering="sort",
        compute_energy_final=False,
        progbar=False,
    )
    driver.evolve(12)
    state = driver.get_state()
    initial = dense_ket(state)
    norm = np.linalg.norm(initial)
    state.multiply_(1 / norm, spread_over="all")
    assert state.max_bond() == 4
    return state


def dense_ket(state):
    return np.array(state.to_dense(optimize="greedy")).ravel()


def exact_hamiltonian(field):
    sites = len(COORDS)
    indices = np.arange(1 << sites, dtype=np.int32)
    mask = 1 << np.arange(sites - 1, -1, -1, dtype=np.int32)
    spins = 1 - 2 * ((indices[None, :] & mask[:, None]) != 0)
    flips = indices[None, :] ^ mask[:, None]
    zz = np.mean([spins[a] * spins[b] for a, b in EDGES], axis=0)
    transverse = sparse.csr_matrix(
        (np.full(flips.size, -field), (np.tile(indices, sites), flips.ravel())),
        shape=(indices.size, indices.size),
    )
    return sparse.diags(-len(EDGES) * zz, format="csr") + transverse, flips, zz


def observables(vector, exact, flips, zz):
    energy = np.vdot(vector, exact @ vector).real / len(COORDS)
    mx = np.einsum("i,si->", vector.conj(), vector[flips]).real / len(COORDS)
    return energy, mx, float(zz @ np.abs(vector) ** 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("torch", "jax"), default="torch")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--report-every", type=int, default=10)
    parser.add_argument("--dt", type=float, default=0.02)
    parser.add_argument("--boundary-chi", type=int, default=32)
    parser.add_argument("--ridge", type=float, default=1e-4)
    parser.add_argument("--maxiter", type=int, default=1000)
    parser.add_argument("--balance-sweeps", type=int, default=8)
    args = parser.parse_args()
    if min(args.steps, args.report_every, args.dt, args.boundary_chi, args.maxiter) <= 0:
        parser.error("steps, report-every, dt, boundary-chi and maxiter must be positive")
    if min(args.ridge, args.balance_sweeps) < 0:
        parser.error("ridge and balance-sweeps must be nonnegative")
    if args.device != "cpu" and args.backend != "torch":
        parser.error("use --backend torch to select a device explicitly")
    initial_field, final_field = 4.0, 1.5
    cap = args.boundary_chi
    local = local_hamiltonian(final_field)
    state = prepare_initial_state(initial_field)
    initial = dense_ket(state)
    initial_norm = np.linalg.norm(initial)
    initial /= initial_norm
    exact, flips, zz = exact_hamiltonian(final_field)
    energy0, mx0, zz0 = observables(initial, exact, flips, zz)
    device_label = args.device
    if args.backend == "torch" and args.device != "cpu":
        import torch

        state.apply_to_arrays(lambda a: torch.as_tensor(a, device=args.device))
    elif args.backend == "jax":
        import jax

        device_label = jax.default_backend()

    driver = PepsTDVP(
        state,
        local,
        backend=args.backend,
        boundary_chi=cap,
        ridge=args.ridge,
        maxiter=args.maxiter,
        balance_sweeps=args.balance_sweeps,
    )
    print(
        f"4x4 OBC TFIM: J=1, h={initial_field:g}->{final_field:g}, D={state.max_bond()}, "
        f"boundary_chi={cap}, ket_half_rank={isqrt(cap)}, PEPS column cap={isqrt(cap) ** 2}, "
        f"backend={driver.backend}, device={device_label}, dt={args.dt:g}, "
        f"ridge={args.ridge:g}, balance_sweeps={args.balance_sweeps}",
        flush=True,
    )
    print(f"initial e/site={energy0:+.9f}, mx={mx0:+.9f}, zz={zz0:+.9f}", flush=True)
    shifted = unshifted = solve_seconds = 0.0
    start = perf_counter()
    for step in range(1, args.steps + 1):
        start_step = perf_counter()
        first, second = driver.step(args.dt)
        solve_seconds += perf_counter() - start_step
        shifted = max(shifted, first.relative_residual, second.relative_residual)
        unshifted = max(
            unshifted, first.unshifted_relative_residual, second.unshifted_relative_residual
        )
        if step != 1 and step % args.report_every and step != args.steps:
            continue
        state = driver.get_state()
        if args.backend == "torch" and args.device != "cpu":
            state.apply_to_arrays(lambda a: a.cpu().numpy())
        evolved = dense_ket(state)
        norm = np.linalg.norm(evolved)
        evolved /= norm
        time = step * args.dt
        reference = expm_multiply(-1j * time * exact, initial)
        reference /= np.linalg.norm(reference)
        energy, mx, correlation = observables(evolved, exact, flips, zz)
        _, mx_exact, zz_exact = observables(reference, exact, flips, zz)
        fidelity = abs(np.vdot(reference, evolved)) ** 2
        stationary = abs(np.vdot(reference, initial)) ** 2
        print(
            f"t={time:.2f} F={fidelity:.9f} F_stationary={stationary:.9f} "
            f"mx={mx:+.7f}/{mx_exact:+.7f} zz={correlation:+.7f}/{zz_exact:+.7f} "
            f"de/site={energy - energy0:+.3e} norm_ratio={norm / initial_norm:.5e} "
            f"cg={shifted:.3e} unshifted={unshifted:.3e} "
            f"solve={solve_seconds:.2f}s elapsed={perf_counter() - start:.2f}s",
            flush=True,
        )
    print("Complete", flush=True)


if __name__ == "__main__":
    main()
