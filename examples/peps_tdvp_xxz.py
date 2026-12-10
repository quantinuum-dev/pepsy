"""Finite-PEPS TDVP experiment with a positive boundary metric and dense checks.

Run with JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 python examples/peps_tdvp_xxz.py.
The intermediate ket boundary carries the physical indices of absorbed rows.
This reference implementation is intended for small lattices.
"""

import argparse
from time import perf_counter

import numpy as np
import quimb.tensor as qtn
from scipy import sparse
from scipy.sparse.linalg import expm_multiply

from pepsy.boundary import peps_norm
from pepsy.optimizers.energy import PepsEnergyOptimizer
from pepsy.optimizers.peps import PepsTDVP, SimpleUpdateGen

LENGTH = 4
SITES = LENGTH**2
BOND = 4
CHI_BOUNDARY = 16
MODELS = {
    "heisenberg": ("Heisenberg", 1.0, 0.0, 21),
    "easy-plane": ("Easy-plane XXZ with staggered field", 0.55, 0.25, 23),
    "easy-axis": ("Easy-axis XXZ with staggered field", 1.45, -0.2, 25),
}
COORDS = tuple(np.ndindex(LENGTH, LENGTH))
EDGES = tuple(
    (i, j)
    for i, (row, col) in enumerate(COORDS)
    for j in range(i + 1, SITES)
    if abs(row - COORDS[j][0]) + abs(col - COORDS[j][1]) == 1
)


def initial_arrays(seed):
    """Complex D=4 PEPS near a Néel product state, with every bond active."""
    rng = np.random.default_rng(seed)
    arrays = []
    for row, col in COORDS:
        shape = (
            1 if row == 0 else BOND,
            1 if row == LENGTH - 1 else BOND,
            1 if col == 0 else BOND,
            1 if col == LENGTH - 1 else BOND,
            2,
        )
        tensor = rng.normal(size=shape) + 1j * rng.normal(size=shape)
        tensor *= 0.45 / np.linalg.norm(tensor)
        tensor[0, 0, 0, 0, (row + col) % 2] += 1.0
        arrays.append(tensor)
    return tuple(arrays)


def peps_from_arrays(arrays):
    rows = [arrays[i : i + LENGTH] for i in range(0, SITES, LENGTH)]
    # Quimb calls the direction of increasing row index "u".
    return qtn.PEPS(rows, shape="dulrp")


def make_hamiltonian(delta, staggered_field):
    sz = np.diag([0.5, -0.5])
    bond_term = np.array(
        [[delta / 4, 0, 0, 0], [0, -delta / 4, 0.5, 0],
         [0, 0.5, -delta / 4, 0], [0, 0, 0, delta / 4]]
    )
    fields = {site: staggered_field * (-1) ** sum(site) * sz for site in COORDS}
    local = qtn.LocalHam2D(LENGTH, LENGTH, bond_term, H1=fields)

    # The bit-basis Hamiltonian is independent of the MPS force contraction.
    states = np.arange(2**SITES, dtype=np.int32)
    masks = 1 << np.arange(SITES - 1, -1, -1, dtype=np.int32)
    spins = 0.5 - ((states[None, :] & masks[:, None]) != 0)
    signs = np.array([(-1) ** sum(site) for site in COORDS])
    staggered = signs @ spins / SITES
    diagonal = staggered_field * SITES * staggered
    exchange_ids = []
    exchange_weights = []
    for i, j in EDGES:
        diagonal += delta * spins[i] * spins[j]
        exchange_ids.append(states ^ (masks[i] | masks[j]))
        exchange_weights.append(0.5 * (spins[i] != spins[j]))
    exchange_ids = np.asarray(exchange_ids)
    exchange_weights = np.asarray(exchange_weights)
    edge, row = np.nonzero(exchange_weights)
    exchange = sparse.coo_matrix(
        (exchange_weights[edge, row], (row, exchange_ids[edge, row])),
        shape=(states.size, states.size),
    ).tocsr()
    exact = sparse.diags(diagonal, format="csr") + exchange
    return local, exact, staggered


def prepare_initial_state(seed, hamiltonian, steps):
    state = peps_from_arrays(initial_arrays(seed))
    if steps == 0:
        return state
    driver = SimpleUpdateGen(
        state, hamiltonian, tau=0.08, D=BOND, cutoff=0.0, ordering="sort",
        compute_energy_final=False, progbar=False,
    )
    driver.evolve(steps)
    return driver.get_state()


def run_case(name, delta, field, seed, args):
    local, exact, staggered = make_hamiltonian(delta, field)
    state = prepare_initial_state(seed, local, args.prep_steps)
    initial = np.asarray(state.to_dense(optimize="greedy")).ravel()
    initial_norm = np.linalg.norm(initial)
    initial /= initial_norm
    energy0 = np.vdot(initial, exact @ initial).real
    reader = PepsEnergyOptimizer(state, local, chi=args.boundary_chi, contraction_opt="greedy")
    driver = PepsTDVP(
        state, local, boundary_chi=args.boundary_chi, ridge=args.ridge, maxiter=args.maxiter,
        balance_sweeps=args.balance_sweeps, backend=args.backend,
    )
    parameter_count = sum(tensor.size for tensor in state.tensors)
    print(f"\n{name}  D={BOND} chi_boundary={args.boundary_chi}  "
          f"backend={driver.backend}  parameters={parameter_count}")
    print(f"initial dense energy={energy0:+.10f}  boundary energy={reader.energy().energy:+.10f} "
          f"m_s={staggered @ abs(initial)**2:+.7f}")

    report_every = getattr(args, "report_every", 1)
    max_residual = max_unshifted = elapsed = 0.0
    for step in range(1, args.steps + 1):
        start = perf_counter()
        first, midpoint = driver.step(args.dt)
        elapsed += perf_counter() - start
        max_residual = max(max_residual, first.relative_residual, midpoint.relative_residual)
        max_unshifted = max(
            max_unshifted, first.unshifted_relative_residual, midpoint.unshifted_relative_residual,
        )
        if step == 1:
            print(f"  initial compressed energy={first.energy:+.10f} "
                  f"|E_compressed-E_dense|={abs(first.energy - energy0):.3e}")
        if step != 1 and step % report_every and step != args.steps:
            continue
        state = driver.get_state()
        dense = np.asarray(state.to_dense(optimize="greedy")).ravel()
        norm = np.linalg.norm(dense)
        dense /= norm
        energy = np.vdot(dense, exact @ dense).real
        if not np.isfinite(energy):
            raise RuntimeError(f"PEPS readout failed at step {step}")
        t = step * args.dt
        reference = expm_multiply(-1j * t * exact, initial)
        infidelity = max(0.0, 1 - abs(np.vdot(reference, dense)) ** 2)
        magnetization = staggered @ abs(dense) ** 2
        exact_magnetization = staggered @ abs(reference) ** 2
        stationary_error = max(0.0, 1 - abs(np.vdot(reference, initial)) ** 2)
        print(f"  t={t:.4f} max_cg_res={max_residual:.2e} max_unshifted={max_unshifted:.2e} "
              f"1-F={infidelity:.6e} stationary={stationary_error:.6e} dE={energy-energy0:+.6e} "
              f"m_s={magnetization:+.7f} m_s_exact={exact_magnetization:+.7f} "
              f"norm_ratio={norm/initial_norm:.7f} total_rhs_s={elapsed:.2f}", flush=True)

    final_energy = reader.energy(state=state).energy
    fit_norm = peps_norm(
        state, method="dmrg", fit_mode="dmrg2", n_iter=3,
        chi=args.boundary_chi, contraction_opt="greedy",
    )
    print(f"final boundary energy={final_energy:+.10f} "
          f"|E_boundary-E_dense|={abs(final_energy-energy):.3e} "
          f"|norm2_dmrg2-norm2_dense|={abs(fit_norm-norm**2):.3e}")
    assert np.isfinite(fit_norm)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dt", type=float, default=0.02)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--report-every", type=int, default=1)
    parser.add_argument("--model", choices=("all", *MODELS), default="all")
    parser.add_argument("--prep-steps", type=int, default=2)
    parser.add_argument("--boundary-chi", type=int, default=CHI_BOUNDARY)
    parser.add_argument("--backend", choices=("auto", "torch", "jax"), default="auto")
    parser.add_argument("--balance-sweeps", type=int, default=0)
    parser.add_argument("--ridge", type=float, default=1e-4)
    parser.add_argument("--maxiter", type=int, default=250)
    args = parser.parse_args()
    if min(args.steps, args.report_every, args.dt, args.ridge, args.maxiter, args.boundary_chi) <= 0:
        parser.error("dt, steps, report-every, ridge, maxiter and boundary-chi must be positive")
    if min(args.prep_steps, args.balance_sweeps) < 0:
        parser.error("prep-steps and balance-sweeps must be nonnegative")

    models = MODELS.values() if args.model == "all" else (MODELS[args.model],)
    for model in models:
        run_case(*model, args)


if __name__ == "__main__":
    main()
