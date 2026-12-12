"""Benchmark adaptive JAX DensityFit for an open square Ising quench."""

import argparse
import json
from collections import Counter
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import quimb.tensor as qtn
from gaugy import PauliExponential

from pepsy.fitting import DensityFit
from pepsy.fitting._density_dmrg import _read_sweep_densities
from pepsy.fitting.density import _lattice_in_chain_order, _patch_supports
from pepsy.interop import bch_hamiltonian_mpo
from pepsy.operators import ClusterLattice, IsingLightCone, rzz
from pepsy.tensors import OneDMap


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=6)
    parser.add_argument("--applications", type=int, default=22, help="Complete Strang steps")
    parser.add_argument("--chi", type=int, default=16)
    parser.add_argument("--reference-bond", type=int, help="Adaptive replay cap, default 4*chi")
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--dt", type=float, default=.07)
    parser.add_argument("--coupling", type=float, default=-1.)
    parser.add_argument("--field", type=float, default=-1.05)
    parser.add_argument("--seed", type=int, default=52)
    parser.add_argument("--weights", type=float, nargs=3, default=(.01, .99, 2.),
                        metavar=("GLOBAL", "RDM", "BCH3"))
    parser.add_argument("--min-local-fidelity", type=float, default=.999995)
    parser.add_argument("--max-batch-infidelity", type=float, default=5e-6)
    parser.add_argument("--rdm-from-start", action="store_true", help="Skip the bond-chi DMRG prefix")
    parser.add_argument("--mps-min-local-fidelity", type=float, default=.9999)
    parser.add_argument("--mps-min-cumulative-fidelity", type=float, default=.9995)
    parser.add_argument("--rdm-loss", choices=("dense", "scalar"), default="dense")
    parser.add_argument("--planner", choices=("cached", "greedy"), default="cached")
    parser.add_argument("--dynamic-reference-layout", action="store_true",
                        help="Keep native replay ranks in the compiled fit inputs")
    parser.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--audit-every", type=int, default=1,
                        help="Check exact step RDMs every N applications, or 0 to skip")
    return parser.parse_args()


def emit(**values):
    print(json.dumps(values, allow_nan=False), flush=True)


def ising_problem(args):
    graph = ClusterLattice.square(args.size, args.size)
    _, chain_sites = OneDMap(args.size, args.size, mode="snake").build()
    edges = tuple(sorted(tuple(sorted(chain_sites[site] for site in edge)) for edge in graph.edges))
    lattice = _lattice_in_chain_order(graph, chain_sites)
    n_sites = len(chain_sites)
    x_angle = args.field * args.dt / 2
    zz_angle = args.coupling * args.dt
    x_half = np.array([[np.cos(x_angle), -1j * np.sin(x_angle)],
                       [-1j * np.sin(x_angle), np.cos(x_angle)]])
    onsite = tuple((x_half, (site,)) for site in range(n_sites))
    zz = np.asarray(rzz(2 * zz_angle), dtype=np.complex128)
    gates = onsite + tuple((zz, edge) for edge in edges) + onsite
    x_terms = PauliExponential.from_pauli_terms(
        [((site,), "X", args.field) for site in range(n_sites)], prefactor=-.5j,
    )
    zz_terms = PauliExponential.from_pauli_terms(
        [(edge, "ZZ", args.coupling) for edge in edges], prefactor=-1j,
    )
    energy = bch_hamiltonian_mpo((x_terms, zz_terms, x_terms), n_sites, dt=args.dt,
                                order=3, edges=edges)
    energy.multiply_(1 / n_sites)
    return lattice, edges, gates, energy


def run(args):
    jax.config.update("jax_enable_x64", True)
    device = jax.devices(args.device)[0]

    def to_device(array):
        return jax.device_put(jnp.asarray(array, dtype=jnp.complex128), device)

    emit(event="setup", device=device.device_kind, jax=jax.__version__, config=vars(args))
    start = perf_counter()
    lattice, edges, gates, energy = ising_problem(args)
    n_sites = args.size ** 2
    patches = _patch_supports(n_sites, 3, None, lattice)
    state = qtn.MPS_rand_state(n_sites, args.chi, dtype="complex128", seed=args.seed, normalize=True)
    state.compress(max_bond=args.chi, cutoff=0.)
    state.right_canonize(normalize=True, inplace=True)
    for network in (state, energy):
        network.apply_to_arrays(to_device)
    gates = tuple((to_device(gate), sites) for gate, sites in gates)
    norm = float(qtn.expec_TN_1D(state.H, state).real)
    reference_energy = float(qtn.expec_TN_1D(state.H, energy, state).real) / norm
    cap = 4 * args.chi if args.reference_bond is None else args.reference_bond
    global_weight, density_weight, energy_weight = args.weights
    fit = DensityFit(args.chi, patches=patches, n_steps=args.iterations, solver="jax-lbfgs",
                     solver_options={"lr": .5, "scan_steps": 10},
                     global_weight=global_weight, density_weight=density_weight,
                     observables=((energy, energy_weight, reference_energy),), rdm_loss=args.rdm_loss,
                     contraction_opt=None if args.planner == "cached" else "greedy",
                     fixed_bond_layout=not args.dynamic_reference_layout)
    cone = IsingLightCone(n_sites, edges, patches, x_angle=args.field * args.dt / 2,
                          zz_angle=args.coupling * args.dt, contraction_opt=fit.contraction_opt)
    emit(event="ready", setup_seconds=perf_counter() - start, gates_per_application=len(gates),
         rzz_per_application=len(edges), patch_count=len(patches), bch_bond=energy.max_bond(),
         bch_initial_energy_per_site=reference_energy, replay_cap=cap)

    mps_fidelity = None if args.rdm_from_start else 1.
    for step in range(1, args.applications + 1):
        incoming = state
        emit(event="application_start", application=step)
        start = perf_counter()
        state, info = fit.run_adaptive(incoming, gates, gate_order="mountain", reference_max_bond=cap,
                                       reference_mode="direct", min_local_fidelity=args.min_local_fidelity,
                                       max_batch_infidelity=args.max_batch_infidelity, return_info=True,
                                       mps_cumulative_fidelity=mps_fidelity,
                                       mps_min_local_fidelity=args.mps_min_local_fidelity,
                                       mps_min_cumulative_fidelity=args.mps_min_cumulative_fidelity)
        mps_fidelity = info["mps_cumulative_fidelity"]
        jax.block_until_ready(tuple(state.arrays))
        seconds = perf_counter() - start
        batches = info["batches"]
        mps_replay = info["mps_replay"] or {}
        prefix = mps_replay.get("gate_indices", ())
        indices = prefix + tuple(index for batch in batches for index in batch["gate_indices"])
        if sorted(indices) != list(range(len(gates))):
            raise RuntimeError("The adaptive run did not apply each gate exactly once.")
        if state.max_bond() > args.chi or any(array.device != device for array in state.arrays):
            raise RuntimeError("The result exceeded the bond cap or left the requested device.")
        norm = float(qtn.expec_TN_1D(state.H, state).real)
        final_energy = float(qtn.expec_TN_1D(state.H, energy, state).real) / norm
        drift = final_energy - reference_energy
        np.testing.assert_allclose(norm, 1., atol=2e-10, rtol=0)
        last_fit = batches[-1]["fit"] if batches else {}
        if last_fit:
            np.testing.assert_allclose(last_fit["observable_error"], energy_weight * drift ** 2,
                                       atol=2e-10, rtol=1e-7)
            np.testing.assert_allclose(last_fit["loss"], global_weight * (1 - last_fit["fidelity"])
                                       + density_weight * last_fit["density_error"] + last_fit["observable_error"],
                                       atol=2e-10, rtol=1e-7)
        emit(event="application", application=step, time=step * args.dt, seconds=seconds,
             processed_gates=len(indices), gates_per_fit=[len(batch["gate_indices"]) for batch in batches],
             mps_gates=len(prefix), mps_retained_fidelity=mps_replay.get("retained_fidelity"),
             mps_rejected_gate_index=mps_replay.get("rejected_gate_index"),
             mps_rejected_gate_fidelity=mps_replay.get("next_gate_fidelity"),
             mps_rejected_retained_fidelity=mps_replay.get("rejected_retained_fidelity"),
             rounds=[len(batch["fit"]["history"]) for batch in batches],
             stop_reasons=dict(Counter(batch["fit"]["solver_reason"] for batch in batches)),
             reused_layouts=sum(batch["fit"]["reused_loss_layout"] for batch in batches),
             final_bond=state.max_bond(), min_gate_replay_fidelity=min(
                 (min(batch["reference_replay"]["local_fidelities"], default=1.) for batch in batches), default=None),
             max_batch_replay_infidelity=max(
                 (batch["reference_replay"]["cumulative_infidelity"] for batch in batches), default=None),
             last_batch_fidelity=last_fit.get("fidelity"), last_batch_rdm=last_fit.get("density_error"),
             bch_energy_per_site=final_energy, bch_drift_per_site=drift,
             bch_penalty=last_fit.get("observable_error"), last_batch_loss=last_fit.get("loss"))

        if args.audit_every and step % args.audit_every == 0:
            start = perf_counter()
            exact = cone(incoming)
            _, panels = _read_sweep_densities(state, patches, fit.contraction_opt)
            residuals = [jnp.sum(jnp.abs(actual - exact[patch]) ** 2) for patch, actual in zip(patches, panels)]
            exact_errors = np.asarray(jax.device_get(jnp.stack(residuals)))
            emit(event="lightcone_audit", application=step, seconds=perf_counter() - start,
                 exact_mean_squared_rdm=float(np.mean(exact_errors)), exact_worst_squared_rdm=float(np.max(exact_errors)),
                 cone_cache_hits=cone.contraction_cache_info().hits)


if __name__ == "__main__":
    run(arguments())
