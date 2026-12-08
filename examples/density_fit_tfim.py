"""Compare global FIT and DensityFit for a short 1D Ising quench."""

import argparse
import json
from time import perf_counter

import numpy as np
import quimb.tensor as qtn
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import expm_multiply

from pepsy.fitting import DensityFit
from pepsy.operators import FirstDegreeMPO, MPOProductTerm
from pepsy.tensors import build_optimizer


def ising_chain(length, field):
    x = np.array([[0., 1.], [1., 0.]])
    z = np.diag([1., -1.])
    terms = [MPOProductTerm((i, i + 1), (z, z), coefficient=-1.) for i in range(length - 1)]
    terms += [MPOProductTerm((i,), (x,), coefficient=-field) for i in range(length)]
    hamiltonian = FirstDegreeMPO.from_local_terms(length, terms)

    basis = np.arange(2**length, dtype=np.int32)
    masks = 1 << np.arange(length - 1, -1, -1, dtype=np.int32)
    spins = 1 - 2 * ((basis[:, None] & masks) != 0).astype(np.int8)
    diagonal = -(spins[:, :-1] * spins[:, 1:]).sum(axis=1)
    flips = (basis[:, None] ^ masks).ravel()
    transverse = coo_matrix(
        (np.full(flips.size, -field), (flips, np.repeat(basis, length))),
        shape=(basis.size, basis.size),
    ).tocsr()
    return hamiltonian, diags(diagonal, dtype=float) + transverse, spins


def density(vector, start, width, length):
    block = vector.reshape(2**start, 2**width, 2**(length - start - width))
    block = block.transpose(1, 0, 2).reshape(2**width, -1)
    return block @ block.conj().T


def errors(vector, reference, exact, finite_h, spins):
    length = spins.shape[1]
    center = (length - 4) // 2
    probability_error = np.abs(vector)**2 - np.abs(reference)**2
    return dict(
        infidelity=float(1 - abs(np.vdot(reference, vector))**2),
        exact_infidelity=float(1 - abs(np.vdot(exact, vector))**2),
        patch_error=float(np.mean([
            np.linalg.norm(density(vector, i, 3, length) - density(reference, i, 3, length))**2
            for i in range(length - 2)
        ])**.5),
        magnetization_error=float(abs(probability_error @ spins.mean(axis=1))),
        energy_error=float(abs(np.vdot(vector, finite_h @ vector)
                               - np.vdot(reference, finite_h @ reference)) / length),
        four_site_error=float(abs(probability_error @ spins[:, center:center + 4].prod(axis=1))),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--length", type=int, default=10)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--dt", type=float, default=.2)
    parser.add_argument("--field", type=float, default=1.05)
    parser.add_argument("--bond", type=int, default=2)
    parser.add_argument("--order", type=int, default=3)
    parser.add_argument("--density-weight", type=float, default=4.)
    parser.add_argument("--four-site-weight", type=float, default=0.)
    parser.add_argument("--local-slack", type=float)
    parser.add_argument("--refinement-steps", type=int, default=8)
    parser.add_argument("--refiner", choices=("lbfgs", "trust-krylov", "trust-ncg", "both"), default="lbfgs")
    parser.add_argument("--report-every", type=int, default=1)
    parser.add_argument("--max-hessian-products", type=int)
    parser.add_argument("--trust-radius", type=float)
    parser.add_argument("--planner", choices=("reusable", "greedy"), default="reusable")
    args = parser.parse_args()
    if not 4 <= args.length <= 20 or min(args.steps, args.report_every) < 1:
        parser.error("the exact reference uses 4–20 sites and positive step and report counts")
    if args.max_hessian_products is not None and (args.refiner == "lbfgs" or args.max_hessian_products < 1):
        parser.error("--max-hessian-products requires a positive budget and a trust-region refiner")
    if args.trust_radius is not None and (args.refiner == "lbfgs" or not 0 < args.trust_radius < 1000):
        parser.error("--trust-radius requires a trust-region refiner and a radius between 0 and 1000")

    hamiltonian, finite_h, spins = ising_chain(args.length, args.field)
    mpo = hamiltonian.exp(-1j * args.dt, order=args.order).to_mpo()
    dense_mpo = np.asarray(mpo.to_dense()) if args.length <= 12 else None
    initial = qtn.MPS_computational_state("0" * args.length, dtype="complex128")
    observables = ()
    if args.four_site_weight:
        center = (args.length - 4) // 2
        term = MPOProductTerm(tuple(range(center, center + 4)), (np.diag([1., -1.]),) * 4)
        four_site = FirstDegreeMPO.from_local_terms(args.length, [term]).to_mpo()
        observables = ((four_site, args.four_site_weight),)
    planner = (build_optimizer(parallel=False, max_repeats=16, max_time=None)
               if args.planner == "reusable" else "greedy")
    fitters = {"global": DensityFit(args.bond, density_weight=0., n_steps=0, contraction_opt=planner)}
    if args.refiner in {"lbfgs", "both"}:
        fitters["global_local"] = DensityFit(
            args.bond, density_weight=args.density_weight, n_steps=args.refinement_steps,
            contraction_opt=planner, local_slack=args.local_slack, observables=observables,
        )
    if args.refiner != "lbfgs":
        method = "trust-krylov" if args.refiner == "both" else args.refiner
        options = {"method": method, "gtol": 1e-7}
        if args.max_hessian_products is not None:
            options["max_hessian_products"] = args.max_hessian_products
        if args.trust_radius is not None:
            options["initial_trust_radius"] = args.trust_radius
        fitters["trust"] = DensityFit(
            args.bond, density_weight=args.density_weight, n_steps=args.refinement_steps,
            contraction_opt=planner, solver_options=options, local_slack=args.local_slack,
            observables=observables,
        )
    states = dict.fromkeys(fitters, initial)
    times = dict.fromkeys(fitters, 0.)
    reference = exact = initial.to_dense().ravel()
    last_report = 0
    for step in range(1, args.steps + 1):
        if dense_mpo is not None:
            reference = dense_mpo @ reference
            reference /= np.linalg.norm(reference)
        report = step % args.report_every == 0 or step == args.steps
        row = dict(t=step * args.dt)
        if report:
            exact = expm_multiply((-1j * args.dt * (step - last_report)) * finite_h, exact)
            last_report = step
            if dense_mpo is None:
                reference = exact
            else:
                row["mpo_infidelity"] = float(1 - abs(np.vdot(exact, reference))**2)
        for name, fit in fitters.items():
            start = perf_counter()
            states[name], info = fit.run(states[name], mpo, return_info=True)
            elapsed = perf_counter() - start
            times[name] += elapsed
            if report:
                row[name] = errors(states[name].to_dense().ravel(), reference, exact, finite_h, spins)
                row[name].update(
                    seconds=elapsed, cumulative_seconds=times[name], bond=states[name].max_bond(),
                    step_loss=info["loss"], warm_loss=info["initial_loss"],
                    step_fidelity=info["fidelity"], warm_fidelity=info["initial_fidelity"],
                    reused_loss_layout=info.get("reused_loss_layout", False),
                    solver_reason=info["solver_reason"],
                )
                if fit.density_weight:
                    row[name].update(step_density_error=info["density_error"],
                                     warm_density_error=info["initial_density_error"])
                if fit.observables:
                    row[name].update(step_observable_error=info["observable_error"],
                                     warm_observable_error=info["initial_observable_error"])
                if "local_density_limit" in info:
                    row[name].update(local_density_limit=info["local_density_limit"],
                                     local_reference_fidelity=info["local_reference_fidelity"],
                                     local_reference_density_error=info["local_reference_density_error"])
        if report:
            print(json.dumps(row), flush=True)
    print(json.dumps(dict(settings=vars(args), mpo_bond=mpo.max_bond(), seconds=times,
                          reference="exact" if dense_mpo is None else "same_mpo")))


if __name__ == "__main__":
    main()
