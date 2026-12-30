"""Compare protected PEPO replay against a 16-qubit statevector on an open square."""

import argparse
import json
import warnings

import numpy as np
import quimb.tensor as qtn
from scipy.linalg import expm

from pepsy.operators import PauliPEPO
from pepsy.optimizers import PepoOptimizer
from pepo_dmt_ising_4x5 import pepo_density, vector_density, vector_gate


def compare(steps=2, chi=8, alpha=0.6, iterations=3, truncation="optimized"):
    """Apply Strang steps for H = -sum ZZ - 0.7 sum X, starting from all plus."""
    shape = (4, 4)
    dt = 0.25
    x = np.array([[0.0, 1.0], [1.0, 0.0]])
    z = np.diag([1.0, -1.0])
    field = expm(0.5j * dt * 0.7 * x)
    zz = expm(1j * dt * np.kron(z, z))
    local = ((np.eye(2) + x) / 2).astype(complex)
    state = qtn.PEPO_product_operator([[local] * 4 for _ in range(4)])
    edges = [tuple(sorted(bond)) for bond in state.gen_bond_coos()]
    layer = [(field, (s,)) for s in state.gen_site_coos()]
    gates = (layer + [(zz, edge) for edge in edges] + layer) * steps
    psi = np.full(2**16, 2.0**-8, dtype=complex)
    for gate, sites in gates:
        psi = vector_gate(psi, gate, sites, shape)
    targets = [vector_density(psi, edge, shape) for edge in edges]
    results = {}
    for env in ("simple-update", "su", "bp"):
        if env == "simple-update":
            opt = PepoOptimizer(state, gates, mode=env, chi=chi)
        else:
            opt = PepoOptimizer(
                PauliPEPO.from_pepo(state),
                gates,
                mode="protected-svd",
                chi=chi,
                environment=env,
                pauli_weight=alpha,
                bp_iterations=iterations,
                truncation=truncation,
            )
        # Report every exhausted budget below instead of a warning per edge.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Belief propagation did not converge")
            output = opt.run()
        if isinstance(output, PauliPEPO):
            output = output.to_pepo()
        panels = [pepo_density(output, edge) for edge in edges]
        traces = np.trace(panels, axis1=1, axis2=2)
        normalized = np.asarray(panels) / traces[:, None, None]
        errors = np.linalg.norm(normalized - targets, axis=(1, 2))
        data = dict(
            max_bond=output.max_bond(),
            rms_pair_error=float(np.sqrt(np.mean(errors**2))),
            max_trace_error=float(max(abs(traces - 1))),
            min_pair_eigenvalue=float(np.linalg.eigvalsh(normalized).min()),
        )
        reports = opt.get_step_records()
        if reports:
            data.update(
                splits=len(reports),
                max_protected_residual=max(r["protected_residual"] for r in reports),
                trace_unconverged=sum(not r["trace_converged"] for r in reports),
                norm_unconverged=sum(not r["norm_converged"] for r in reports)
                if env == "bp"
                else None,
            )
        results[env] = data
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--chi", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=0.6)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--truncation", default="optimized")
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2))
