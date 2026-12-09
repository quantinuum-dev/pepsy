"""Compare DensityFit and Patchwork on the same finite Ising gate circuit."""

import argparse
import json
from pathlib import Path

import numpy as np
import quimb.tensor as qtn

from pepsy.fitting import DensityFit
from pepsy.operators import FirstDegreeMPO, MPOProductTerm

from density_fit_tfim import density, ising_chain


def ising_step(length, field, dt):
    """Exact bond-two MPO for X half-step, ZZ step, X half-step."""
    spins = np.array([1., -1.])
    phases = np.exp(1j * dt * np.outer(spins, spins))
    identity = np.eye(2, dtype=complex)
    projectors = np.einsum("rp,ps->rps", identity, identity)
    bulk = np.einsum("lr,rab->lrab", phases, projectors)
    last = np.einsum("lr,rab->lab", phases, projectors)
    x = np.array([[0., 1.], [1., 0.]])
    half = np.cos(field * dt / 2) * identity + 1j * np.sin(field * dt / 2) * x
    arrays = [projectors] + [bulk] * (length - 2) + [last]
    return qtn.MatrixProductOperator([half @ core @ half for core in arrays], shape="lrud")


def patch_matrices(vector, length):
    return np.stack([density(vector, i, 3, length) for i in range(length - 2)])


def rms_patch_error(matrices):
    return float(np.linalg.norm(matrices) / np.sqrt(len(matrices)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patchwork-csv", type=Path)
    parser.add_argument("--length", type=int, default=8)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--dt", type=float, default=.05)
    parser.add_argument("--field", type=float, default=1.05)
    parser.add_argument("--bond", type=int, default=4)
    parser.add_argument("--density-tolerance", type=float, default=2e-4)
    parser.add_argument("--energy-tolerance", type=float, default=7e-4)
    parser.add_argument("--observable-tolerance", type=float, default=3e-3)
    args = parser.parse_args()
    n = args.length
    if not 4 <= n <= 12 or args.steps < 1:
        parser.error("the dense reference uses 4–12 sites and at least one step")

    h, sparse_h, spins = ising_chain(n, args.field)
    center = (n - 4) // 2
    z = np.diag([1., -1.])
    observable = FirstDegreeMPO.from_local_terms(n, [
        MPOProductTerm(tuple(range(center, center + 4)), (z,) * 4),
    ]).to_mpo()
    observable_diag = spins[:, center:center + 4].prod(axis=1)
    step = ising_step(n, args.field, args.dt)
    dense_step = step.to_dense()
    initial = qtn.MPS_computational_state("0" * n, dtype="complex128")
    exact = initial.to_dense().ravel()
    e0 = -(n - 1) / n
    constrained = DensityFit(
        args.bond, density_weight=0., n_steps=40,
        density_tolerance=args.density_tolerance,
        expectation_constraints=[
            (h.scale(1 / n).to_mpo(), e0, args.energy_tolerance),
            (observable, None, args.observable_tolerance),
        ],
    )
    fits = {"global_fit": DensityFit(args.bond, density_weight=0., n_steps=0), "constrained": constrained}
    states = dict.fromkeys(fits, initial)
    patchwork = None
    if args.patchwork_csv:
        patchwork = np.loadtxt(args.patchwork_csv, delimiter=",", ndmin=2)
        np.testing.assert_array_equal(patchwork[:, 0], np.arange(1, args.steps + 1))
    paulis = (
        np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), z,
    )
    basis = np.stack([np.kron(np.kron(a, b), c) for a in paulis for b in paulis for c in paulis])

    def readout(vector):
        return float(np.vdot(vector, sparse_h @ vector).real / n), float(np.abs(vector) ** 2 @ observable_diag)

    for i in range(args.steps):
        exact = dense_step @ exact
        exact_energy, exact_value = readout(exact)
        exact_patches = patch_matrices(exact, n)
        row = dict(step=i + 1, t=(i + 1) * args.dt, exact_energy_drift=abs(exact_energy - e0),
                   exact_observable=exact_value)
        for name, fit in fits.items():
            states[name], info = fit.run(states[name], step, return_info=True)
            vector = states[name].to_dense().ravel()
            energy, value = readout(vector)
            row[name] = dict(
                energy_drift=abs(energy - e0), observable_error=abs(value - exact_value),
                patch_error=rms_patch_error(patch_matrices(vector, n) - exact_patches),
                infidelity=1 - abs(np.vdot(exact, vector)) ** 2,
            )
            if "constraints_met" in info:
                row[name].update(target_patch_error=info["density_error"],
                                 target_expectation_errors=info["expectation_errors"])
        if patchwork is not None:
            _, energy, value, *moments = patchwork[i]
            matrices = np.einsum("ip,pab->iab", np.reshape(moments, (n - 2, 64)), basis) / 8
            row["patchwork"] = dict(energy_drift=abs(energy - e0), observable_error=abs(value - exact_value),
                                    patch_error=rms_patch_error(matrices - exact_patches))
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
