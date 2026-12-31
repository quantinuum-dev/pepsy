"""Infinite-temperature spin transfer in a small open Heisenberg rectangle.

Compare native real Pauli DAOE with the undamped dense circuit. The dense
oracle is deliberately limited to nine sites by the shared geometry helper.
"""

import argparse
import json

import numpy as np
from scipy.linalg import expm

from pepsy.operators import PauliDampingMPO, PauliMPO, square_lattice_dmt_regions
from pepsy.optimizers import PauliDMT

if __package__:
    from . import dmt_heisenberg_lattice as spin
    from .dmt_ising_dynamics import Marginals, pauli_cores
else:
    import dmt_heisenberg_lattice as spin
    from dmt_ising_dynamics import Marginals, pauli_cores


def compare(
    *,
    shape=(2, 3),
    chi=16,
    steps=16,
    dt=0.4,
    gammas=(0.0, 0.03, 0.1),
    max_weight=3,
    truncation="protected-svd",
):
    """Measure C_i = Tr[Z_i Z_center(t)] / 2**N, including its sum rule."""
    if steps < 1 or not np.isfinite(dt) or dt <= 0:
        raise ValueError("steps and dt must be positive")
    sites, edges, _, center, _ = spin.geometry(*shape)
    n = len(sites)
    regions = square_lattice_dmt_regions(*shape, map_mode="snake-row-major", region_shape="L")
    h = sum(np.kron(p, p) for p in (spin.X, spin.Y, spin.Z)) / 4
    half = expm(-0.5j * dt * h)
    forward = [(half, edge) for edge in edges[:-1]]
    # The Strang queue is palindromic, hence its reverse has the same order.
    gates = [*forward, (expm(-1j * dt * h), edges[-1]), *reversed(forward)]
    basis = np.eye(4)[:, None, None, :]
    initial = PauliMPO.from_pauli_cores([basis[3 if i == center else 0] for i in range(n)])
    runs = []
    for gamma in gammas:
        # The conservative split kept the strict local checks in the 3x3
        # exchange test where the optimized split hit a precision limit.
        driver = PauliDMT(
            initial,
            gates,
            mode="heisenberg",
            variant="operator",
            truncation=truncation,
            regions=regions,
            max_bond=chi,
            check_regions=True,
            max_refinement_sweeps=0,
            cutoff=1.0e-12,
        )
        runs.append((driver, PauliDampingMPO(n, max_weight, gamma)))

    bits = np.arange(2**n)[None, :] >> np.arange(n - 1, -1, -1)[:, None]
    signs = 1 - 2 * (bits & 1)
    exact = np.diag(signs[center]).astype(complex)
    for step in range(1, steps + 1):
        for u, edge in gates:
            exact = spin.apply_density(exact, u.conj().T, edge, n)
        reference = signs @ np.diag(exact) / 2**n
        for driver, damping in runs:
            result = driver.run(daoe=damping, daoe_diagnostics=True)
            panels = Marginals(pauli_cores(result))
            profile = np.asarray([np.trace(spin.Z @ panels.region((i,))) for i in range(n)]) / 2**n
            yield dict(
                step=step,
                gamma=damping.gamma,
                profile_rms=float(np.linalg.norm(profile - reference) / np.sqrt(n)),
                sum_error=float(abs(profile.sum() - 1.0)),
                center=float(profile[center].real),
                reference_center=float(reference[center].real),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", nargs=2, type=int, default=(2, 3))
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--chi", type=int, default=16)
    parser.add_argument("--dt", type=float, default=0.4)
    parser.add_argument("--gammas", nargs="+", type=float, default=[0.0, 0.03, 0.1])
    parser.add_argument("--max-weight", type=int, default=3)
    parser.add_argument(
        "--truncation", choices=("protected-svd", "optimized"), default="protected-svd"
    )
    for record in compare(**vars(parser.parse_args())):
        print(json.dumps(record, allow_nan=False), flush=True)
