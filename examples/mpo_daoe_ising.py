"""Compare DAOE with and without L-region DMT on a mapped 2D Ising circuit.

Run with one BLAS thread. The dense reference and readout are for small
systems only. Each row compares to the undamped circuit at the same depth.
"""

import argparse

import numpy as np

from pepsy.operators import PauliDampingMPO
from pepsy.optimizers import MpoOptimizer
from pepsy.tensors import OneDMap

if __package__:
    from .dmt_2d_dynamics import apply_density, problem
    from .dmt_ising_dynamics import partial_trace
else:
    from dmt_2d_dynamics import apply_density, problem
    from dmt_ising_dynamics import partial_trace


def compare(*, shape=(2, 3), steps=24, chi=16, dt=0.2, gammas=(0.0, 0.03, 0.1), max_weight=3):
    """Yield unnormalized physical errors after each complete Strang period."""
    if steps < 1 or chi < 1:
        raise ValueError("steps and chi must be positive")
    mapper = OneDMap(*shape, mode="snake-row-major")
    model = problem(*shape, dt, map_mode="snake-row-major")
    n = model["n"]
    reference = model["initial_density"]
    trajectories = []
    for protected in (False, True):
        for gamma in gammas:
            mode = "dmt" if protected else ("daoe" if gamma else "direct")
            opt = MpoOptimizer(
                model["initial"], model["gates"], chi=chi, mode=mode, contraction_opt="greedy"
            )
            options = dict(cutoff=1e-12, cutoff_mode="rel", fidelity_samples=0)
            if gamma:
                options["daoe"] = PauliDampingMPO(n, max_weight=max_weight, gamma=gamma)
            if protected:
                options.update(
                    dmt_regions=opt.dmt_lattice_regions(mapper, region_shape="L"),
                    dmt_check_regions=True,
                )
            trajectories.append((opt, options, gamma, protected))

    for step in range(1, steps + 1):
        for gate, sites in model["gates"]:
            reference = apply_density(reference, gate, sites, n)
        for opt, options, gamma, protected in trajectories:
            actual = np.asarray(opt.run(**options).to_dense())
            delta = actual - reference
            pairs = [np.linalg.norm(partial_trace(delta, pair, n)) for pair in model["edges"]]
            energy = np.einsum("ij,ji->", delta, model["hamiltonian"])
            yield dict(
                step=step,
                compression="L-DMT" if protected else "SVD",
                gamma=gamma,
                pair_rms=np.linalg.norm(pairs) / np.sqrt(len(pairs)),
                energy_error_per_site=abs(energy) / n,
                trace_error=abs(np.trace(actual) - 1),
                hs_norm=np.linalg.norm(actual),
                hermiticity=np.linalg.norm(actual - actual.conj().T),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", type=int, nargs=2, default=(2, 3))
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--chi", type=int, default=16)
    parser.add_argument("--dt", type=float, default=0.2)
    parser.add_argument("--gammas", nargs="+", type=float, default=[0.0, 0.03, 0.1])
    parser.add_argument("--max-weight", type=int, default=3)
    for index, row in enumerate(compare(**vars(parser.parse_args()))):
        if index == 0:
            print(*row)
        print(*row.values(), flush=True)


if __name__ == "__main__":
    main()
