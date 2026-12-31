"""Real Pauli DMT with scheduled DAOE and local 2D statevector references.

Run with one BLAS thread. Print one JSON record per step and damping strength.
"""

import argparse
import json

import numpy as np

from pepsy.operators import PauliDampingMPO, PauliMPO, square_lattice_dmt_regions
from pepsy.optimizers import PauliDMT

if __package__:
    from . import dmt_2d_scaling as bench
else:
    import dmt_2d_scaling as bench


def _initial(model, alpha):
    cores = []
    for tensor in bench.ref.mpo_cores(model["initial"]):
        coefficients = np.einsum("abij,pji->abp", tensor, bench.ref.PAULIS) / 2
        if np.max(np.abs(coefficients.imag)) > 1.0e-13:
            raise ValueError("Expected a locally Hermitian product-mixture construction")
        cores.append(coefficients.real * np.array([1.0, alpha, alpha, alpha]))
    return PauliMPO.from_pauli_cores(cores)


def compare(
    *,
    shape=(3, 3),
    steps=12,
    chi=24,
    dt=0.2,
    gammas=(0.0, 0.03, 0.1),
    max_weight=3,
    interval=1,
    protection="L",
    map_mode="snake-row-major",
    alpha=1.0,
    check_regions=False,
    max_norm_ratio=None,
):
    """Replay field/ZZ/field periods. Gamma is the damping per full filter."""
    if steps < 1 or interval < 1:
        raise ValueError("steps and interval must be positive")
    model = bench.problem(*shape, dt, map_mode=map_mode)
    n = model["n"]
    edges = tuple(tuple(sorted(pair)) for pair in model["edges"])
    options = {"edges": dict(region_size=2), "L": dict(region_shape="L"), "triples": {}}
    regions = square_lattice_dmt_regions(*shape, map_mode=map_mode, **options[protection])
    fields = [(model["field_gate"], (site,)) for site in range(n)]
    gates = fields + model["gates"] + fields
    initial = _initial(model, alpha)
    runs = []
    for gamma in gammas:
        driver = PauliDMT(
            initial,
            gates,
            regions=regions,
            max_bond=chi,
            pauli_weight=alpha,
            cutoff=1.0e-12,
            max_refinement_sweeps=0,
            check_regions=check_regions,
        )
        runs.append((driver, PauliDampingMPO(n, max_weight, gamma)))

    psi, pure = model["psi"], model["pure_weight"]
    for step in range(1, steps + 1):
        psi = bench.vector_step(psi, model)
        reference = [
            pure * bench.ref.vector_marginal(psi, pair, n) + (1 - pure) * np.eye(4) / 4
            for pair in edges
        ]
        for driver, damping in runs:
            if step % interval == 0:
                state = driver.run(
                    daoe=damping, daoe_diagnostics=True, daoe_max_norm_ratio=max_norm_ratio
                )
            else:
                state = driver.run()
            cores = bench.ref.pauli_cores(state if alpha == 1 else driver.physical_state)
            panels = bench.ref.Marginals(cores)
            errors = [
                np.linalg.norm(panels.region(pair) - ideal) for pair, ideal in zip(edges, reference)
            ]
            row = dict(
                step=step,
                gamma=damping.gamma,
                pair_rms=float(np.linalg.norm(errors) / np.sqrt(len(edges))),
                peak_pair_error=float(max(errors)),
                trace_error=float(abs(panels.trace - 1)),
                hs_norm=bench.global_operator_norms(cores)["hs_norm"],
                protected_rank=driver.summary.max_protected_rank_cost,
                residual_budget=driver.summary.min_residual_rank_budget,
            )
            events = driver.get_daoe_reports()
            tail = slice(max_weight + 1, None)
            if events:
                (event,) = events
                row.update(
                    norm_before=event["norm_before"],
                    norm_filtered=event["norm_filtered"],
                    recompression_ratio=event["recompression_norm_ratio"],
                    high_weight_before=sum(event["weight_fractions_before"][tail]),
                    high_weight_after=sum(event["weight_fractions_after"][tail]),
                )
            else:
                row.update(high_weight_after=sum(driver.get_pauli_weight_fractions()[tail]))
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", type=int, nargs=2, default=(3, 3))
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--chi", type=int, default=24)
    parser.add_argument("--dt", type=float, default=0.2)
    parser.add_argument("--gammas", type=float, nargs="+", default=[0.0, 0.03, 0.1])
    parser.add_argument("--max-weight", type=int, default=3)
    parser.add_argument("--interval", type=int, default=1)
    parser.add_argument("--protection", choices=("edges", "L", "triples"), default="L")
    parser.add_argument("--map-mode", default="snake-row-major")
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--check-regions", action="store_true")
    parser.add_argument("--max-norm-ratio", type=float)
    for row in compare(**vars(parser.parse_args())):
        print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
