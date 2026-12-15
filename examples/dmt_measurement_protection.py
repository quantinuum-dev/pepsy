"""Small CPU DMT example: selected vertical/diagonal RDMs and exact Z².

Run from the checkout with ``python examples/dmt_measurement_protection.py``.
Prints JSON; no files, figures or global dense density matrices are created.
"""

import argparse
from itertools import combinations
import json

import numpy as np
from threadpoolctl import threadpool_limits

from pepsy.operators import PauliMPO, compress_mpo_dmt, square_lattice_dmt_regions
from pepsy.tensors import OneDMap

try:
    from examples.mpo_dmt_benchmark import marginal, mixture, product_panel
except ModuleNotFoundError:
    from mpo_dmt_benchmark import marginal, mixture, product_panel


def collective_z2(n):
    """Bond-three (sum_i Z_i / n)^2 in raw Pauli coordinates."""
    return PauliMPO.collective_z_squared(n)


def run(square=3, region_size=3, chi=64, rank=96, method="optimized"):
    n = square**2
    mapper = OneDMap(square, square, mode="snake-row-major")
    _, sites = mapper.build()
    supports = [(sites[x, y], sites[x + 1, y]) for x in range(square - 1) for y in range(square)]
    supports += [(sites[x, y], sites[x + 1, y + 1]) for x in range(square - 1) for y in range(square - 1)]
    supports += [(sites[x + 1, y], sites[x, y + 1]) for x in range(square - 1) for y in range(square - 1)]
    regions = square_lattice_dmt_regions(square, square, region_size=region_size,
                                         mapper=mapper, required_supports=supports)
    initial, weights, local = mixture(n, rank, "complex128")
    observable = collective_z2(n)
    result, report = compress_mpo_dmt(
        initial, max_bond=chi, regions=regions, protected_observables=[observable],
        cutoff=0., truncation=method, max_refinement_sweeps=0, return_report=True,
    )
    z = np.diag([1., -1.])
    single = np.einsum("anij,ji->an", local, z).real
    expected = (n + weights @ (single.sum(axis=1)**2 - (single**2).sum(axis=1))) / n**2
    # Independently recover collective Z² from every output pair RDM.
    zz = np.kron(z, z)
    actual = (n + 2 * sum(np.trace(marginal(result, pair) @ zz) for pair in combinations(range(n), 2))) / n**2
    regional_error = max(np.linalg.norm(marginal(result, region) - product_panel(weights, local, region))
                         for region in regions)
    np.testing.assert_allclose(actual, expected, atol=3e-12, rtol=3e-12)
    assert regional_error < 3e-12
    return dict(square=square, region_size=region_size, selected_regions=len(regions),
                required_supports=len(supports), chi=chi, max_bond=result.max_bond(),
                expected_z2=float(expected), actual_z2_real=float(actual.real), actual_z2_imag=float(actual.imag),
                z2_error=float(abs(actual - expected)), max_selected_rdm_error=float(regional_error),
                reported_observable_errors=report.protected_observable_errors, truncation=method)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--square", type=int, default=3)
    parser.add_argument("--region-size", type=int, default=3)
    parser.add_argument("--chi", type=int, default=64)
    parser.add_argument("--rank", type=int, default=96)
    parser.add_argument("--method", choices=("protected-svd", "optimized"), default="optimized")
    args = parser.parse_args()
    if args.square < 2 or min(args.chi, args.rank, args.region_size) < 1:
        parser.error("square must be at least two and chi, rank and region size positive")
    with threadpool_limits(limits=1):
        print(json.dumps(run(args.square, args.region_size, args.chi, args.rank, args.method)))
