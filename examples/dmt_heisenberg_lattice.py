"""CPU reference study for infinite-temperature spin transport on a small open grid."""

import argparse
import json
from pathlib import Path

import numpy as np
import quimb.tensor as qtn
from scipy.linalg import eigh, expm
from threadpoolctl import threadpool_limits

from pepsy.operators import square_lattice_dmt_regions
from pepsy.optimizers import MpoOptimizer
from pepsy.tensors import OneDMap

try:
    from examples.dmt_2d_dynamics import apply_density
    from examples.dmt_ising_dynamics import I, X, Y, Z, partial_trace
except ModuleNotFoundError:
    from dmt_2d_dynamics import apply_density
    from dmt_ising_dynamics import I, X, Y, Z, partial_trace


def geometry(lx, ly):
    """Map physical edges and connected triples in the same chain order."""
    if min(lx, ly) < 2 or lx * ly > 9:
        raise ValueError("The dense reference requires both sides >= 2 and at most nine sites.")
    mapper = OneDMap(lx, ly, mode="snake-row-major")
    coordinates, index = mapper.build()
    sites = tuple(coordinates[i] for i in range(lx * ly))
    edges = tuple((index[x, y], index[next_site]) for x, y in sites
                  for next_site in ((x + 1, y), (x, y + 1)) if next_site in index)
    triples = square_lattice_dmt_regions(lx, ly, mapper=mapper, kind="triples")
    center = index[lx // 2, ly // 2]
    rotation = tuple(index[lx - 1 - y, x] for x, y in sites) if lx == ly and lx % 2 else None
    return sites, edges, triples, center, rotation


def reference_hamiltonian(edges, z, basis):
    """Construct the exchange Hamiltonian directly in the bit basis."""
    h = np.zeros((basis.size, basis.size))
    for a, b in edges:
        h[basis, basis] += .25 * z[a] * z[b]
        unlike = basis[z[a] != z[b]]
        mask = (1 << (z.shape[0] - 1 - a)) | (1 << (z.shape[0] - 1 - b))
        h[unlike, unlike ^ mask] += .5
    return h


def measure(matrix, z, edges, rotation):
    n, dimension = z.shape
    current = (np.kron(X, Y) - np.kron(Y, X)) / 4
    profile = z @ np.diag(matrix) / dimension
    currents = np.asarray([
        np.einsum("ij,ji->", current if a < b else -current, partial_trace(matrix, (a, b), n)) / dimension
        for a, b in edges
    ])
    symmetry = float(np.max(abs(profile - profile[list(rotation)]))) if rotation is not None else None
    return profile, currents, symmetry


def study(shape, *, chis, dts, final_time, methods):
    """Compare truncation with the same circuit and with exact continuous time."""
    if min(chis) < 1 or not np.isfinite(final_time) or final_time <= 0:
        raise ValueError("Bond caps and final time must be positive.")
    sites, edges, triples, center, rotation = geometry(*shape)
    n = shape[0] * shape[1]
    dimension = 2**n
    basis = np.arange(dimension)
    z = 1 - 2 * ((basis[None, :] >> np.arange(n - 1, -1, -1)[:, None]) & 1)
    eigenvalues, vectors = eigh(reference_hamiltonian(edges, z, basis))
    exact_u = (vectors * np.exp(1j * final_time * eigenvalues)) @ vectors.T
    exact = (exact_u * z[center]) @ exact_u.conj().T
    exact_profile, exact_currents, exact_symmetry = measure(exact, z, edges, rotation)
    result = dict(
        shape=list(shape), final_time=final_time, initial_site=center,
        exact_c4_error=exact_symmetry, exact_profile=exact_profile.real.tolist(),
        exact_currents=exact_currents.real.tolist(), sites=list(sites), edges=edges, rows=[],
    )
    pair_h = (np.kron(X, X) + np.kron(Y, Y) + np.kron(Z, Z)) / 4
    for dt in dts:
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("Each positive timestep must divide the final time.")
        steps = round(final_time / dt)
        if steps < 1 or not np.isclose(final_time, steps * dt):
            raise ValueError("Each positive timestep must divide the final time.")
        half_step = expm(.5j * dt * pair_h)
        half = [(half_step, edge) for edge in edges[:-1]]
        gates = [*half, (expm(1j * dt * pair_h), edges[-1]), *reversed(half)]
        circuit = np.diag(z[center]).astype(complex)
        for _ in range(steps):
            for u, sites in gates:
                circuit = apply_density(circuit, u, sites, n)
        circuit_profile, circuit_currents, circuit_symmetry = measure(circuit, z, edges, rotation)
        for chi in chis:
            for method in methods:
                row = dict(method=method, chi=chi, dt=dt, completed_steps=0, reports=0,
                           lossy_updates=0, lossy_schur_splits=0, circuit_c4_error=circuit_symmetry)
                state = qtn.MPO_product_operator([Z.copy() if site == center else I.copy() for site in range(n)])
                opt = MpoOptimizer(state, [(u.T, sites) for u, sites in gates], chi=chi, mode="dmt",
                                   contraction_opt="greedy")
                try:
                    for _ in range(steps):
                        operator = opt.run(
                            dmt_variant="operator", dmt_regions=None if method == "chain" else triples,
                            dmt_truncation="optimized" if method == "optimized" else "paper",
                            dmt_check_regions=True, dmt_diagnostics=True, cutoff=0.,
                        )
                        reports = opt.get_dmt_reports()
                        row["reports"] += len(reports)
                        row["lossy_updates"] += sum(
                            any(bond.discarded_weight > 1e-10 for bond in report.bond_reports) for report in reports
                        )
                        row["lossy_schur_splits"] += sum(
                            bond.truncation_method.startswith("schur") and bond.discarded_weight > 1e-10
                            for report in reports for bond in report.bond_reports
                        )
                        row["completed_steps"] += 1
                except (ValueError, FloatingPointError) as exc:
                    row.update(status="failed", error=str(exc))
                else:
                    dense = operator.to_dense()
                    profile, currents, symmetry = measure(dense, z, edges, rotation)
                    row.update(
                        status="completed", max_bond=operator.max_bond(), c4_error=symmetry,
                        trace_drift=float(abs(np.trace(dense)) / dimension),
                        spin_drift=float(abs(profile.sum() - 1)),
                        profile_error_exact=float(np.max(abs(profile - exact_profile))),
                        profile_error_circuit=float(np.max(abs(profile - circuit_profile))),
                        circuit_profile_error_exact=float(np.max(abs(circuit_profile - exact_profile))),
                        current_error_exact=float(np.max(abs(currents - exact_currents))),
                        current_error_circuit=float(np.max(abs(currents - circuit_currents))),
                        profile=profile.real.tolist(), currents=currents.real.tolist(),
                    )
                result["rows"].append(row)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", action="append", nargs=2, type=int, metavar=("LX", "LY"))
    parser.add_argument("--chis", nargs="+", type=int, default=[24, 32])
    parser.add_argument("--dts", nargs="+", type=float, default=[.3, .15])
    parser.add_argument("--time", type=float, default=.6)
    parser.add_argument("--methods", nargs="+", choices=["chain", "lattice", "optimized"],
                        default=["chain", "lattice", "optimized"])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.chis) < 1 or not np.isfinite(args.time) or args.time <= 0:
        parser.error("Bond caps and final time must be positive.")
    with threadpool_limits(1):
        data = [study(shape, chis=args.chis, dts=args.dts, final_time=args.time, methods=args.methods)
                for shape in args.shape or [(3, 2), (3, 3)]]
    output = json.dumps(data, indent=2, allow_nan=False) + "\n"
    if args.output is None:
        print(output, end="")
    else:
        args.output.write_text(output)


if __name__ == "__main__":
    main()
