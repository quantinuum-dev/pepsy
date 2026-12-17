"""Independent sparse-Hamiltonian and RDM check for the 4x4 ITF run."""

import argparse
from collections import defaultdict
import csv
from itertools import combinations, product
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import quimb as qu
import quimb.tensor as qtn
from scipy.linalg import eigh
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import expm_multiply

from pepsy.operators import square_lattice_dmt_regions
from pepsy.optimizers import MpsOptimizer
from pepsy.tensors import OneDMap


L = 16
J = 1.0
H = 0.7
DT = 0.25
PERIODS = 20


def build_open_graph():
    sites = list(product(range(4), repeat=2))
    edges = [(a, b) for a, b in combinations(sites, 2) if sum(abs(x-y) for x, y in zip(a, b)) == 1]
    assert len(edges) == 24
    neighbors = defaultdict(set)
    for a, b in edges:
        neighbors[a].add(b)
        neighbors[b].add(a)
    assert sorted(len(neighbors[coord]) for coord in sites) == [2] * 4 + [3] * 8 + [4] * 4
    triples = [region for region in combinations(sites, 3)
               if sum(b in neighbors[a] for a, b in combinations(region, 2)) == 2]
    assert len(triples) == 52
    return sites, edges, triples


def sparse_ising(row_major_edges):
    """Use independent basis bit flips for X and spin products for ZZ."""
    basis = np.arange(1 << L, dtype=np.int32)
    masks = 1 << np.arange(L - 1, -1, -1, dtype=np.int32)
    spins = 1 - 2 * ((basis[None, :] & masks[:, None]) != 0)
    zz = diags(-J * sum(spins[i] * spins[j] for i, j in row_major_edges), format="csr")
    x = csr_matrix((
        np.full(L * basis.size, -H),
        (np.tile(basis, L), (basis[None, :] ^ masks[:, None]).reshape(-1)),
    ), shape=(basis.size, basis.size))
    assert x.nnz == L * basis.size
    return x, zz


def panels(state, regions):
    state = state.reshape((2,) * L)
    result = []
    for region in regions:
        complement = tuple(i for i in range(L) if i not in region)
        rho = np.tensordot(state, state.conj(), axes=(complement, complement)).reshape(8, 8)
        result.append(rho / np.trace(rho))
    return np.stack(result)


def square_root(rho):
    eigenvalues, eigenvectors = eigh(rho)
    return (eigenvectors * np.sqrt(np.clip(eigenvalues, 0, None))) @ eigenvectors.conj().T


def mean_fidelity(first, second):
    """Use eigenvalues of the PSD sandwich, independent of the benchmark SVD."""
    values = []
    for rho, sigma in zip(first, second):
        root = square_root(rho)
        sandwich = root @ sigma @ root
        spectrum = eigh((sandwich + sandwich.conj().T) / 2, eigvals_only=True)
        values.append(np.sqrt(np.clip(spectrum, 0, None)).sum() ** 2)
    return np.clip(values, 0, 1)


def load_results(output):
    data = {}
    for chi in (8, 32):
        with (output / f"period-{chi}-summary.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                data[chi, int(row["step"])] = row
    return data


def main():
    arguments = argparse.ArgumentParser(description=__doc__)
    arguments.add_argument("output", type=Path, help="Directory written by mps_rdm_fidelity_4x4.py")
    arguments.add_argument("--independent-gates", action="store_true")
    args = arguments.parse_args()
    started = perf_counter()
    sites, edges, triples = build_open_graph()
    mapper = OneDMap(4, 4, mode="snake-row-major")
    _, mapping = mapper.build()
    order = tuple(sites.index(site) for site in sorted(sites, key=mapping.__getitem__))
    inverse_order = tuple(np.argsort(order))
    regions = tuple(sorted(tuple(sorted(mapping[q] for q in triple)) for triple in triples))
    assert regions == square_lattice_dmt_regions(4, 4, mapper=mapper, region_size=3, periodic=False)

    x, zz = sparse_ising([(sites.index(a), sites.index(b)) for a, b in edges])
    hx_half = (-0.5j * DT) * x
    zz_full = (-1j * DT) * zz

    def sparse_strang(psi):
        psi = expm_multiply(hx_half, psi, traceA=0.)
        psi = expm_multiply(zz_full, psi, traceA=0.)
        return expm_multiply(hx_half, psi, traceA=0.)

    def row_to_snake(vector):
        return vector.reshape((2,) * L).transpose(order).reshape(-1)

    def snake_to_row(vector):
        return vector.reshape((2,) * L).transpose(inverse_order).reshape(-1)

    # Use Quimb's rotation gate convention independently of the benchmark's
    # matrix construction. The negative angles implement the negative signs.
    half = [(qu.Rx(-H * DT), (site,)) for site in range(L)]
    scheduled_edges = [((r, c), (r + dr, c + dc)) for r, c in sites
                       for dr, dc in ((1, 0), (0, 1)) if r + dr < 4 and c + dc < 4]
    assert set(scheduled_edges) == set(edges)
    pair_gate = qu.expm(1j * DT * J * qu.kron(qu.pauli("Z"), qu.pauli("Z")))
    pair = [(pair_gate, (mapping[a], mapping[b])) for a, b in scheduled_edges]
    independent_gates = half + pair + half
    from mps_rdm_fidelity_4x4 import build
    _, _, _, _, benchmark_gates, _, _, _ = build()
    for (check, support), (original, recorded_support) in zip(independent_gates, benchmark_gates, strict=True):
        assert support == recorded_support
        np.testing.assert_allclose(check, original, atol=2e-15, rtol=0.)
    gates = independent_gates if args.independent_gates else benchmark_gates
    initial = qtn.MPS_product_state([np.array([1., 1.], dtype=complex) / np.sqrt(2)] * L)
    dense = MpsOptimizer(initial, benchmark_gates, chi=1, mode="exact-batch")
    vector0 = np.full(2**L, 2**(-L / 2), dtype=complex)
    exact = vector0.copy()
    exact_panels = []
    state_error = []
    for _ in range(PERIODS):
        exact = sparse_strang(exact)
        dense.run()
        state_error.append(float(np.linalg.norm(row_to_snake(exact) - dense.to_dense().reshape(-1))))
        exact_panels.append(panels(row_to_snake(exact), regions))
    assert max(state_error) < 1e-11, state_error
    print(f"All {PERIODS} split-step statevectors agree. Max vector error {max(state_error):.3e}.", flush=True)

    continuous = expm_multiply((-1j * PERIODS * DT) * (x + zz), vector0, traceA=0.)
    continuous_rdm_error = np.linalg.norm(panels(row_to_snake(continuous), regions) - exact_panels[-1],
                                          axis=(-2, -1))
    print("Exact continuous-time statevector vs. exact Strang at t=5:",
          abs(np.vdot(continuous, exact))**2, np.sqrt(np.mean(continuous_rdm_error**2)), flush=True)

    rows = load_results(args.output)
    differences = {}
    for chi in (8, 32):
        opt = MpsOptimizer(initial, gates, chi=chi, mode="direct", contraction_opt="auto-hq")
        vector = vector0.copy()
        accumulated = np.ones(len(regions))
        accumulated_linear = np.ones(len(regions))
        max_f_diff = max_e_diff = max_trajectory_linear_diff = 0.
        for step, expected in enumerate(exact_panels, 1):
            next_exact_from_mps = row_to_snake(sparse_strang(snake_to_row(vector)))
            opt.run(cutoff=0., stabilize_unitary=True)
            vector = opt.to_dense().reshape(-1)
            vector = vector / np.linalg.norm(vector)
            approx_rdm = panels(vector, regions)
            target_rdm = panels(next_exact_from_mps, regions)
            accumulated *= mean_fidelity(approx_rdm, target_rdm)
            accumulated_linear *= 1 - np.linalg.norm(approx_rdm - target_rdm, axis=(-2, -1))
            direct = mean_fidelity(approx_rdm, expected)
            direct_errors = np.linalg.norm(approx_rdm - expected, axis=(-2, -1))
            original = rows[chi, step]
            max_f_diff = max(max_f_diff, abs(accumulated.mean() - float(original["product_mean"])),
                             abs(direct.mean() - float(original["trajectory_mean"])))
            max_e_diff = max(max_e_diff,
                             abs(np.sqrt(np.mean(direct_errors**2)) - float(original["exact_ref_frobenius_rms"])))
            max_trajectory_linear_diff = max(max_trajectory_linear_diff,
                                             abs(accumulated_linear.mean() - float(original["linear_product_mean"])))
        differences[chi] = dict(fidelity=max_f_diff, frobenius=max_e_diff, linear_product=max_trajectory_linear_diff)
        print(f"chi={chi} differences from recorded trajectories at the 20 checkpoints: {differences[chi]}.",
              flush=True)
        if not args.independent_gates:
            assert max_e_diff < 1e-8 and max_f_diff < 5e-7 and max_trajectory_linear_diff < 1e-8, differences
    results = dict(
        hamiltonian="H = -J sum_<ij> ZiZj - h sum_i Xi",
        J=J, h=H, edges=len(edges), regions=len(regions), max_statevector_diff=max(state_error),
        continuous_vs_strang_global_fidelity=float(abs(np.vdot(continuous, exact))**2),
        continuous_vs_strang_rdm_rms=float(np.sqrt(np.mean(continuous_rdm_error**2))),
        continuous_vs_strang_rdm_max=float(continuous_rdm_error.max()),
        initial_energy=float(np.vdot(vector0, (x + zz) @ vector0).real),
        continuous_final_energy=float(np.vdot(continuous, (x + zz) @ continuous).real),
        by_chi=differences, used_independent_gate_arrays=args.independent_gates,
        elapsed_seconds=perf_counter() - started,
    )
    output = "independent-gate-audit.json" if args.independent_gates else "audit.json"
    (args.output / output).write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
