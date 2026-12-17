"""Compare accumulated and direct RDM fidelity on a 4×4 open Ising lattice."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import multiprocessing
from pathlib import Path
from time import perf_counter

import numpy as np
import quimb.tensor as qtn

from pepsy.operators import ClusterLattice, square_lattice_dmt_regions
from pepsy.optimizers import MpsOptimizer
from pepsy.tensors import OneDMap


SHAPE = (4, 4)
L = 16
DT = 0.25
J = 1.0
FIELD = 0.7


def build():
    mapper = OneDMap(*SHAPE, mode="snake-row-major")
    coords, positions = mapper.build()
    lattice = ClusterLattice.square(*SHAPE, cyclic=False)
    edges = tuple(tuple(positions[coord] for coord in edge) for edge in lattice.edges)
    regions = square_lattice_dmt_regions(*SHAPE, mapper=mapper, region_size=3, periodic=False)
    assert len(edges) == 24 and len(regions) == 52
    half_angle = FIELD * DT / 2
    half_gate = np.array([[np.cos(half_angle), 1j * np.sin(half_angle)],
                          [1j * np.sin(half_angle), np.cos(half_angle)]])
    zz_gate = np.diag(np.exp(1j * J * DT * np.array([1, -1, -1, 1])))
    half_gates = [(half_gate, (site,)) for site in range(L)]
    zz_gates = [(zz_gate, edge) for edge in edges]
    basis = np.arange(2**L, dtype=np.int32)
    bits = 1 - 2 * ((basis[None, :] >> np.arange(L - 1, -1, -1)[:, None]) & 1)
    phases = np.exp(1j * J * DT * np.stack([bits[a] * bits[b] for a, b in edges]))
    diagonal = np.prod(phases, axis=0)
    panels = tuple(region + tuple(i for i in range(L) if i not in region) for region in regions)
    shapes = tuple(
        "straight" if len({coords[i][0] for i in region}) == 1
        or len({coords[i][1] for i in region}) == 1 else "corner"
        for region in regions
    )

    def field_layer(vector):
        vector = vector.reshape((2,) * L)
        for site in range(L):
            leading = np.moveaxis(vector, site, 0)
            rotated = half_gate @ leading.reshape(2, -1)
            vector = np.moveaxis(rotated.reshape(leading.shape), 0, site)
        return vector.reshape(-1)

    def exact_period(vector):
        return field_layer(diagonal * field_layer(vector))

    def exact_bond(vector, bond):
        if bond == 0:
            vector = field_layer(vector)
        vector = phases[bond] * vector
        return field_layer(vector) if bond == len(edges) - 1 else vector

    bond_gates = [[gate] for gate in zz_gates]
    bond_gates[0] = half_gates + bond_gates[0]
    bond_gates[-1] += half_gates
    return regions, shapes, coords, panels, half_gates + zz_gates + half_gates, bond_gates, exact_period, exact_bond


def normalized(vector):
    vector = np.asarray(vector).reshape(-1)
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm == 0:
        raise FloatingPointError(f"Invalid statevector norm {norm:g}")
    return vector / norm


def dense_rdms(vector, panels):
    tensor = normalized(vector).reshape((2,) * L)
    rdms = []
    for axes in panels:
        window = tensor.transpose(axes).reshape(8, -1)
        rdms.append(window @ window.conj().T)
    return np.stack(rdms)


def mps_rdms(opt, regions):
    state = opt.p.copy()
    state.exponent = 0.0
    mapped = tuple(tuple(opt.position(site) for site in region) for region in regions)
    if hasattr(state, "compute_partial_traces_canonical"):
        matrices = state.compute_partial_traces_canonical(mapped, normalized=True, optimize="auto-hq", inplace=True)
        return np.stack([matrices[region] for region in mapped])
    # Quimb 1.15 exposes the single-region readout under its older name.
    info = {}
    return np.stack([
        state.partial_trace_to_dense_canonical(region, normalized=True, optimize="auto-hq", info=info)
        for region in mapped
    ])


def factors(rdms):
    np.testing.assert_allclose(np.trace(rdms, axis1=-2, axis2=-1), 1, atol=5e-12, rtol=0.)
    np.testing.assert_allclose(rdms, rdms.swapaxes(-2, -1).conj(), atol=5e-12, rtol=0.)
    values, vectors = np.linalg.eigh(rdms)
    if np.min(values) < -5e-12:
        raise FloatingPointError("A reduced density matrix has a negative eigenvalue.")
    values = np.where(values > 16 * np.finfo(float).eps, values, 0.)
    return vectors * np.sqrt(values)[..., None, :]


def fidelity(left, right):
    overlaps = left.swapaxes(-2, -1).conj() @ right
    result = np.linalg.svd(overlaps, compute_uv=False).sum(axis=-1)**2
    if np.max(result) > 1 + 5e-12:
        raise FloatingPointError("Uhlmann fidelity exceeded one beyond roundoff.")
    return np.clip(result, 0, 1)


def mps_run(job):
    chi, periods, cadence, output = job
    started = perf_counter()
    regions, shapes, coords, panels, gates, bond_gates, exact_period, exact_bond = build()
    state = qtn.MPS_product_state([np.array([1., 1.], dtype=complex) / np.sqrt(2)] * L)
    opt = MpsOptimizer(state, gates, chi=chi, mode="direct", contraction_opt="auto-hq")
    actual = exact = np.full(2**L, 2**(-L / 2), dtype=complex)
    product = np.ones(len(regions))
    linear_product = np.ones(len(regions))
    min_linear_factor = 1.0
    mean_product = 1.0
    summary = []
    raw = []
    for step in range(1, periods + 1):
        exact = exact_period(exact)
        exact_rdms = dense_rdms(exact, panels)
        exact_factors = factors(exact_rdms)
        if cadence == "period":
            local_rdms = dense_rdms(exact_period(actual), panels)
            local_factors = factors(local_rdms)
            opt.run(cutoff=0., stabilize_unitary=True)
            actual = normalized(opt.to_dense())
            rdms = mps_rdms(opt, regions)
            actual_factors = factors(rdms)
            local = fidelity(actual_factors, local_factors)
            product *= local
            linear_factor = 1 - np.linalg.norm(rdms - local_rdms, axis=(-2, -1))
            linear_product *= linear_factor
            min_linear_factor = min(min_linear_factor, float(linear_factor.min()))
            mean_product *= local.mean()
        else:
            # The field half-layers are exact local rotations. Group them
            # with the first or last ZZ gate at either end of the period.
            local_product = np.ones(len(regions))
            for bond, group in enumerate(bond_gates):
                local_rdms = dense_rdms(exact_bond(actual, bond), panels)
                local_factors = factors(local_rdms)
                opt.set_gates(group)
                opt.run(cutoff=0., stabilize_unitary=True)
                actual = normalized(opt.to_dense())
                rdms = dense_rdms(actual, panels)
                actual_factors = factors(rdms)
                local = fidelity(actual_factors, local_factors)
                local_product *= local
                linear_factor = 1 - np.linalg.norm(rdms - local_rdms, axis=(-2, -1))
                linear_product *= linear_factor
                min_linear_factor = min(min_linear_factor, float(linear_factor.min()))
                mean_product *= local.mean()
            local = local_product
            product *= local_product

        if step in (1, periods):
            # Independent dense/exact-contraction readout agreement.
            comparison = dense_rdms(actual, panels) if cadence == "period" else mps_rdms(opt, regions)
            np.testing.assert_allclose(rdms, comparison, atol=2e-11, rtol=0.)
        trajectory = fidelity(actual_factors, exact_factors)
        frobenius = np.linalg.norm(rdms - exact_rdms, axis=(-2, -1))
        delta = product - trajectory
        summary.append(dict(
            chi=chi, step=step, time=DT * step, cadence=cadence, max_bond=opt.p.max_bond(),
            product_mean=float(product.mean()), trajectory_mean=float(trajectory.mean()),
            product_of_means=float(mean_product), product_min=float(product.min()),
            trajectory_min=float(trajectory.min()), global_fidelity=float(abs(np.vdot(normalized(exact), actual))**2),
            exact_ref_frobenius_mean=float(frobenius.mean()),
            exact_ref_frobenius_rms=float(np.sqrt(np.mean(frobenius**2))),
            exact_ref_frobenius_max=float(frobenius.max()),
            linear_product_mean=float(linear_product.mean()),
            minimum_linear_factor=min_linear_factor,
            mean_delta=float(delta.mean()), mean_absolute_region_delta=float(abs(delta).mean()),
            min_region_delta=float(delta.min()), max_region_delta=float(delta.max()),
            regions_above=int(np.sum(delta > 1e-8)), regions_below=int(np.sum(delta < -1e-8)),
        ))
        raw.extend(dict(
            chi=chi, step=step, time=DT * step, cadence=cadence, shape=shape,
            logical_sites=" ".join(map(str, region)),
            coordinates=" ".join(f"({coords[i][0]},{coords[i][1]})" for i in region),
            local_step_fidelity=float(f), fidelity_product=float(p), trajectory_fidelity=float(t),
            exact_ref_frobenius=float(e), linear_product=float(linear),
        ) for region, shape, f, p, t, e, linear in zip(
            regions, shapes, local, product, trajectory, frobenius, linear_product
        ))
        if step in (1, periods) or step % 4 == 0:
            print(f"{cadence} chi={chi:2}, t={DT * step:.2f}: mean product={product.mean():.6f}, "
                  f"direct={trajectory.mean():.6f}, elapsed={perf_counter() - started:.1f}s", flush=True)
    for name, rows in (("summary", summary), ("regions", raw)):
        with (output / f"{cadence}-{chi}-{name}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return summary[-1]


def verify_stepper():
    _, _, _, _, gates, bond_gates, exact_period, exact_bond = build()
    reference = np.full(2**L, 2**(-L / 2), dtype=complex)
    one_period = exact_period(reference)
    per_bond = reference.copy()
    for bond in range(len(bond_gates)):
        per_bond = exact_bond(per_bond, bond)
    np.testing.assert_allclose(one_period, per_bond, atol=1e-13, rtol=0.)
    state = qtn.MPS_product_state([np.array([1., 1.], dtype=complex) / np.sqrt(2)] * L)
    opt = MpsOptimizer(state, gates, chi=1, mode="exact-batch")
    opt.run()
    np.testing.assert_allclose(one_period, opt.to_dense().reshape(-1), atol=1e-13, rtol=0.)
    print("The independent dense stepper agrees with Pepsy exact-batch.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--periods", type=int, default=20)
    parser.add_argument("--chis", type=int, nargs="+", default=[4, 8, 16, 32, 64])
    parser.add_argument("--bond-chis", type=int, nargs="*", default=[8, 32])
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    verify_stepper()
    jobs = [(chi, args.periods, "period", args.output) for chi in args.chis]
    jobs += [(chi, args.periods, "bond", args.output) for chi in args.bond_chis]
    (args.output / "manifest.json").write_text(json.dumps(dict(
        model="H = -J sum_nearest_neighbor ZZ - h sum X", shape=SHAPE, boundary="open",
        J=J, h=FIELD, dt=DT, periods=args.periods, chis=args.chis, bond_chis=args.bond_chis,
        initial_state="all |+>", map="snake-row-major", connected_region_size=3, regions=52,
        mps_mode="direct", cutoff=0, stabilize_unitary=True,
        reference="exact statevector of the same Strang circuit",
        fidelity="squared Uhlmann fidelity of individual trace-one RDMs",
    ), indent=2) + "\n")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        results = list(pool.map(mps_run, jobs))
    (args.output / "final.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
