"""Compare one lossy PEPO update with and without regional DMT on a 4×4 lattice.

Run from the repository root with PYTHONPATH=src OPENBLAS_NUM_THREADS=1
python examples/pepo_dmt_ising_4x4_su.py.
"""

import json

import numpy as np
import quimb.tensor as qtn
from scipy.linalg import expm

from pepsy.operators import gate_simple
from pepsy.optimizers import PepoOptimizer
from pepo_dmt_ising_4x5 import pepo_density, vector_density, vector_gate


SHAPE = (4, 4)
PAIR = ((1, 1), (1, 2))
REGION = (*PAIR, (2, 1))
TOLERANCE = 1e-9


def weight_active_pair(state, gauges, sites):
    """Place full incident SU weights on the active pair and close the rest."""
    weighted = state.copy()
    remaining = dict(gauges)
    for site in sites:
        tensor = weighted[site]
        for index in tensor.inds:
            if index in remaining:
                tensor.multiply_index_diagonal_(index, remaining.pop(index))
    weighted.gauge_simple_insert(remaining)
    return weighted


def regauge_pair(state, gauges, fitted, sites):
    """Extract the active bond gauge from the fitted pair by an exact local SVD."""
    left_site, right_site = sites
    bond = state.bond(left_site, right_site)
    left_q, left_r = fitted[left_site].split(
        left_inds=None, right_inds=(bond,), method="qr", get="tensors",
    )
    right_l, right_q = fitted[right_site].split(
        left_inds=(bond,), method="lq", get="tensors",
    )
    u, values, vh = (left_r @ right_l).split(
        left_inds=qtn.bonds(left_q, left_r), method="svd", absorb=None,
        cutoff=0., renorm=0, bond_ind=bond, get="tensors",
    )
    updated = state.copy()
    for site, core in zip(sites, (left_q @ u, vh @ right_q)):
        for index in core.inds:
            if index != bond and index in gauges:
                # Preparation discards zero singular values, so the exterior
                # weights have an inverse on the stored support.
                core.multiply_index_diagonal_(index, 1. / gauges[index])
        tensor = updated[site]
        tensor.modify(data=core.transpose(*tensor.inds).data)
    return updated, {**gauges, bond: values.data}


def absorb_gauges(state, gauges):
    physical = state.copy()
    physical.gauge_simple_insert(gauges)
    return physical


def run():
    """Return independent exact-reference errors for the same lossy gate."""
    x = np.array([[0., 1.], [1., 0.]], dtype=complex)
    z = np.diag([1., -1.])
    dt, field, chi = .25, .7, 4
    x_half = expm(.5j * dt * field * x)
    zz = expm(1j * dt * np.kron(z, z))
    local = (np.eye(2) + x) / 2
    lx, ly = SHAPE
    state = qtn.PEPO_product_operator([[local] * ly for _ in range(lx)])
    sites = tuple(state.gen_site_coos())
    edges = tuple(tuple(sorted(edge)) for edge in state.gen_bond_coos())
    half_field = [(x_half, (site,)) for site in sites]
    schedule = half_field + [(zz, edge) for edge in edges] + half_field
    gauges = {}
    gate_simple(state, schedule, gauges=gauges, max_bond=chi, cutoff=1e-12,
                cutoff_mode="rel", renorm=False, smudge=0.)
    vector = np.full(2 ** len(sites), 2 ** (-len(sites) / 2), dtype=complex)
    for gate, where in schedule:
        vector = vector_gate(vector, gate, where, SHAPE)
    target_vector = vector_gate(vector, zz, PAIR, SHAPE)
    target = vector_density(target_vector, REGION, SHAPE)

    target_gauges = dict(gauges)
    exact = gate_simple(state, zz, PAIR, gauges=target_gauges, cutoff=1e-12,
                        cutoff_mode="rel", renorm=False, smudge=0., inplace=False)
    exact_bond = exact.bond_size(*PAIR)
    exact_panel = pepo_density(absorb_gauges(exact, target_gauges), REGION)
    np.testing.assert_allclose(exact_panel, target, atol=1e-12, rtol=0.)

    plain_gauges = dict(gauges)
    plain = gate_simple(state, zz, PAIR, gauges=plain_gauges, max_bond=chi, cutoff=0.,
                        renorm=False, smudge=0., inplace=False)
    weighted = weight_active_pair(state, gauges, PAIR)
    constrained = PepoOptimizer(
        weighted, [(zz, PAIR)], chi=chi, mode="dmt", regions=[REGION],
        dmt_tolerance=1e-11, dmt_max_map_elements=4_194_304,
        dmt_refine_method="als",
    )
    fitted = constrained.run()
    protected, protected_gauges = regauge_pair(state, gauges, fitted, PAIR)
    reweighted = weight_active_pair(protected, protected_gauges, PAIR)
    fitted_pair = fitted[PAIR[0]] @ fitted[PAIR[1]]
    reweighted_pair = (reweighted[PAIR[0]] @ reweighted[PAIR[1]]).transpose(*fitted_pair.inds)
    regauge_error = float(np.linalg.norm(reweighted_pair.data - fitted_pair.data))
    if regauge_error > 1e-12 * np.linalg.norm(fitted_pair.data):
        raise RuntimeError("Local gauge extraction changed the fitted pair")
    plain = absorb_gauges(plain, plain_gauges)
    protected = absorb_gauges(protected, protected_gauges)
    plain_panel = pepo_density(plain, REGION)
    protected_panel = pepo_density(protected, REGION)
    np.testing.assert_allclose(protected_panel, pepo_density(fitted, REGION), atol=1e-12, rtol=0.)

    plain_error = float(np.linalg.norm(plain_panel - target))
    protected_error = float(np.linalg.norm(protected_panel - target))
    if not (exact_bond > chi and plain.bond_size(*PAIR) == protected.bond_size(*PAIR) == chi
            and protected_error < TOLERANCE < plain_error):
        raise RuntimeError("Expected a lossy bond split with independently verified regional protection")

    def errors(candidate, panel):
        return {
            "bond": candidate.bond_size(*PAIR),
            "protected_L_error": float(np.linalg.norm(panel - target)),
            "max_nearest_neighbor_error": max(
                float(np.linalg.norm(pepo_density(candidate, edge)
                                     - vector_density(target_vector, edge, SHAPE)))
                for edge in edges
            ),
            "trace_error": float(abs(np.trace(panel) - 1)),
        }

    return {
        "shape": SHAPE, "boundary": "open", "dt": dt, "field": field,
        "preparation_gates": len(schedule), "updated_bond": PAIR,
        "protected_region": REGION, "untruncated_bond": exact_bond,
        "plain_SU": errors(plain, plain_panel),
        "protected_SU": errors(protected, protected_panel),
        "protected_map_relative_residual": constrained.get_step_records()[0]["max_density_residual"],
        "local_regauge_pair_error": regauge_error,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
