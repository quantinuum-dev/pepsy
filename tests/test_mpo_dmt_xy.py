"""Constrained Schmidt bounds for a U(1) XY cut with neutral degeneracies."""

from itertools import product

import numpy as np
import pytest

from pepsy.operators import compress_mpo_dmt
from pepsy.optimizers import MpoOptimizer
from pepsy.tensors import Fermion, ps_to_mpo

pytest.importorskip("symmray")


def _xy_target():
    f = Fermion(spinful=False, symmetry="U1", dtype="complex128")
    initial = ps_to_mpo(4, fermion=f, occupations=[1, 0, 1, 0])
    gates = []
    psi = np.zeros(16, dtype=complex)
    psi[0b1010] = 1
    for _ in range(3):
        for i, dt in ((0, 0.2), (2, 0.2), (1, 0.4), (0, 0.2), (2, 0.2)):
            angle = dt * (1 + 0.055 * i)
            gates.append((f.hopping_gate(-angle, t=1.0), (i, i + 1)))
            # Adjacent XY exchange, evaluated directly on spin amplitudes.
            view = psi.reshape(2**i, 4, -1)
            c, s = np.cos(angle), -1j * np.sin(angle)
            view[:, 1], view[:, 2] = (
                c * view[:, 1] + s * view[:, 2],
                s * view[:, 1] + c * view[:, 2],
            )
    rho = MpoOptimizer(initial, gates, chi=16, mode="dmt").run(
        progbar=False,
        fidelity_samples=0,
        dmt_regions=[(i,) for i in range(4)],
        dmt_truncation="paired-optimized",
        cutoff=1e-12,
    )
    return rho, np.outer(psi, psi.conj())


def _center(mpo):
    inds = [mpo.upper_ind(i) for i in range(4)] + [mpo.lower_ind(i) for i in reversed(range(4))]
    raw = mpo.contract(all, output_inds=inds, optimize="greedy").data.to_dense()
    return raw.transpose(0, 1, 7, 6, 2, 3, 5, 4).reshape(16, 16)


def _bounds(matrix):
    # Holding both half densities fixes one shared rank. Compare every
    # allocation of the remaining rank to q=0, q=+/-1 and q=+/-2.
    identity = np.eye(4).ravel()
    connected = matrix - np.outer(matrix @ identity, identity @ matrix)
    charge = np.subtract.outer([0, 1, 1, 2], [0, 1, 1, 2]).ravel()
    spectra = {
        q: np.linalg.svd(connected[np.ix_(charge == q, charge == -q)], compute_uv=False)
        for q in range(-2, 3)
    }
    costs = []
    for ranks in product(range(6), range(5), range(2)):
        rank = 1 + ranks[0] + 2 * (ranks[1] + ranks[2])
        error = sum(np.sum(s[ranks[abs(q)] :] ** 2) for q, s in spectra.items())
        costs.append((rank, np.sqrt(error)))
    return {cap: min(e for r, e in costs if r <= cap) for cap in range(4, 17)}


def test_neutral_tie_matches_exhaustive_hermitian_charge_allocation(monkeypatch):
    rho, exact = _xy_target()
    matrix = exact.reshape(4, 4, 4, 4).transpose(0, 2, 1, 3).reshape(16, 16)
    np.testing.assert_allclose(_center(rho), matrix, atol=1e-12, rtol=0)
    identity = np.eye(4).ravel()
    options = dict(
        regions=[(i,) for i in range(4)], cutoff=0, return_report=True, measure_errors=True
    )
    _, old = compress_mpo_dmt(rho, max_bond=5, truncation="paired-optimized", **options)
    bounds = _bounds(matrix)
    assert old.global_hs_error > bounds[5] + 0.03
    for cap, minimum in bounds.items():
        with monkeypatch.context() as guard:
            guard.setattr(type(rho[0].data), "to_dense", lambda *_: pytest.fail("densified MPO"))
            state, report = compress_mpo_dmt(
                rho, max_bond=cap, truncation="paired-stabilized", **options
            )
        actual = _center(state)
        assert state.max_bond() <= cap
        assert report.adjoint_defect < 1e-12
        assert report.max_local_rdm_error < 1e-12
        assert report.global_hs_error == pytest.approx(minimum, abs=1e-12)
        assert np.linalg.norm(matrix - actual) == pytest.approx(minimum, abs=1e-12)
        np.testing.assert_allclose(identity @ actual, identity @ matrix, rtol=0, atol=1e-12)
        np.testing.assert_allclose(actual @ identity, matrix @ identity, rtol=0, atol=1e-12)
        if cap in (5, 7):
            assert report.bond_reports[1].neutral_tie_resolved
