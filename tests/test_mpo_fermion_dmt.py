"""Independent Fock-space references for native, charge-resolved MPO DMT."""

import numpy as np
import pytest
from scipy.linalg import expm

import pepsy
from pepsy.operators import compress_mpo_dmt
from pepsy.tensors import trace_mpo

pytest.importorskip("symmray")


def _physical_matrix(mpo):
    """Small oracle only. Contract input legs in reverse fermion order."""
    n = mpo.L
    inds = [mpo.upper_ind(i) for i in range(n)]
    inds += [mpo.lower_ind(i) for i in reversed(range(n))]
    raw = mpo.contract(all, output_inds=inds).data.to_dense()
    return raw.transpose(*range(n), *reversed(range(n, 2 * n))).reshape(4**n, 4**n)


def _hubbard(n, edge):
    """Explicit Jordan-Wigner hopping in the |0>, |u>, |d>, |ud> basis."""
    up, down = np.zeros((2, 4, 4))
    up[0, 1] = up[2, 3] = down[0, 2] = 1.0
    down[1, 3] = -1.0
    parity = np.diag([1.0, -1.0, -1.0, 1.0])

    def embed(op, i, odd):
        a = np.array([1.0])
        for j in range(n):
            a = np.kron(a, op if j == i else parity if odd and j < i else np.eye(4))
        return a

    def hopping(i, j):
        a = sum(embed(op, i, True).T @ embed(op, j, True) for op in (down, up))
        return -a - a.T

    onsite = [embed(np.diag([0.0, 0.0, 0.0, 2.0]), i, False) for i in range(n)]
    ham = sum(hopping(i, i + 1) for i in range(n - 1)) + sum(onsite)
    return ham, hopping(*edge), onsite[1]


def test_native_hubbard_replay_preserves_grading_and_jw_signs(monkeypatch):
    fermion = pepsy.Fermion(spinful=True, symmetry="U1U1")
    mpo = fermion.build_mpo([(0, 1), (1, 2)], L=3, t=1.0, U=2.0)
    gates = [
        (fermion.interaction_gate(0.15, U=2.0), (1,)),
        (fermion.hopping_gate(0.1, t=1.0), (2, 0)),
    ]
    ham, hop, interaction = _hubbard(3, (2, 0))
    np.testing.assert_allclose(_physical_matrix(mpo), ham, atol=1e-13)
    unitary = expm(-0.1j * hop) @ expm(-0.15j * interaction)

    def forbidden(*args, **kwargs):
        pytest.fail("MPO DMT converted a Symmray tensor to dense form")

    with monkeypatch.context() as guard:
        guard.setattr(type(mpo[0].data), "to_dense", forbidden)
        guard.setattr(type(mpo), "to_dense", forbidden)
        opt = pepsy.MpoOptimizer(mpo, gates=gates, chi=16, mode="dmt")
        out = opt.run(progbar=False, dmt_diagnostics=True, dmt_check_regions=True)
    np.testing.assert_allclose(_physical_matrix(out), unitary @ ham @ unitary.conj().T, atol=2e-13)
    assert len(opt.get_dmt_reports()) == len(gates)
    assert all(t.data.fermionic and t.data.charge == (0, 0) for t in out)
    assert out.max_bond() <= 16


def test_hubbard_truncation_preserves_all_neighbor_marginals_under_one_cap():
    fermion = pepsy.Fermion(spinful=True, symmetry="U1U1")
    edges = [(0, 1), (1, 2), (2, 3)]
    mpo = fermion.build_mpo(edges, L=4, t=1.0, U=2.0)
    gates = [(fermion.hopping_gate(0.1, t=1.0), (0, 3))]
    opt = pepsy.MpoOptimizer(mpo, gates=gates, chi=18, mode="dmt")
    out = opt.run(progbar=False, dmt_regions=edges, dmt_measure_errors=True, dmt_check_regions=True)
    ham, hop, _ = _hubbard(4, (0, 3))
    unitary = expm(-0.1j * hop)
    delta = _physical_matrix(out) - unitary @ ham @ unitary.conj().T
    assert np.linalg.norm(delta) > 1e-3
    (report,) = opt.get_dmt_reports()
    assert out.max_bond() <= 18 < max(report.original_bond_dimensions)
    assert report.relative_density_error < 1e-12
    assert report.global_hs_error == pytest.approx(np.linalg.norm(delta), abs=1e-12)
    assert report.rms_local_rdm_error <= report.max_local_rdm_error < 2e-12
    assert max(b.discarded_weight for b in report.bond_reports) > 1e-3
    for i, _ in edges:
        a, b = 4**i, 4 ** (2 - i)
        marginal = np.einsum("aibajb->ij", delta.reshape(a, 16, b, a, 16, b))
        np.testing.assert_allclose(marginal, 0.0, atol=2e-12)


@pytest.mark.parametrize("vacuum", [False, True])
def test_fock_density_hubbard_step_and_rank_deficient_target(vacuum):
    fermion = pepsy.Fermion(spinful=True, symmetry="U1U1")
    occupations = ((0, 0),) * 3 if vacuum else ((1, 0), (0, 1), (0, 0))
    mpo = pepsy.ps_to_mpo(3, fermion=fermion, occupations=occupations)
    gates = [
        (fermion.hopping_gate(0.2, t=1.0), (0, 1)),
        (fermion.interaction_gate(0.1, U=2.0), (1,)),
    ]
    opt = pepsy.MpoOptimizer(mpo, gates=gates, chi=1 if vacuum else 16, mode="dmt", inplace=True)
    out = opt.run(progbar=False, dmt_check_regions=True)
    _, hop, interaction = _hubbard(3, (0, 1))
    unitary = expm(-0.1j * interaction) @ expm(-0.2j * hop)
    state = unitary[:, 0 if vacuum else 16 + 2 * 4]
    assert out is mpo
    assert out.max_bond() <= opt.chi
    np.testing.assert_allclose(_physical_matrix(out), np.outer(state, state.conj()), atol=1e-13)


@pytest.mark.parametrize(
    "spinful,symmetry",
    [
        (False, "U1"),
        (False, "Z2"),
        (True, "U1"),
        (True, "Z2"),
        (True, "U1U1"),
        (True, "Z2Z2"),
    ],
)
def test_sector_cap_density_and_inplace_failure(spinful, symmetry):
    fermion = pepsy.Fermion(spinful=spinful, symmetry=symmetry)
    mpo = fermion.build_mpo({(0,): fermion.observable("number")}, L=3)
    gates = [(fermion.hopping_gate(0.1, t=1.0), (0, 2))]
    opt = pepsy.MpoOptimizer(mpo, gates=gates, chi=2, mode="dmt")
    out = opt.run(
        progbar=False, dmt_regions=[(0,), (1,), (2,)], dmt_check_regions=True, dmt_diagnostics=True
    )
    (report,) = opt.get_dmt_reports()
    assert report.relative_density_error < 1e-12
    assert out.max_bond() <= 2
    assert all(type(t.data) is type(mpo[0].data) for t in out)
    before = tuple(t.data for t in out)
    with pytest.raises(ValueError, match="protected budget"):
        compress_mpo_dmt(out, max_bond=1, inplace=True)
    assert all(t.data is data for t, data in zip(out, before))


def test_native_operator_and_explicit_capability_errors():
    fermion = pepsy.Fermion(spinful=False, symmetry="U1")
    mpo = fermion.build_mpo([(0, 1)], L=2, t=1.0, V=0.0)
    with pytest.raises(ValueError, match="nonzero trace"):
        compress_mpo_dmt(mpo, max_bond=4)
    opt = pepsy.MpoOptimizer(mpo, gates=[], chi=4)
    out, report = opt.compress_dmt(variant="operator", return_report=True)
    assert out is opt.p
    assert report.relative_density_error < 1e-12
    with pytest.raises(NotImplementedError, match="strict"):
        opt.compress_dmt(variant="operator", constraint_mode="relaxed")
    with pytest.raises(TypeError, match="Symmray"):
        pepsy.MpoOptimizer(mpo, gates=[(np.eye(2), (0,))], chi=4, mode="dmt").run(progbar=False)


def test_noncontiguous_hopping_survives_spinless_density_truncation():
    fermion = pepsy.Fermion(spinful=False, symmetry="U1")
    rho = pepsy.ps_to_mpo(5, fermion=fermion, occupations=(1, 0, 1, 0, 0))
    edges = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 4)]
    gates = fermion.strang_gate_stream(edges, dt=0.35, t=1.0, V=0.2)
    target = pepsy.MpoOptimizer(rho, gates=gates, chi=16, mode="dmt").run(progbar=False)
    hopping = fermion.hopping_operator()
    value = trace_mpo(target, hopping, (0, 4))
    assert abs(value) > 1e-4
    result, report = compress_mpo_dmt(
        target,
        max_bond=5,
        regions=[(0, 4)],
        return_report=True,
        measure_errors=True,
    )
    assert result.max_bond() <= 5 < target.max_bond()
    assert report.global_hs_error > 1e-2
    assert trace_mpo(result, hopping, (0, 4)) == pytest.approx(value, abs=1e-12)
    assert trace_mpo(result) == pytest.approx(1.0, abs=1e-12)
