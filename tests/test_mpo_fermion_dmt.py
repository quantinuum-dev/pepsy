"""Independent Fock-space references for native, charge-resolved MPO DMT."""

import numpy as np
import pytest
from scipy.linalg import expm

import pepsy
from pepsy.operators import MajoranaMPO, PauliMPO, compress_mpo_dmt, prepare_dmt_observables
from pepsy.tensors import trace_mpo

pytest.importorskip("symmray")


def _physical_matrix(mpo):
    """Small oracle only. Contract input legs in reverse fermion order."""
    n = mpo.L
    inds = [mpo.upper_ind(i) for i in range(n)]
    inds += [mpo.lower_ind(i) for i in reversed(range(n))]
    raw = mpo.contract(all, output_inds=inds).data.to_dense()
    dim = np.prod(raw.shape[:n])
    return raw.transpose(*range(n), *reversed(range(n, 2 * n))).reshape(dim, dim)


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


@pytest.mark.parametrize("symmetry", ["U1", "U1U1", "Z2", "Z2Z2"])
def test_optimized_hop_allocates_connected_spectrum_across_charges(symmetry):
    f = pepsy.Fermion(spinful=True, symmetry=symmetry)
    source = pepsy.ps_to_mpo(2, fermion=f, occupations=[(1, 0), (0, 0)])
    gates = [(f.hopping_gate(0.23, t=1.0), (0, 1))]
    rho = pepsy.MpoOptimizer(source, gates=gates, chi=16, mode="dmt").run(progbar=False, cutoff=0.0)
    # With both one-site densities fixed, subtract their tensor product.
    # The Schur complement can spend chi - 1 on the global connected SVD.
    matrix = _physical_matrix(rho)
    center = matrix.reshape(4, 4, 4, 4).transpose(0, 2, 1, 3).reshape(16, 16)
    trace = np.eye(4).ravel()
    anchor = np.outer(center @ trace, trace @ center)
    spectrum = np.linalg.svd(center - anchor, compute_uv=False)
    for cap in (1, 2, 3, 4):
        out, report = compress_mpo_dmt(
            rho,
            max_bond=cap,
            cutoff=0.0,
            regions=[(0,), (1,)],
            truncation="optimized",
            return_report=True,
            measure_errors=True,
        )
        expected = np.linalg.norm(spectrum[cap - 1 :])
        actual = _physical_matrix(out)
        assert report.bond_reports[0].protected_rank_cost == 1
        assert report.max_local_rdm_error < 1e-13
        assert report.global_hs_error == pytest.approx(expected, abs=1e-13)
        assert np.linalg.norm(matrix - actual) == pytest.approx(expected, abs=1e-13)
        assert report.adjoint_defect == pytest.approx(
            np.linalg.norm(actual - actual.conj().T), abs=1e-13
        )
        if cap == 2:
            assert report.adjoint_defect > 0.1
        if cap == 3:
            np.testing.assert_allclose(actual, actual.conj().T, atol=1e-13)


@pytest.mark.parametrize(
    "regions,method,cap,cost",
    [
        (None, "protected-svd", 10, 8),
        (None, "optimized", 4, 4),
        (None, "optimized", 6, 4),
        ([(0, 1), (1, 2), (2, 3)], "optimized", 6, 4),
    ],
)
def test_lossy_fermion_cut_matches_pauli_spin_compression(regions, method, cap, cost):
    # Contiguous end marginals agree in Fock and Jordan-Wigner coordinates.
    # Only the middle cut is lossy. Choose caps away from spectral ties.
    f = pepsy.Fermion(spinful=False, symmetry="U1")
    source = pepsy.ps_to_mpo(4, fermion=f, occupations=[1, 0, 1, 0])
    edges = [(1, 2), (0, 3), (1, 0), (2, 3), (0, 2), (1, 3)]
    times = [0.32, 0.44, 0.12, 0.49, 0.27, 0.63]
    gates = [(f.hopping_gate(t, t=1.0), edge) for t, edge in zip(times, edges)]
    rho = pepsy.MpoOptimizer(source, gates=gates, chi=16, mode="dmt").run(
        progbar=False, cutoff=0.0, dmt_regions=[(i,) for i in range(4)]
    )
    matrix = _physical_matrix(rho)
    options = dict(max_bond=cap, cutoff=0.0, regions=regions, truncation=method)
    result, report = compress_mpo_dmt(rho, return_report=True, measure_errors=True, **options)
    spin = PauliMPO.from_dense(matrix).compress_dmt(**options)
    assert report.bond_reports[1].protected_rank_cost == cost
    assert report.global_hs_error > 0.1
    assert report.max_local_rdm_error < 1e-12
    np.testing.assert_allclose(_physical_matrix(result), spin.to_dense(), atol=1e-12, rtol=0)


def test_optimized_plaquette_preserves_both_triples_at_a_lossy_cut():
    f = pepsy.Fermion(spinful=True, symmetry="U1U1")
    initial = [(0, 0), (0, 1), (0, 1), (1, 0)]
    rho = pepsy.ps_to_mpo(4, fermion=f, occupations=initial)
    gates = [
        (f.hopping_gate(0.2, t=t), edge) for t, edge in [(-1, (2, 3)), (1, (0, 2)), (1, (1, 3))]
    ]
    opt = pepsy.MpoOptimizer(rho, gates=gates, chi=32, mode="dmt")
    opt.run(
        progbar=False,
        cutoff=1e-12,
        dmt_truncation="optimized",
        dmt_check_regions=True,
        dmt_measure_errors=True,
    )
    report = opt.get_dmt_reports()[-1]
    assert report.global_hs_error > 0.01
    assert report.max_local_rdm_error < 1e-13
    assert report.bond_reports[1].protected_rank_cost == 16


def test_difference_norm_allows_a_charge_pruned_at_one_endpoint_only():
    from pepsy.operators._symmetric_dmt import _difference_norm

    f = pepsy.Fermion(spinful=False, symmetry="U1")
    source = pepsy.ps_to_mpo(2, fermion=f, occupations=[1, 0])
    gates = [(f.hopping_gate(0.23, t=1.0), (0, 1))]
    rho = pepsy.MpoOptimizer(source, gates=gates, chi=4, mode="dmt").run(progbar=False, cutoff=0.0)
    other = rho.copy()
    site = other[1]
    axis = site.inds.index(other.bond(0, 1))
    data = site.data.phase_sync()
    indices = list(data.indices)
    sizes = dict(indices[axis].chargemap)
    del sizes[1]
    indices[axis] = indices[axis].copy_with(chargemap=sizes, subinfo=None)
    blocks = {k: v for k, v in data.blocks.items() if k[axis] != 1}
    site.modify(data=data.copy_with(indices=tuple(indices), blocks=blocks), left_inds=None)
    expected = np.linalg.norm(_physical_matrix(rho) - _physical_matrix(other))
    assert expected > 0.1
    assert _difference_norm(rho, other) == pytest.approx(expected, abs=1e-13)
    assert _difference_norm(other, rho) == pytest.approx(expected, abs=1e-13)


@pytest.mark.parametrize("symmetry", ["U1", "U1U1", "Z2", "Z2Z2"])
def test_paired_cut_keeps_whole_adjoint_groups(symmetry):
    f = pepsy.Fermion(spinful=True, symmetry=symmetry)
    occupations = [(1, 0), (0, 0)]
    source = pepsy.ps_to_mpo(2, fermion=f, occupations=occupations)
    gate = f.hopping_gate(0.23, t=1.0)
    for chi, rank in ((2, 1), (3, 3)):
        opt = pepsy.MpoOptimizer(source, gates=[(gate, (0, 1))], chi=chi, mode="dmt")
        out = opt.run(
            progbar=False,
            dmt_regions=[(0,), (1,)],
            dmt_truncation="paired",
            dmt_measure_errors=True,
            dmt_check_regions=True,
        )
        (report,) = opt.get_dmt_reports()
        (bond,) = report.bond_reports
        assert bond.truncation_method == "paired"
        assert bond.protected_rank_cost == 1
        assert out.max_bond() == rank
        assert report.global_hs_error > 1e-3
        assert report.max_local_rdm_error < 1e-13
        matrix = _physical_matrix(out)
        np.testing.assert_allclose(matrix, matrix.conj().T, atol=1e-13)
        assert trace_mpo(out, f.observable("number_u"), (1,)) == pytest.approx(np.sin(0.23) ** 2)
        assert trace_mpo(out) == pytest.approx(1.0)


@pytest.mark.parametrize("symmetry", ["U1", "U1U1"])
def test_paired_cut_recognizes_inverse_charges_after_spectral_drift(symmetry):
    f = pepsy.Fermion(spinful=True, symmetry=symmetry)
    source = pepsy.ps_to_mpo(2, fermion=f, occupations=[(1, 0), (0, 0)])
    gates = [(f.hopping_gate(0.23, t=1.0), (0, 1))]
    regions = [(0,), (1,)]
    rho = pepsy.MpoOptimizer(source, gates=gates, chi=16, mode="dmt").run(
        progbar=False, dmt_regions=regions, dmt_truncation="paired"
    )
    # Model accumulated roundoff by perturbing one coherence. The leading
    # charged singular values still correspond, but exceed the local gap
    # tolerance. Neither the cap nor a relative cutoff may split them.
    site = rho[0]
    axis = site.inds.index(rho.bond(0, 1))
    blocks = {
        key: block * (1 + 1e-10 if key[axis] > f.zero_charge else 1)
        for key, block in site.data.blocks.items()
    }
    site.modify(data=site.data.copy_with(blocks=blocks))
    for cap, cutoff, expected in ((2, 0.0, 1), (3, 0.0, 3), (4, 1 - 5e-11, 1), (4, 0.0, 4)):
        out = compress_mpo_dmt(
            rho, max_bond=cap, cutoff=cutoff, regions=regions, truncation="paired"
        )
        assert out.max_bond() == expected
        if expected == 1:
            a = _physical_matrix(out)
            np.testing.assert_allclose(a, a.conj().T, atol=1e-13)
        elif expected == 4:
            np.testing.assert_allclose(_physical_matrix(out), _physical_matrix(rho), atol=1e-13)


@pytest.mark.parametrize("symmetry", ["U1", "U1U1", "Z2", "Z2Z2"])
@pytest.mark.parametrize("chi", [6, 16])
def test_real_majorana_replay_and_native_hubbard_agree(symmetry, chi):
    f = pepsy.Fermion(spinful=True, symmetry=symmetry)
    occupations = [(1, 0), (0, 1), (0, 0)]
    gates = [
        (f.hopping_gate(0.23, t=1.0, peierls_angle=0.52), (0, 1)),
        (f.interaction_gate(0.31, U=4.0), (1,)),
        (f.hopping_gate(0.32, t=1.0, peierls_angle=0.22), (2, 0)),
        (f.hopping_gate(0.3, t=1.0), (1, 2)),
    ]
    native = pepsy.ps_to_mpo(3, fermion=f, occupations=occupations)
    opt = pepsy.MpoOptimizer(native, gates=gates, chi=chi, mode="dmt")
    out = opt.run(progbar=False, dmt_regions=[(0,), (1,), (2,)], dmt_truncation="paired")
    matrix = _physical_matrix(out)
    np.testing.assert_allclose(matrix, matrix.conj().T, atol=1e-13)
    initial = state = MajoranaMPO(f, occupations)
    for gate, where in gates:
        state = state.apply_gate_dmt(gate, where, max_bond=chi)
    assert initial.expectation(f.observable("number_u"), (0,)) == pytest.approx(1.0)
    assert state.symmetry == ("Z2Z2" if symmetry in {"U1U1", "Z2Z2"} else "Z2")
    assert all(b.dtype == np.float64 for t in state.coefficients for b in t.data.blocks.values())
    assert all(state.coefficients.phys_dim(i) == 16 for i in range(3))
    assert state.coefficients.max_bond() <= chi
    assert state.trace() == pytest.approx(1.0, abs=1e-13)
    for op, where in (
        (f.observable("number_u"), (0,)),
        (f.hopping_operator(peierls_angle=0.45), (2, 0)),
        (f.hopping_operator(), (1, 2)),
        (f.eta_pair_operator(), (0, 1)),
    ):
        np.testing.assert_allclose(
            state.expectation(op, where), trace_mpo(out, op, where), rtol=0, atol=1e-12
        )
    # Single-site protection can erase a real pair signal at small chi.
    pair = state.expectation(f.eta_pair_operator(), (0, 1))
    assert pair == pytest.approx(-0.04267375045604334 if chi == 16 else 0.0, abs=1e-12)


@pytest.mark.parametrize("spinful", [True, False])
def test_paired_protection_of_distant_correlations_during_lossy_split(spinful):
    f = pepsy.Fermion(spinful=spinful, symmetry="U1")
    occupations = [(1, 0), (0, 1)] * 2 if spinful else [1, 0] * 2
    gate = f.hopping_gate(0.31, t=1.0, peierls_angle=0.21)
    gates = [(gate, w) for w in ((0, 1), (2, 3), (1, 2), (3, 0))]
    source = pepsy.ps_to_mpo(4, fermion=f, occupations=occupations)
    exact = pepsy.MpoOptimizer(source, gates=gates, chi=256, mode="dmt").run(progbar=False)
    op = f.eta_pair_operator() if spinful else f.hopping_operator(peierls_angle=0.4)
    reference = trace_mpo(exact, op, (0, 3))
    assert abs(reference) > 0.1
    regions = [(0, 3)]
    cap = 18 if spinful else 5
    native, report = compress_mpo_dmt(
        exact,
        max_bond=cap,
        regions=regions,
        truncation="paired",
        return_report=True,
        measure_errors=True,
    )
    state = MajoranaMPO(f, occupations)
    for g, where in gates[:-1]:
        state = state.apply_gate_dmt(g, where, max_bond=256)
    state = state.apply_gate_dmt(*gates[-1], max_bond=cap, regions=regions)
    assert report.global_hs_error > 0.4
    assert state.compression_report.bond_reports[1].discarded_weight > 0.4
    assert max(state.coefficients.max_bond(), native.max_bond()) <= cap
    assert trace_mpo(native, op, (0, 3)) == pytest.approx(reference, abs=1e-12)
    assert state.expectation(op, (0, 3)) == pytest.approx(reference, abs=1e-12)


def test_paired_and_majorana_reject_incompatible_inputs():
    f = pepsy.Fermion(spinful=False, symmetry="U1")
    source = pepsy.ps_to_mpo(3, fermion=f, occupations=(1, 0, 1))
    with pytest.raises(ValueError, match="explicit sites or pairs"):
        compress_mpo_dmt(source, max_bond=3, regions=[(0, 1, 2)], truncation="paired")
    with pytest.raises(ValueError, match="density"):
        compress_mpo_dmt(
            source, max_bond=3, regions=[(0,)], variant="operator", truncation="paired"
        )
    state = MajoranaMPO(f, (1, 0, 1))
    with pytest.raises(TypeError, match="neutral"):
        state.apply_gate_dmt(np.eye(4), (0, 1), max_bond=3)
    with pytest.raises(ValueError, match="distinct"):
        state.apply_gate_dmt(f.hopping_gate(0.2, t=1.0), (1, 1), max_bond=3)


@pytest.mark.parametrize("symmetry", ["U1", "U1U1", "Z2", "Z2Z2"])
def test_paired_optimized_uses_spare_slot_for_neutral_correlation(symmetry):
    f = pepsy.Fermion(spinful=True, symmetry=symmetry)
    source = pepsy.ps_to_mpo(2, fermion=f, occupations=[(1, 0), (0, 0)])
    opt = pepsy.MpoOptimizer(source, [(f.hopping_gate(0.23, t=1.0), (0, 1))], chi=2, mode="dmt")
    out = opt.run(
        progbar=False,
        dmt_regions=[(0,), (1,)],
        dmt_truncation="paired-optimized",
        dmt_measure_errors=True,
    )
    (report,) = opt.get_dmt_reports()
    (bond,) = report.bond_reports
    assert bond.truncation_method == "paired-optimized"
    assert bond.protected_rank_cost == 1
    assert out.max_bond() == 2
    assert report.max_local_rdm_error < 1e-13
    assert report.adjoint_defect < 1e-13
    # One spare direction cannot store both coherences. The joint
    # occupation therefore fits exactly, even though hopping is lost.
    rho = _physical_matrix(out)
    np.testing.assert_allclose(rho, np.diag(np.diag(rho)), atol=1e-13)
    np.testing.assert_allclose(
        np.sort(np.diag(rho).real)[-2:], [np.sin(0.23) ** 2, np.cos(0.23) ** 2], atol=1e-13
    )
    assert report.global_hs_error == pytest.approx(np.sin(0.46) / np.sqrt(2))


@pytest.mark.parametrize("method", ["paired-optimized", "paired-stabilized"])
def test_paired_optimized_adjoint_check_before_writeback(method):
    f = pepsy.Fermion(spinful=False, symmetry="U1")
    rho = pepsy.ps_to_mpo(2, fermion=f, occupations=(1, 0))
    rho[0].modify(data=1j * rho[0].data)
    before = tuple(t.data for t in rho)
    options = dict(max_bond=2, truncation=method, return_report=True)
    with pytest.raises(FloatingPointError, match="adjoint defect"):
        compress_mpo_dmt(rho, **options, inplace=True)
    assert all(t.data is initial for t, initial in zip(rho, before))
    with pytest.warns(RuntimeWarning, match="adjoint"):
        _, report = compress_mpo_dmt(rho, **options, preservation_check="warn")
    assert report.adjoint_defect == pytest.approx(2)
    assert report.adjoint_correction_norm is None
    assert "adjoint" in report.preservation_errors[0]
    _, report = compress_mpo_dmt(rho, **options, preservation_check="off")
    assert report.adjoint_defect is None
    assert not report.preservation_errors
    with pytest.raises(ValueError, match="density"):
        compress_mpo_dmt(rho, **options, variant="operator")


def test_stabilization_is_bounded_and_cannot_change_protected_hopping():
    f = pepsy.Fermion(spinful=False, symmetry="U1", dtype="complex128")
    source = pepsy.ps_to_mpo(2, fermion=f, occupations=[1, 0])
    gates = [(f.hopping_gate(0.23, t=1.0), (0, 1))]
    rho = pepsy.MpoOptimizer(source, gates, chi=4, mode="dmt").run(progbar=False)
    site = rho[0]
    a, b = site.inds.index(rho.upper_ind(0)), site.inds.index(rho.lower_ind(0))
    blocks = {
        k: v * (1 + 1e-9 if (k[a], k[b]) == (1, 0) else 1) for k, v in site.data.blocks.items()
    }
    site.modify(data=site.data.copy_with(blocks=blocks))
    options = dict(max_bond=3, regions=[(0,), (1,)], return_report=True, measure_errors=True)
    raw, initial = compress_mpo_dmt(rho, truncation="paired-optimized", **options)
    assert 1e-10 < initial.adjoint_defect < 1e-8
    out, result = compress_mpo_dmt(rho, truncation="paired-stabilized", **options)
    assert out.max_bond() == 3
    assert result.global_hs_error > 0.09
    assert result.adjoint_defect < 1e-13
    assert result.max_local_rdm_error < 1e-13
    assert len(result.correction_bond_reports) == 1
    delta = np.linalg.norm(_physical_matrix(raw) - _physical_matrix(out))
    assert result.adjoint_correction_norm == pytest.approx(delta, abs=1e-14)
    assert delta == pytest.approx(initial.adjoint_defect / 2, abs=1e-14)
    # The injected skew is visible in the complex hopping expectation.
    # An average that would erase this requested signal must be rejected.
    hop = f.build_mpo({(0, 1): f.hopping_operator()}, L=2)
    kept, report = compress_mpo_dmt(
        rho,
        truncation="paired-stabilized",
        protected_observables=[hop],
        observable_side="adaptive",
        **options,
    )
    assert report.adjoint_correction_norm is None
    assert not report.correction_bond_reports
    assert report.protected_observable_errors[0] < 1e-13
    np.testing.assert_allclose(_physical_matrix(kept), _physical_matrix(raw), atol=1e-14)


def test_paired_budget_mixes_pairs_and_small_resolved_neutral_directions():
    from pepsy.operators._symmetric_dmt import _allocate

    f = pepsy.Fermion(spinful=False, symmetry="U1")
    symmetry = f.hopping_gate(0.1, t=1.0).symmetry
    scores = [(1.0, (1, 1)), (1.0, (-1, -1)), (1e-10, (0, 0)), (1e-11, (0, 0))]
    for cap, cutoff, expected in [(1, 0, 1), (3, 0, 1), (3, 1e-9, 0)]:
        ranks = _allocate(scores, cap, cutoff, "rel", 0.0, symmetry=symmetry, optimize_pairs=True)
        assert ranks[0, 0] == expected
        assert ranks[1, 1] == ranks[-1, -1] == int(cap > 1)


def test_adjoint_retry_rebuilds_from_target_when_odd_pair_nearly_degenerate():
    f = pepsy.Fermion(spinful=False, symmetry="Z2")
    source = pepsy.ps_to_mpo(2, fermion=f, occupations=[1, 0])
    gates = [(f.hopping_gate(0.23, t=1.0), (0, 1))]
    rho = pepsy.MpoOptimizer(source, gates, chi=4, mode="dmt").run(progbar=False)
    # In Z2 the two coherences share one sector. Perturbing one of them
    # below the input Hermiticity tolerance can still split the pair.
    site = rho[0]
    a, b = site.inds.index(rho.upper_ind(0)), site.inds.index(rho.lower_ind(0))
    blocks = {
        key: block * (1.0 + 1e-8 if (key[a], key[b]) == (1, 0) else 1)
        for key, block in site.data.blocks.items()
    }
    site.modify(data=site.data.copy_with(blocks=blocks))
    options = dict(
        max_bond=2,
        regions=[(0,), (1,)],
        truncation="paired-optimized",
        return_report=True,
        measure_errors=True,
    )
    _, raw = compress_mpo_dmt(rho, preservation_check="off", **options)
    assert raw.adjoint_defect > 0.3
    assert not raw.adjoint_retry
    out, report = compress_mpo_dmt(rho, **options)
    assert report.adjoint_retry
    assert report.adjoint_defect < 1e-13
    assert report.max_local_rdm_error < 1e-13
    assert out.max_bond() == 2
    original = _physical_matrix(rho)
    np.testing.assert_allclose(_physical_matrix(out), np.diag(np.diag(original)), atol=1e-13)
    assert report.global_hs_error == pytest.approx(np.linalg.norm(original - _physical_matrix(out)))


def _four_site_target(spinful, symmetry=None):
    f = pepsy.Fermion(spinful=spinful, symmetry=symmetry or ("U1U1" if spinful else "U1"))
    occupations = [(1, 0), (0, 1)] * 2 if spinful else [1, 0] * 2
    source = pepsy.ps_to_mpo(4, fermion=f, occupations=occupations)
    gates = [
        (f.hopping_gate(t, t=1.0, peierls_angle=0.31), edge)
        for t, edge in zip((0.23, 0.51, 0.52, 0.48), ((0, 1), (2, 3), (1, 2), (3, 0)))
    ]
    opt = pepsy.MpoOptimizer(source, gates, chi=256, mode="dmt")
    return f, opt.run(cutoff=0.0, dmt_regions=[(i,) for i in range(4)], progbar=False)


@pytest.mark.parametrize("selection", ["min_cover", "rank_aware"])
def test_native_region_cover_shares_noncontiguous_endpoint(selection):
    _, rho = _four_site_target(False)
    options = dict(max_bond=4, regions=[(0, 3), (1, 3)], truncation="paired-optimized")
    with pytest.raises(ValueError, match="protected budget of 7"):
        compress_mpo_dmt(rho, **options)
    out, report = compress_mpo_dmt(
        rho, **options, region_selection=selection, measure_errors=True, return_report=True
    )
    assert out.max_bond() == report.bond_reports[1].protected_rank_cost == 4
    assert report.global_hs_error > 0.5
    assert report.max_local_rdm_error < 1e-13
    assert report.adjoint_defect < 1e-13


@pytest.fixture(scope="module")
def hopping_and_pairing():
    f, rho = _four_site_target(True)
    ops = (
        f.hopping_operator(spin="up", peierls_angle=1.1),
        f.eta_pair_operator(coefficient=0.8 + 0.1j),
    )
    return rho, ops, [f.build_mpo({(0, 3): op}, L=4) for op in ops]


@pytest.mark.parametrize("side", ["auto", "left", "right", "both", "scalar"])
def test_native_prepared_hopping_and_pair_transfer(hopping_and_pairing, side, monkeypatch):
    rho, ops, observables = hopping_and_pairing
    targets = [trace_mpo(rho, op, (0, 3)) for op in ops]
    assert min(map(abs, targets)) > 0.09
    # Duplicate a row to require a rank-revealing scalar solve.
    prepared = prepare_dmt_observables([*observables, observables[0]])

    def forbidden(*args, **kwargs):
        pytest.fail("Densified native observable protection")

    with monkeypatch.context() as guard:
        guard.setattr(type(rho[0].data), "to_dense", forbidden)
        out, report = compress_mpo_dmt(
            rho,
            max_bond=16,
            regions=(),
            truncation="paired-optimized",
            protected_observables=prepared,
            observable_side=side,
            measure_errors=True,
            return_report=True,
        )
    assert out.max_bond() <= 16
    assert report.global_hs_error > 0.3
    assert report.adjoint_defect < 1e-12
    assert len(report.protected_observable_errors) == 3
    assert max(report.protected_observable_errors) < 1e-12
    assert trace_mpo(out) == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(
        [trace_mpo(out, op, (0, 3)) for op in ops], targets, atol=1e-12, rtol=0
    )
    delta = _physical_matrix(rho) - _physical_matrix(out)
    assert report.global_hs_error == pytest.approx(np.linalg.norm(delta), abs=1e-12)


def test_native_scalar_failure_preserves_input(hopping_and_pairing):
    rho, _, observables = hopping_and_pairing
    initial = tuple(t.data for t in rho)
    with pytest.raises(FloatingPointError, match="scalar observable constraints"):
        compress_mpo_dmt(
            rho,
            max_bond=1,
            regions=(),
            protected_observables=observables,
            observable_side="scalar",
            truncation="paired-optimized",
            inplace=True,
        )
    assert all(t.data is data for t, data in zip(rho, initial))
    f = pepsy.Fermion(spinful=True, symmetry="U1U1")
    short = f.build_mpo({(0, 1): f.eta_pair_operator()}, L=2)
    with pytest.raises(ValueError, match="same open chain"):
        compress_mpo_dmt(rho, max_bond=4, protected_observables=[short])
    with pytest.raises(ValueError, match="observable_side"):
        compress_mpo_dmt(rho, max_bond=4, observable_side="unknown")


@pytest.mark.parametrize("side", ["both", "scalar"])
def test_native_snapshot_with_extreme_reciprocal_gauges(hopping_and_pairing, side):
    rho, ops, observables = hopping_and_pairing
    state, op = rho.copy(), observables[0].copy()
    # Even when the state's physical discarded weight underflows, the
    # protected expectation is finite and requires a scalar correction.
    state.exponent, op.exponent = -400, 400
    # Both unbalanced half-chain products leave floating-point range.
    for i, factor in enumerate((1e-260, 1e-260, 1e260, 1e260)):
        op[i].modify(data=op[i].data * factor)
    snapshot = prepare_dmt_observables(op)
    for block in op[0].data.blocks.values():
        block.fill(0)
    out, report = compress_mpo_dmt(
        state,
        max_bond=16,
        regions=(),
        truncation="paired-optimized",
        protected_observables=snapshot,
        observable_side=side,
        return_report=True,
    )
    expected = trace_mpo(rho, ops[0], (0, 3))
    assert out.exponent == -400
    out.exponent = 0
    assert trace_mpo(out, ops[0], (0, 3)) == pytest.approx(expected, abs=1e-12)
    assert report.protected_observable_errors[0] < 1e-12


@pytest.mark.parametrize("symmetry", ["U1U1", "U1", "Z2Z2", "Z2"])
def test_adaptive_currents_keep_opposite_signals_and_next_hop(symmetry, monkeypatch):
    f, rho = _four_site_target(True, symmetry)
    edge = (3, 0)
    operators = [
        f.hopping_operator(spin="up", peierls_angle=np.pi / 2),
        f.hopping_operator(spin="down", peierls_angle=np.pi / 2),
        f.eta_pair_operator(coefficient=0.8 + 0.1j),
    ]
    refs = [trace_mpo(rho, op, edge) for op in operators]
    # A spin-summed current alone could lose both currents in this state.
    assert refs[0] == pytest.approx(-refs[1], abs=1e-12)
    assert min(map(abs, refs)) > 0.1
    observables = [f.build_mpo({edge: op}, L=4) for op in operators]

    def forbidden(*args, **kwargs):
        pytest.fail("Native adaptive DMT densified a graded tensor")

    with monkeypatch.context() as guard:
        guard.setattr(type(rho[0].data), "to_dense", forbidden)
        out, report = compress_mpo_dmt(
            rho,
            max_bond=7,
            regions=[(i,) for i in range(4)],
            truncation="paired-optimized",
            protected_observables=observables,
            observable_side="adaptive",
            return_report=True,
            measure_errors=True,
        )
    assert all(t.data.fermionic and t.data.charge == f.zero_charge for t in out)
    assert report.max_local_rdm_error < 1e-12
    assert report.adjoint_defect < 1e-12
    assert report.global_hs_error > 0.5
    assert out.max_bond() == 7
    assert (0, 1, 2) in [r.active_observable_indices for r in report.bond_reports]
    assert max(r.protected_rank_cost for r in report.bond_reports) == 7
    np.testing.assert_allclose(
        [trace_mpo(out, op, edge) for op in operators], refs, atol=1e-12, rtol=0
    )
    # One-site occupations after the next real hop depend only on the
    # previous occupations and their respective currents. Compare to
    # independent physical matrix evolution in the standard Fock basis.
    if symmetry == "U1U1":
        unitary = expm(-0.17j * _hubbard(4, edge)[1])
        exact = unitary @ _physical_matrix(rho) @ unitary.conj().T
        gate = f.hopping_gate(0.17, t=1.0)
        final = pepsy.MpoOptimizer(out, [(gate, edge)], chi=7, mode="dmt").run(
            dmt_regions=[(i,) for i in range(4)],
            dmt_truncation="paired-optimized",
            progbar=False,
        )
        prob = np.diag(exact).reshape((4,) * 4)
        for i in edge:
            local = prob.sum(axis=tuple(j for j in range(4) if j != i))
            for name, spin in (("number_up", 1), ("number_down", 2)):
                assert trace_mpo(final, f.observable(name), i) == pytest.approx(
                    local[spin] + local[3], abs=1e-12
                )


def test_native_schedule_uses_execution_support_and_rechecks_each_target():
    f = pepsy.Fermion(spinful=True, symmetry="U1U1")
    source = pepsy.ps_to_mpo(3, fermion=f, occupations=[(1, 0), (0, 1), (0, 1)])
    gates = [
        (f.hopping_gate(0.3, t=1.0), (2, 0)),
        (f.interaction_gate(0.1, U=2.0), (0,)),
        (f.hopping_gate(0.4, t=1.0), (0, 1)),
    ]
    opt = pepsy.MpoOptimizer(source, gates, chi=7, mode="dmt")
    calls = []

    def select(step, where):
        calls.append((step, where))
        if len(where) == 1:
            return ()
        op = f.hopping_operator(spin="up", peierls_angle=np.pi / 2)
        return f.build_mpo({where: op}, L=3)

    out = opt.run(
        dmt_regions=[(i,) for i in range(3)],
        dmt_protected_observables=select,
        dmt_observable_side="adaptive",
        dmt_truncation="paired-optimized",
        dmt_diagnostics=True,
        dmt_check_regions=True,
        progbar=False,
    )
    assert calls == [(0, (2, 0)), (1, (0,)), (2, (0, 1))]
    reports = opt.get_dmt_reports()
    assert [len(r.protected_observable_errors) for r in reports] == [1, 0, 1]
    assert max(e for r in reports for e in r.protected_observable_errors) < 1e-12
    assert trace_mpo(out) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="every gate"):
        opt.run(dmt_regions=(), dmt_protected_observables=select, progbar=False)


def test_adaptive_avoids_channels_for_an_unchanged_expectation():
    f = pepsy.Fermion(spinful=True, symmetry="U1U1")
    source = pepsy.ps_to_mpo(2, fermion=f, occupations=[(1, 0), (0, 1)])
    gates = [(f.hopping_gate(0.4, t=1.0), (0, 1))]
    rho = pepsy.MpoOptimizer(source, gates, chi=16, mode="dmt").run(progbar=False)
    op = f.hopping_operator(spin="up")
    observable = f.build_mpo({(0, 1): op}, L=2)
    options = dict(
        max_bond=1,
        regions=[(0,), (1,)],
        truncation="paired-optimized",
        protected_observables=[observable],
        return_report=True,
    )
    with pytest.raises(ValueError, match="protected budget"):
        compress_mpo_dmt(rho, **options)
    out, report = compress_mpo_dmt(rho, **options, observable_side="adaptive")
    assert out.max_bond() == 1
    assert report.bond_reports[0].active_observable_indices == ()
    assert report.protected_observable_errors[0] < 1e-13
    current = f.hopping_operator(spin="up", peierls_angle=np.pi / 2)
    options["protected_observables"] = [f.build_mpo({(0, 1): current}, L=2)]
    with pytest.raises(ValueError, match="protected budget"):
        compress_mpo_dmt(rho, **options, observable_side="adaptive")
