"""Dense references for the global RDM-weighted MPS tangent solve."""

import numpy as np
import pytest
import quimb.tensor as qtn
from scipy.linalg import expm

from pepsy.fitting import DensityFit
from pepsy.operators import ClusterLattice


pytestmark = [pytest.mark.mps, pytest.mark.integration]


def _hamiltonian(length):
    matrix = qtn.MPO_rand(length, 3, dtype="complex128", seed=36).to_dense()
    matrix = (matrix + matrix.conj().T) / 2
    return matrix, qtn.MatrixProductOperator.from_dense(matrix, dims=[2] * length, cutoff=0.)


def _real_coordinates(x):
    return np.concatenate((x.real.ravel(), x.imag.ravel()))


def _dense_stage(psi, hamiltonian, patches, global_weight, density_weight):
    """Independently project onto the smooth rank-two central matrix cut."""
    left, _, right = np.linalg.svd(psi.reshape(4, 4))
    p_left = left[:, :2] @ left[:, :2].conj().T
    p_right = right[:2].conj().T @ right[:2]
    columns = []
    for unit in np.eye(16):
        matrix = unit.reshape(4, 4)
        projected = (p_left @ matrix + matrix @ p_right - p_left @ matrix @ p_right).ravel()
        columns.append(projected - psi * np.vdot(psi, projected))
    basis, singular_values, _ = np.linalg.svd(np.column_stack(columns))
    basis = basis[:, singular_values > 1e-12]
    real_basis = np.column_stack((basis, 1j * basis))
    f = -1j * (hamiltonian @ psi - np.vdot(psi, hamiltonian @ psi) * psi)

    def rates(velocity):
        panels = []
        for patch in patches:
            order = (*patch, *(i for i in range(4) if i not in patch))
            k = velocity.reshape((2,) * 4).transpose(order).reshape(4, 4)
            p = psi.reshape((2,) * 4).transpose(order).reshape(4, 4)
            mixed = k @ p.conj().T
            panels.append(mixed + mixed.conj().T)
        return _real_coordinates(np.stack(panels)) / np.sqrt(len(patches))

    operators = np.column_stack([rates(column) for column in real_basis.T])
    target = rates(f)
    u0 = (real_basis.conj().T @ f).real
    u = np.linalg.solve(
        global_weight * np.eye(len(u0)) + density_weight * operators.T @ operators,
        global_weight * u0 + density_weight * operators.T @ target,
    )
    return real_basis @ u, np.linalg.norm(f - real_basis @ u)**2, np.linalg.norm(target - operators @ u)**2


@pytest.mark.parametrize("options", [{}, {"derivative": "autodiff"}], ids=["default-contraction", "autodiff"])
def test_density_fit_tdvp_matches_dense_joint_stage(options):
    if options.get("derivative") == "autodiff":
        pytest.importorskip("jax")
    state = qtn.MPS_rand_state(4, 2, dtype="complex128", seed=31, site_ind_id="q{}")
    state[0].add_tag("keep-tag")
    original = state.to_dense().ravel()
    psi = original / np.linalg.norm(original)
    hamiltonian, mpo = _hamiltonian(4)
    patches = ((2, 0), (1, 3))
    fit = DensityFit(2, patches=patches, global_weight=.7, density_weight=2., contraction_opt="greedy")
    expected, ket_error, rdm_error = _dense_stage(psi, hamiltonian, patches, .7, 2.)
    step = .025

    def retract(ket):
        # The central bond is the only nontrivial cap for four qubits.
        left, values, right = np.linalg.svd(ket.reshape(4, 4))
        kept = values[:2]
        return ((left[:, :2] * kept) @ right[:2]).ravel() / np.linalg.norm(kept)

    midpoint = retract(psi + step * expected / 2)
    middle_velocity, _, _ = _dense_stage(midpoint, hamiltonian, patches, .7, 2.)
    reference = retract(psi + step * middle_velocity)
    result, info = fit.tdvp_step(state, mpo, step, return_info=True, **options)

    first = info["initial_stage"]
    assert first["cg_iterations"] > 0
    assert first["relative_residual"] < 1e-8
    assert first["loss"] < first["initial_loss"]
    assert first["global_error"] == pytest.approx(ket_error, abs=2e-11)
    assert first["density_error"] == pytest.approx(rdm_error, abs=2e-11)
    np.testing.assert_allclose(result.to_dense().ravel(), reference, atol=2e-10, rtol=0.)
    np.testing.assert_allclose(state.to_dense().ravel(), original, atol=1e-13, rtol=0.)
    assert result.site_ind_id == state.site_ind_id
    assert "keep-tag" in result[0].tags
    assert [result.bond_size(i, i + 1) for i in range(3)] == [2, 2, 2]
    assert result.norm() == pytest.approx(1., abs=1e-12)
    for site in range(result.L - 1):
        core = result[site]
        bond = result.bond(site, site + 1)
        matrix = core.transpose(*(index for index in core.inds if index != bond), bond).data
        matrix = matrix.reshape(-1, matrix.shape[-1])
        np.testing.assert_allclose(matrix.conj().T @ matrix, np.eye(matrix.shape[1]), atol=1e-12, rtol=0.)
    np.testing.assert_allclose(np.linalg.norm(result[result.L - 1].data), 1., atol=1e-12, rtol=0.)


def test_density_fit_tdvp_midpoint_is_second_order_at_full_rank():
    state = qtn.MPS_rand_state(3, 2, dtype="complex128", seed=23)
    psi = state.to_dense().ravel()
    psi /= np.linalg.norm(psi)
    hamiltonian, mpo = _hamiltonian(3)
    fit = DensityFit(2, patches=((2, 0),), contraction_opt="greedy")

    def error(dt):
        exact = expm(-1j * dt * hamiltonian) @ psi
        evolved = fit.tdvp_step(state, mpo, dt).to_dense().ravel()
        phase = np.vdot(exact, evolved)
        return np.linalg.norm(evolved - exact * phase / abs(phase))

    assert 7.5 < error(.2) / error(.1) < 8.5


def test_density_fit_tdvp_bond_cap_validates_before_evolution():
    state = qtn.MPS_rand_state(3, 2, dtype="complex128", seed=23)
    _, mpo = _hamiltonian(3)
    fit = DensityFit(1, contraction_opt="greedy")
    with pytest.raises(ValueError, match="input bonds"):
        fit.tdvp_step(state, mpo, .1)


@pytest.mark.parametrize("derivative", ["contraction", "autodiff"])
def test_density_fit_tdvp_is_invariant_under_hamiltonian_bond_renaming(derivative):
    if derivative == "autodiff":
        pytest.importorskip("jax")
    state = qtn.MPS_rand_state(3, 2, dtype="complex128", seed=31, site_ind_id="Q{}", site_tag_id="S{}")
    _, mpo = _hamiltonian(3)
    colliding = mpo.reindex({mpo.bond(0, 1): state.site_ind(0)})
    fit = DensityFit(2, patches=((0, 2),), contraction_opt="greedy")

    expected = fit.tdvp_step(state, mpo, .025, derivative=derivative)
    result = fit.tdvp_step(state, colliding, .025, derivative=derivative)

    np.testing.assert_allclose(result.to_dense(), expected.to_dense(), atol=2e-12, rtol=0.)
    assert result.site_tag_id == state.site_tag_id
    assert colliding.bond(0, 1) == state.site_ind(0)


def test_density_fit_tdvp_rejects_missing_connected_patches():
    state = qtn.MPS_computational_state("010")
    mpo = qtn.MPO_ham_ising(3, bx=.3)
    lattice = ClusterLattice.from_edges(3, ((0, 1),))
    fit = DensityFit(1, lattice=lattice, patch_size=3, contraction_opt="greedy")

    with pytest.raises(ValueError, match="no connected density patches"):
        fit.tdvp_step(state, mpo, .025)


def test_density_fit_tdvp_rejects_redundant_schmidt_padding():
    state = qtn.MPS_computational_state("0101", dtype="complex128")
    padded = qtn.MPS_computational_state("0101", dtype="complex128")
    padded.expand_bond_dimension_(2, rand_strength=0.)
    assert (state.max_bond(), padded.max_bond()) == (1, 2)
    np.testing.assert_allclose(padded.to_dense(), state.to_dense(), atol=1e-14, rtol=0.)
    fit = DensityFit(2, density_weight=0., contraction_opt="greedy")
    mpo = qtn.MPO_ham_ising(4, bx=.3)
    with pytest.raises(ValueError, match="full Schmidt rank"):
        fit.tdvp_step(padded, mpo, .02)
    assert fit.tdvp_step(state, mpo, .02).max_bond() == 1


def test_density_fit_tdvp_fixed_layout_preserves_the_input_manifold():
    state = qtn.MPS_rand_state(4, 2, dtype="complex128", seed=59)
    mpo = qtn.MPO_ham_ising(4, bx=.3)
    settings = dict(density_weight=0., contraction_opt="greedy")
    expected = DensityFit(4, **settings).tdvp_step(state, mpo, .02)
    result = DensityFit(4, fixed_bond_layout=True, **settings).tdvp_step(state, mpo, .02)
    assert result.bond_sizes() == [2, 2, 2]
    assert result.calc_current_orthog_center() == (2, 2)
    np.testing.assert_allclose(result.to_dense(), expected.to_dense(), atol=2e-12, rtol=0.)


def test_density_fit_tdvp_skips_patch_solve_for_ordinary_tdvp():
    state = qtn.MPS_computational_state("01")
    mpo = qtn.MPO_ham_ising(2, bx=.3)
    lattice = ClusterLattice.from_edges(2, ())
    fit = DensityFit(1, lattice=lattice, density_weight=0., contraction_opt="greedy")
    result, info = fit.tdvp_step(state, mpo, .02, return_info=True)
    assert info["initial_stage"]["cg_iterations"] == info["midpoint_stage"]["cg_iterations"] == 0
    assert info["midpoint_stage"]["initial_loss"] == info["midpoint_stage"]["loss"]
    assert result.bond_size(0, 1) == 1
    assert abs(result.overlap(state)) < 1.
