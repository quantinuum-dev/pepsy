"""Exact small-system oracles for fixed-bond PEPS probe preparation."""

import numpy as np
import pytest
import quimb.tensor as qtn

from pepsy.vmc import prepare_transverse_peps_insertion


def _z_basis_probe(vector):
    width = vector.size.bit_length() - 1
    rows = np.arange(vector.size)
    return sum(vector[rows ^ (1 << i)] for i in range(width)) / (2 * np.sqrt(width))


@pytest.mark.integration
def test_dense_peps_probe_fit_matches_exact_centered_branch(monkeypatch):
    jax = pytest.importorskip("jax")
    peps = qtn.PEPS.rand(2, 2, bond_dim=2, dtype="complex128", seed=24)
    original = np.asarray(peps.to_dense(optimize="greedy")).ravel()
    background = original / np.linalg.norm(original)
    applied = _z_basis_probe(background)
    mean = np.vdot(background, applied).real
    centered = applied - mean * background

    def forbidden_dense_vector(*args, **kwargs):
        raise AssertionError("The fit must use scalar tensor-network contractions.")

    with monkeypatch.context() as patch, jax.enable_x64():
        patch.setattr(qtn.PEPS, "to_dense", forbidden_dense_vector)
        fit = prepare_transverse_peps_insertion(peps, bond_dim=3, fit_steps=300)

    assert fit.state.max_bond() == 3
    np.testing.assert_allclose(peps.to_dense(optimize="greedy").ravel(), original, atol=1e-13)
    assert fit.mean == pytest.approx(mean, abs=1e-12)
    assert fit.insertion_norm == pytest.approx(np.linalg.norm(centered), abs=1e-12)
    actual = np.asarray(fit.state.to_dense(optimize="greedy")).ravel()
    expected = centered / np.linalg.norm(centered)
    assert np.linalg.norm(actual) == pytest.approx(1., abs=1e-12)
    assert fit.infidelity == pytest.approx(1 - abs(np.vdot(expected, actual))**2, abs=1e-11)
    assert fit.infidelity < 1e-6
    assert np.angle(np.vdot(expected, actual)) == pytest.approx(0., abs=1e-12)
    assert fit.background_overlap == pytest.approx(np.vdot(background, actual), abs=1e-12)


@pytest.mark.integration
def test_flat_z2_peps_probe_fit_preserves_even_sector():
    jax = pytest.importorskip("jax")
    pytest.importorskip("symmray")
    from pepsy.tensors import SymPEPS, site_charge_uniform
    from pepsy.vmc import prepare_fermionic_peps_for_netket

    state = SymPEPS.for_model("tfim", 2, 2, bond_dim=4, flat=True, dtype="complex128",
                              seed=4, site_charge=site_charge_uniform(0))

    def vector(peps):
        network = peps.tn.copy()
        for tensor in network:
            tensor.modify(data=tensor.data.to_dense())
        return np.asarray(network.to_dense(optimize="greedy")).ravel()

    original = vector(state)
    background = original / np.linalg.norm(original)
    spins = 1 - 2 * ((np.arange(16)[:, None] >> np.arange(4)) & 1)
    applied = spins.sum(axis=1) * background / 4
    mean = np.vdot(background, applied).real
    target = applied - mean * background

    with jax.enable_x64():
        fit = prepare_transverse_peps_insertion(state, basis="x", bond_dim=4, fit_steps=200)
        flat = prepare_fermionic_peps_for_netket(fit.state)

    np.testing.assert_allclose(vector(state), original, atol=1e-13)
    assert fit.mean == pytest.approx(mean, abs=1e-12)
    assert fit.insertion_norm == pytest.approx(np.linalg.norm(target), abs=1e-12)
    actual = vector(flat)
    overlap = np.vdot(target / np.linalg.norm(target), actual)
    assert fit.state.tn.max_bond() <= 4
    assert flat.overall_parity() == 0
    np.testing.assert_array_equal(actual[spins.prod(axis=1) == -1], 0.)
    assert fit.infidelity == pytest.approx(1 - abs(overlap)**2, abs=1e-11)
    assert fit.infidelity < 1e-6
    assert np.angle(overlap) == pytest.approx(0., abs=1e-12)


def test_peps_probe_rejects_a_zero_insertion():
    peps = qtn.PEPS([[np.array([1., 0.])]])
    with pytest.raises(ValueError, match="centered probe insertion has zero"):
        prepare_transverse_peps_insertion(peps, basis="x", bond_dim=1, fit_steps=0)
