"""Dense references for layered MPO–MPS density fits."""

import numpy as np
import pytest
import quimb.tensor as qtn

from pepsy.fitting import DensityFit
from pepsy.operators import FirstDegreeMPO, MPOProductTerm

pytestmark = [pytest.mark.optional, pytest.mark.integration, pytest.mark.mps]


def _normalized(array):
    vector = np.asarray(array).reshape(-1)
    return vector / np.linalg.norm(vector)


def _density(vector, patch, length):
    suffix = tuple(i for i in range(length) if i not in patch)
    block = vector.reshape((2,) * length).transpose(patch + suffix)
    block = block.reshape(2 ** len(patch), -1)
    return block @ block.conj().T


def test_density_fit_matches_dense_reference_on_geometry_patches():
    pytest.importorskip("jax")
    state = qtn.MPS_rand_state(5, 3, dtype="complex128", seed=10)
    state.site_tag_id = "site{}"
    state.exponent = 1.5
    mpo = qtn.MPO_rand(5, 2, dtype="complex128", seed=11)
    mpo.exponent = -0.75
    operator = qtn.MPO_product_operator([np.array([[0, -1j], [1j, 0]])] * 5)
    patches = ((0, 1, 2), (4, 0, 2), (3, 4))
    source = state.to_dense().copy()
    step = mpo.to_dense().copy()
    target = _normalized(step @ source)

    fit = DensityFit(2, patches=patches, observables=[(operator, 1.5)],
                     density_weight=6, n_steps=8)
    fitted, info = fit.run(state, mpo, return_info=True)
    vector = fitted.to_dense().reshape(-1)
    density_error = np.mean([
        np.linalg.norm(_density(vector, patch, 5) - _density(target, patch, 5)) ** 2
        for patch in patches
    ])
    dense_op = operator.to_dense()
    observable_error = 1.5 * abs(np.vdot(vector, dense_op @ vector)
                                 - np.vdot(target, dense_op @ target)) ** 2

    assert fitted.max_bond() <= 2
    assert fitted.site_tag_id == state.site_tag_id
    assert isinstance(fitted[0].data, np.ndarray)
    np.testing.assert_allclose(np.linalg.norm(vector), 1, atol=1e-12)
    np.testing.assert_allclose(info["fidelity"], abs(np.vdot(target, vector)) ** 2, atol=1e-12)
    np.testing.assert_allclose(info["density_error"], density_error, atol=1e-12)
    np.testing.assert_allclose(info["observable_error"], observable_error, atol=1e-12)
    assert info["loss"] < info["initial_loss"] - 1e-5
    np.testing.assert_array_equal(state.to_dense(), source)
    np.testing.assert_array_equal(mpo.to_dense(), step)


@pytest.mark.parametrize("method", ["L-BFGS-B", "trust-krylov"])
def test_density_fit_runs_multiple_higher_order_mpo_steps(method):
    pytest.importorskip("jax")
    x = np.array([[0., 1.], [1., 0.]])
    z = np.diag([1., -1.])
    h = FirstDegreeMPO.from_local_terms(4, [
        MPOProductTerm((0, 1), (x, x)),
        MPOProductTerm((1, 2), (x, x), coefficient=.5),
        MPOProductTerm((2, 3), (z, x)),
        MPOProductTerm((2,), (z,), coefficient=.2),
    ])
    o = FirstDegreeMPO.from_local_terms(4, [MPOProductTerm((0,), (z,))])
    rate = h.commutator(o).scale(1j)
    step = h.exp(-.35j, order=3)
    dense_step = step.to_mpo().to_dense()
    fit = DensityFit(1, observables=[(rate, .3)], density_weight=2,
                     n_steps=4, solver_options={"method": method})
    state = qtn.MPS_computational_state("0101", dtype="complex128")
    for i in range(2):
        target = _normalized(dense_step @ state.to_dense())
        state, info = fit.run(state, step, return_info=True)
        fitted = state.to_dense().reshape(-1)
        assert state.max_bond() == 1
        assert info["history"]
        assert info["solver_reason"]
        assert info["reused_loss_layout"] == (i > 0)
        assert info["loss"] <= info["initial_loss"]
        np.testing.assert_allclose(info["fidelity"], abs(np.vdot(target, fitted)) ** 2, atol=1e-12)


def test_density_fit_torch_preserves_backend_and_fixed_rank():
    torch = pytest.importorskip("torch")
    state = qtn.MPS_rand_state(4, 3, dtype="complex64", seed=95)
    state.apply_to_arrays(torch.as_tensor)
    mpo = qtn.MPO_rand(4, 2, dtype="complex64", seed=3)
    fitted, info = DensityFit(2, n_steps=5).run(state, mpo, return_info=True)

    assert fitted[0].data.dtype == torch.complex64
    assert fitted[0].data.device == state[0].data.device
    assert fitted.max_bond() <= 2
    assert info["loss"] < info["initial_loss"]
    torch.testing.assert_close(fitted.to_dense().norm(), torch.tensor(1.0))


def test_density_fit_recovers_global_fidelity_within_local_budget():
    pytest.importorskip("jax")
    state = qtn.MPS_rand_state(5, 3, dtype="complex128", seed=10)
    mpo = qtn.MPO_rand(5, 2, dtype="complex128", seed=11)
    fitted, info = DensityFit(
        2, density_weight=64, local_slack=.05, n_steps=16, contraction_opt="greedy",
    ).run(state, mpo, return_info=True)

    target = _normalized(mpo.to_dense() @ state.to_dense())
    vector = fitted.to_dense().ravel()
    error = np.mean([
        np.linalg.norm(_density(vector, patch, 5) - _density(target, patch, 5)) ** 2
        for patch in [(0, 1, 2), (1, 2, 3), (2, 3, 4)]
    ])
    np.testing.assert_allclose(info["density_error"], error, atol=1e-12)
    np.testing.assert_allclose(info["fidelity"], abs(np.vdot(target, vector)) ** 2, atol=1e-12)
    assert fitted.max_bond() <= 2
    assert info["local_reference_density_error"] < info["initial_density_error"]
    assert info["density_error"] <= info["local_density_limit"]
    assert info["fidelity"] > info["local_reference_fidelity"] + 1e-6


@pytest.mark.parametrize("length", [1, 3])
def test_density_fit_baseline_handles_orthogonal_step(length):
    pytest.importorskip("jax")
    state = qtn.MPS_computational_state("0" * length)
    mpo = qtn.MPO_product_operator([np.array([[0., 1.], [1., 0.]])] * length)

    fitted, info = DensityFit(1, n_steps=0).run(state, mpo, return_info=True)

    reference = qtn.MPS_computational_state("1" * length)
    np.testing.assert_allclose(fitted.to_dense(), reference.to_dense(), atol=1e-12)
    assert info["loss"] == info["initial_loss"]
    assert info["history"] == []
