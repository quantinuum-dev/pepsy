"""Observable covectors against independent full-chain contractions."""

import math

import numpy as np
import pytest

from pepsy.operators._dmt_observables import _ObservableEnvironments, augment_vectors
from pepsy.operators.pauli_mpo import _host_array


@pytest.mark.parametrize("backend", ["numpy", "torch", "jax"])
@pytest.mark.parametrize("dtype", ["float32", "complex128"])
def test_observable_covectors_and_refresh_match_independent_chain(backend, dtype, request):
    module = pytest.importorskip(backend)
    convert = np.asarray
    if backend == "torch":
        convert = module.as_tensor
    elif backend == "jax":
        previous = module.config.x64_enabled
        request.addfinalizer(lambda: module.config.update("jax_enable_x64", previous))
        module.config.update("jax_enable_x64", True)
        convert = pytest.importorskip("jax.numpy").asarray
    rng = np.random.default_rng(1512)

    def arrays(bonds):
        result = []
        for a, b in zip(bonds, bonds[1:]):
            value = rng.normal(size=(a, 4, b))
            if dtype.startswith("complex"):
                value = value + 1j * rng.normal(size=value.shape)
            # Keep physical-before-bond strides to exercise canonical cores.
            result.append(value.astype(dtype).transpose(0, 2, 1))
        return result

    cores = arrays([1, 3, 4, 5, 3, 2, 1])
    weights = arrays([1, 2, 3, 2, 4, 2, 1])
    native = [convert(a) for a in cores]
    environment = _ObservableEnvironments(native, tuple(convert(w) for w in weights), 0.)
    tolerance = 5e-5 if dtype == "float32" else 2e-12
    for changed in (False, True):
        if changed:
            cores[2] = cores[2] * .7
            native[2] = convert(cores[2])
            environment.invalidate(2, 3)
        value = np.ones((1, 1))
        for a, w in zip(cores, weights):
            value = np.einsum("au,abp,uvp->bv", value, a, w)
        expected = value.item()
        phase, logarithm = environment.read(native)
        np.testing.assert_allclose(phase * math.exp(logarithm), expected, rtol=tolerance)
        for bond in (2, 0, 4, 1):
            left, right, logarithm = environment.vectors(bond)
            if backend == "torch":
                left = left.resolve_conj()
            pair = np.einsum("abp,bcq->apqc", cores[bond], cores[bond + 1])
            matrix = pair.reshape(cores[bond].shape[0] * 4, 4 * cores[bond + 1].shape[1])
            actual = np.einsum("ua,ab,bu->", _host_array(left).conj().T, matrix, _host_array(right))
            actual *= math.exp(float(logarithm))
            np.testing.assert_allclose(actual, expected, rtol=tolerance)
            phase, logarithm = environment.read(native, reuse=True)
            np.testing.assert_allclose(phase * math.exp(logarithm), expected, rtol=tolerance)


def test_interval_read_only_visits_dirty_cores_and_keeps_snapshots_independent(monkeypatch):
    from pepsy.operators import _dmt_observables as obs

    cores = [np.full((1, 1, 4), .25) for _ in range(8)]
    env = _ObservableEnvironments(cores, [np.ones_like(a) for a in cores], 0.)
    env.vectors(3)
    original = list(cores)
    cores[2] = 7 * cores[2]
    env.invalidate(2, 3)
    calls = []
    contract = obs._contract_left

    def counted(*args):
        calls.append(1)
        return contract(*args)

    monkeypatch.setattr(obs, "_contract_left", counted)
    value, log = env.read(cores, reuse=True)
    assert value * math.exp(log) == pytest.approx(7.)
    assert len(calls) == 3
    value, log = env.read(original, reuse=True)
    assert value * math.exp(log) == pytest.approx(1.)
    assert len(calls) == 11


def test_auto_side_selection_tracks_changes_and_dependent_observables():
    eye = np.eye(5, dtype=complex)
    left, right = eye[:, :1], eye[:, :1]
    # Ties choose left; an already-protected right direction chooses right;
    # a later left dependency must see the directions added by earlier MPOs.
    vectors = [(eye[:, [a]], eye[:, [b]], 0.) for a, b in [(1, 1), (2, 0), (1, 2), (3, 3)]]
    actual_left, actual_right = augment_vectors(left, right, vectors, matrix=eye, side="auto")
    np.testing.assert_array_equal(actual_left, eye[:, [0, 1, 1, 3]])
    np.testing.assert_array_equal(actual_right, eye[:, [0, 0]])


@pytest.mark.parametrize("zero_endpoint", [False, True])
def test_observable_channel_balancing_preserves_complex_gradients(zero_endpoint):
    torch = pytest.importorskip("torch")
    from pepsy.operators._dmt_observables import _balance_channels

    torch.manual_seed(1512)
    parameter = torch.tensor(0. if zero_endpoint else .3, dtype=torch.float64, requires_grad=True)
    left = torch.randn(1, 3, 4, dtype=torch.complex128)
    left = torch.cat((left[:, :1] * parameter, left[:, 1:]), dim=1)
    middle = torch.randn(3, 2, 4, dtype=torch.complex128)
    right = torch.randn(2, 1, 4, dtype=torch.complex128)
    cores = (left, middle, right)

    def contract(values):
        return torch.einsum("abp,bcq,cdr->pqr", *values)

    expected = contract(cores)
    actual = contract(_balance_channels(cores))
    expected_grad, = torch.autograd.grad(expected.real.sum(), parameter, retain_graph=True)
    actual_grad, = torch.autograd.grad(actual.real.sum(), parameter)
    torch.testing.assert_close(actual, expected, atol=3e-13, rtol=3e-13)
    torch.testing.assert_close(actual_grad, expected_grad, atol=3e-12, rtol=3e-12)


@pytest.mark.parametrize("reverse", [False, True])
def test_native_observable_contractions_preserve_complex_torch_gradients(reverse):
    torch = pytest.importorskip("torch")
    from pepsy.operators._dmt_observables import _contract_left, _contract_right

    torch.manual_seed(1512)
    core = torch.randn(3, 4, 5, dtype=torch.complex128, requires_grad=True).transpose(1, 2)
    weight = torch.randn(2, 4, 6, dtype=torch.complex128, requires_grad=True).transpose(1, 2)
    shape = (5, 6) if reverse else (3, 2)
    environment = torch.randn(*shape, dtype=torch.complex128, requires_grad=True)
    if reverse:
        actual = _contract_right(environment, core, weight)
        expected = torch.einsum("abp,uvp,bv->au", core, weight, environment)
    else:
        actual = _contract_left(environment, core, weight)
        expected = torch.einsum("au,abp,uvp->bv", environment, core, weight)
    inputs = (environment, core, weight)
    actual_grads = torch.autograd.grad(actual.abs().square().sum(), inputs)
    expected_grads = torch.autograd.grad(expected.abs().square().sum(), inputs)
    torch.testing.assert_close(actual, expected, rtol=3e-13, atol=3e-13)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=3e-12, atol=3e-12)
