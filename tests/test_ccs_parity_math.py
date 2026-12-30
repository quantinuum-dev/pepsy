"""Even-sector CCS preparation and readout against physical-spin references."""

import autoray as ar
import numpy as np
import pytest

from pepsy.optimizers.ccs._evolution import _ground, moments


@pytest.fixture(params=["numpy", pytest.param("torch", marks=pytest.mark.optional)])
def array(request):
    if request.param == "torch":
        return pytest.importorskip("torch").as_tensor
    return np.asarray


def _spins(n):
    words = np.arange(1 << n)[:, None]
    return 1 - 2 * ((words >> np.arange(n)) & 1)


def _energy(n):
    # Include a bond to the omitted site and perturb every other pair.
    spins = _spins(n)
    weights = np.random.default_rng(13).normal(size=(n, n))
    diagonal = np.sum((spins @ weights) * spins, axis=1)
    return diagonal / np.max(abs(diagonal))


def _dense_ground(energy, n, gamma, scale):
    matrix = np.diag(scale * energy)
    basis = np.arange(1 << n)
    for bit in range(n):
        matrix[basis, basis ^ (1 << bit)] -= gamma
    state = np.linalg.eigh(matrix)[1][:, 0]
    return state * np.sign(state.sum())


@pytest.mark.parametrize("dtype,gamma", [(np.float32, 0.2), (np.float64, 0.01)])
def test_full_ground_preserves_even_parity_at_a_small_tunneling_gap(array, dtype, gamma):
    # The two lowest full-space levels are numerically indistinguishable.
    # At positive transverse field the ground vector must be even.
    n = 8
    spins = _spins(n)
    energy = -np.sum(spins * np.roll(spins, 1, axis=1), axis=1).astype(dtype)
    state = ar.to_numpy(_ground(array(energy), n, gamma, 1.0))
    np.testing.assert_allclose(state, state[::-1], atol=0, rtol=0)
    action = energy * state
    for bit in range(n):
        action -= gamma * state[np.arange(1 << n) ^ (1 << bit)]
    tol = 50 * np.finfo(dtype).eps
    np.testing.assert_allclose(state @ state, 1, atol=tol, rtol=0)
    assert state @ action < -n
    np.testing.assert_allclose(action, (state @ action) * state, atol=tol, rtol=0)


@pytest.mark.parametrize("n", [1, 2, 5])
@pytest.mark.parametrize("scale", [0.11, 3.0])
def test_batched_ground_matches_full_hamiltonian(array, n, scale):
    # Small scale exercises Walsh preconditioning. Large scale goes through
    # SciPy's linear operator or Torch's dense eigensolver for each row.
    gamma = 0.73
    energy = _energy(n)
    batch = np.stack([energy, -0.83 * energy, np.zeros_like(energy)])
    state = _ground(array(batch[:, : 1 << (n - 1)]), n, gamma, scale, spin_flip=True)
    assert state.shape == (len(batch), 1 << (n - 1))
    for row, actual in zip(batch, ar.to_numpy(state), strict=True):
        expected = _dense_ground(row, n, gamma, scale)
        expanded = np.concatenate([actual, actual[::-1]]) / np.sqrt(2)
        np.testing.assert_allclose(expanded * np.sign(expanded.sum()), expected, atol=2e-12, rtol=0)


@pytest.mark.parametrize("n", [1, 2, 5])
def test_batched_correlations_include_omitted_site(array, n):
    rng = np.random.default_rng(19)
    shape = (3, 1 << (n - 1))
    state = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    zz, z, error = moments(array(state), n, spin_flip=True)
    spins = _spins(n)
    probabilities = abs(np.concatenate((state, state[:, ::-1]), axis=1)) ** 2 / 2
    norm = probabilities.sum(axis=1)
    expected = np.einsum("bi,ij,ik->bjk", probabilities / norm[:, None], spins, spins)
    np.testing.assert_allclose(ar.to_numpy(zz), expected, atol=1e-14, rtol=0)
    np.testing.assert_array_equal(ar.to_numpy(z), np.zeros((3, n)))
    np.testing.assert_allclose(ar.to_numpy(error), abs(norm - 1), atol=1e-13, rtol=0)


@pytest.mark.optional
@pytest.mark.parametrize("n", [1, 2, 4])
@pytest.mark.parametrize("scale", [0.11, 3.0])
def test_even_ground_and_moments_keep_their_gradients(n, scale):
    torch = pytest.importorskip("torch")
    energy = _energy(n)
    params = torch.tensor([0.73, scale], dtype=torch.float64, requires_grad=True)
    table = torch.as_tensor(energy[: 1 << (n - 1)])
    state = _ground(table, n, *params, spin_flip=True)
    zz, z, _ = moments(state, n, spin_flip=True)
    (odd_grad,) = torch.autograd.grad(z.sum(), params, retain_graph=True)
    torch.testing.assert_close(odd_grad, torch.zeros_like(params), atol=0, rtol=0)
    (grad,) = torch.autograd.grad(zz[0, -1], params)
    spins = _spins(n)

    def correlation(x):
        psi = _dense_ground(energy, n, *x)
        return (psi**2) @ (spins[:, 0] * spins[:, -1])

    x = params.detach().numpy()
    h = 1e-5
    expected = [(correlation(x + d) - correlation(x - d)) / (2 * h) for d in h * np.eye(2)]
    np.testing.assert_allclose(grad.numpy(), expected, atol=2e-9, rtol=1e-7)


@pytest.mark.optional
@pytest.mark.parametrize("n,spin_flip", [(5, True), (5, False), (11, True)])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_one_active_bond_with_degenerate_excited_levels(n, spin_flip, device):
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    coupling, gamma = 2.3, 0.94
    # One pair interacts across the high site. The other spins remain +X.
    # Five spins trigger the dense solver, eleven the matrix-free fallback.
    words = torch.arange(1 << (n - int(spin_flip)), device=device)
    table = (1 - 2 * ((words ^ (words >> (n - 1))) & 1)).double()
    scale = torch.tensor(coupling, dtype=torch.float64, device=device, requires_grad=True)
    state = _ground(table, n, gamma, scale, spin_flip=spin_flip)
    zz, _, _ = moments(state, n, spin_flip=spin_flip)
    expected = -coupling / np.hypot(coupling, 2 * gamma)
    assert zz[0, -1].item() == pytest.approx(expected, abs=2e-12)
    assert zz[1, -1].item() == pytest.approx(0.0, abs=2e-12)
    (grad,) = torch.autograd.grad(zz[0, -1], scale)
    derivative = -4 * gamma**2 / np.hypot(coupling, 2 * gamma) ** 3
    assert grad.item() == pytest.approx(derivative, abs=2e-11)
    if n == 5:
        spins = _spins(n)
        bond = spins[:, 0] * spins[:, -1]
        h = 1e-5
        plus = _dense_ground(bond, n, gamma, coupling + h)
        minus = _dense_ground(bond, n, gamma, coupling - h)
        diff = (plus**2 - minus**2) @ bond / (2 * h)
        assert grad.item() == pytest.approx(diff, abs=2e-9)
