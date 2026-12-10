"""Check frozen-boundary TDVP against dense evolution and equivalent PEPS gauges."""

import numpy as np
import pytest
import quimb as qu
import quimb.tensor as qtn

from pepsy.optimizers.peps import PepsTDVP

pytestmark = [pytest.mark.integration, pytest.mark.optional, pytest.mark.peps]


def _dense_ket(state):
    return np.asarray(state.to_dense(optimize="greedy")).ravel()


def _dense_velocity(state, hamiltonian, shift):
    ket = _dense_ket(state)
    sites = tuple(np.ndindex(state.Lx, state.Ly))
    columns = []
    for site in sites:
        replaced = state.copy()
        shape = state[site].shape
        for entry in range(state[site].size):
            basis = np.zeros(state[site].size, dtype=ket.dtype)
            basis[entry] = 1
            replaced[site].modify(data=basis.reshape(shape))
            columns.append(_dense_ket(replaced))
    jacobian = np.stack(columns, axis=1)
    norm = np.vdot(ket, ket).real
    tangent = jacobian - np.outer(ket, ket.conj() @ jacobian / norm)
    metric = tangent.conj().T @ tangent / norm
    rhs = -1j * (tangent.conj().T @ (hamiltonian @ ket)) / norm
    return np.linalg.solve(metric + shift * np.eye(len(columns)), rhs)


def _updated_state(state, velocity, dt):
    updated = state.copy()
    start = 0
    for site in np.ndindex(state.Lx, state.Ly):
        tensor = state[site]
        stop = start + tensor.size
        updated[site].modify(data=tensor.data + dt * velocity[start:stop].reshape(tensor.shape))
        start = stop
    return updated


@pytest.mark.parametrize("backend", ["auto", "jax"])
def test_peps_tdvp_velocity_and_midpoint_match_dense_tangent(backend):
    expected_backend = "torch" if backend == "auto" else "jax"
    pytest.importorskip(expected_backend)
    state = qtn.PEPS.rand(2, 3, 2, dtype="complex128", seed=5)
    tensor = state[1, 0]
    tensor.transpose_(*reversed(tensor.inds))
    tensor.add_tag("CHECK_STORAGE")
    initial = _dense_ket(state)
    sites = tuple(np.ndindex(2, 3))
    x = np.array([[0, 1], [1, 0]])
    y = np.array([[0, -1j], [1j, 0]])
    z = np.diag([1, -1])
    terms = {
        ((0, 2),): -0.2 * y,
        ((1, 0), (0, 0)): 0.6 * np.kron(x, y),
        ((1, 2), (1, 1)): np.kron(y, z) + 0.4 * np.kron(z, x),
    }
    hamiltonian = sum(
        qu.pkron(op, (2,) * len(sites), [sites.index(site) for site in support])
        for support, op in terms.items()
    )
    # At this cap each half contains one row and all its D=2 bonds are exact.
    driver = PepsTDVP(state, terms, boundary_chi=4, ridge=1e-3, tol=1e-10, backend=backend)
    assert driver.backend == expected_backend
    velocity, info = driver.velocity()
    expected = _dense_velocity(state, hamiltonian, info.shift)
    flat = np.concatenate([velocity[site].ravel() for site in sites])
    np.testing.assert_allclose(flat, expected, rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(
        info.energy,
        np.vdot(initial, hamiltonian @ initial) / np.vdot(initial, initial),
        atol=1e-12,
    )
    assert info.relative_residual < 1e-9
    if expected_backend == "torch":
        assert info.cg_iterations > 0
        assert info.metric_matvecs >= info.cg_iterations + 4
    else:
        assert info.cg_iterations is None
        assert info.metric_matvecs is None
    assert info.metric_seconds is None

    dt = 0.01
    first, second = driver.step(dt)
    np.testing.assert_allclose(first.energy, info.energy)
    midpoint = _updated_state(state, expected, dt / 2)
    expected = _updated_state(state, _dense_velocity(midpoint, hamiltonian, second.shift), dt)
    result = driver.get_state()
    np.testing.assert_allclose(_dense_ket(result), _dense_ket(expected), rtol=1e-8, atol=1e-9)
    np.testing.assert_array_equal(_dense_ket(state), initial)
    assert result[1, 0].inds == state[1, 0].inds
    assert "CHECK_STORAGE" in result[1, 0].tags
    assert result.max_bond() == state.max_bond()


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_zero_hamiltonian_preserves_single_row_native_state(backend):
    xp = pytest.importorskip("jax.numpy" if backend == "jax" else "torch")
    state = qtn.PEPS.rand(1, 2, 2, dtype="float32", seed=7)
    state.apply_to_arrays(xp.asarray)
    driver = PepsTDVP(state, {}, balance_sweeps=2)
    first, second = driver.step(0.01)
    assert first.relative_residual == second.relative_residual == 0.0
    if backend == "torch":
        assert first.cg_iterations == first.metric_matvecs == 0
    result = driver.get_state()
    for site in ((0, 0), (0, 1)):
        assert result[site].data.dtype == xp.complex64
        assert result[site].data.device == state[site].data.device
        np.testing.assert_array_equal(result[site].data, state[site].data)


@pytest.fixture
def equivalent_peps_pair():
    state = qtn.PEPS.rand(3, 3, 2, dtype="complex128", seed=13)
    gauged = state.copy()
    left, right = (1, 1), (1, 2)
    bond = gauged.bond(left, right)
    scales = np.array([0.5, 2.0])
    gauged[left].multiply_index_diagonal_(bond, scales)
    gauged[right].multiply_index_diagonal_(bond, 1 / scales)
    np.testing.assert_allclose(_dense_ket(state), _dense_ket(gauged), atol=1e-12)
    return state, gauged


def test_torch_profile_reports_frozen_map_gauge_leakage(equivalent_peps_pair):
    pytest.importorskip("torch")
    state, _ = equivalent_peps_pair
    terms = {(1, 1): np.diag([1, -1])}
    options = dict(backend="torch", ridge=1e-3, tol=1e-9)
    for cap in (4, 16):
        ordinary = PepsTDVP(state, terms, boundary_chi=cap, **options)
        profiled = PepsTDVP(state, terms, boundary_chi=cap, profile=True, **options)
        reference, reference_info = ordinary.velocity()
        velocity, info = profiled.velocity()
        for site in velocity:
            np.testing.assert_array_equal(velocity[site], reference[site])
        assert info.metric_matvecs == reference_info.metric_matvecs
        assert info.cg_iterations == reference_info.cg_iterations
        assert min(info.boundary_seconds, info.force_seconds, info.metric_seconds) > 0
        if cap == 4:
            assert info.gauge_metric_norms[0] > 1e-6
        else:
            np.testing.assert_allclose(info.gauge_metric_norms, 0, atol=1e-7)
            np.testing.assert_allclose(info.gauge_force_overlaps, 0, atol=1e-12)


def test_metric_sketch_preserves_shifted_solution(equivalent_peps_pair):
    pytest.importorskip("torch")
    state, _ = equivalent_peps_pair
    terms = {((1, 1), (1, 2)): np.kron(np.diag([1, -1]), [[0, 1], [1, 0]])}
    options = dict(backend="torch", boundary_chi=4, ridge=1e-3, tol=1e-10, profile=True)
    ordinary = PepsTDVP(state, terms, **options)
    sketched = PepsTDVP(state, terms, preconditioner_rank=12, **options)
    reference, reference_info = ordinary.velocity()
    result, info = sketched.velocity()
    assert info.shift == reference_info.shift
    assert reference_info.preconditioner_rank == 0
    assert info.preconditioner_rank == 12
    assert info.relative_residual <= 1e-10
    assert info.preconditioner_seconds > 0
    assert info.metric_matvecs >= info.cg_iterations + 16
    for site in result:
        np.testing.assert_allclose(result[site], reference[site], rtol=1e-7, atol=3e-8)


def test_metric_sketch_retries_with_ordinary_cg(equivalent_peps_pair, monkeypatch):
    pytest.importorskip("torch")
    from pepsy.optimizers.peps import _tdvp_torch

    state, _ = equivalent_peps_pair
    terms = {(1, 1): np.diag([1, -1])}
    options = dict(backend="torch", boundary_chi=4, ridge=1e-3, tol=1e-9)
    ordinary = PepsTDVP(state, terms, preconditioner_rank=0, **options)
    reference, baseline_info = ordinary.velocity()
    solve = _tdvp_torch.solve_cg

    def fail_preconditioned(*args, precondition=None, **kwargs):
        if precondition is not None:
            raise _tdvp_torch.CGFailure("iteration_limit", cg_iterations=3)
        return solve(*args, **kwargs)

    monkeypatch.setattr(_tdvp_torch, "solve_cg", fail_preconditioned)
    driver = PepsTDVP(state, terms, preconditioner_rank=12, **options)
    velocity, info = driver.velocity()
    assert info.preconditioner_rank == 0
    assert info.cg_iterations == baseline_info.cg_iterations + 3
    assert info.metric_matvecs == baseline_info.metric_matvecs + 12
    for site in velocity:
        np.testing.assert_array_equal(velocity[site], reference[site])


def _projected_velocity(state, driver):
    tensors, _ = driver.velocity()
    ket = _dense_ket(state)
    work = state.copy()
    tangent = np.zeros_like(ket)
    for site, velocity in tensors.items():
        work[site].modify(data=velocity)
        tangent += _dense_ket(work)
        work[site].modify(data=state[site].data)
    norm = np.linalg.norm(ket)
    ket = ket / norm
    return (tangent - ket * np.vdot(ket, tangent)) / norm


def test_tdvp_bond_balancing_reduces_gauge_dependence(equivalent_peps_pair):
    pytest.importorskip("torch")
    state, gauged = equivalent_peps_pair
    x = np.array([[0, 1], [1, 0]])
    z = np.diag([1, -1])
    terms = {
        (1, 2): x,
        ((1, 1), (1, 2)): 0.4 * np.kron(z, x),
        ((0, 1), (1, 1)): np.kron(x, x),
    }
    options = dict(boundary_chi=4, ridge=1e-3, tol=1e-9)
    original = PepsTDVP(state, terms, **options)
    rescaled = PepsTDVP(gauged, terms, **options)
    first = _projected_velocity(state, original)
    second = _projected_velocity(gauged, rescaled)
    baseline = np.linalg.norm(first - second) / np.linalg.norm(first)

    original = PepsTDVP(state, terms, balance_sweeps=8, **options)
    rescaled = PepsTDVP(gauged, terms, balance_sweeps=8, **options)
    first = _projected_velocity(state, original)
    second = _projected_velocity(gauged, rescaled)
    balanced = np.linalg.norm(first - second) / np.linalg.norm(first)
    assert baseline > 1e-3
    assert balanced < 0.02 * baseline
    assert balanced < 1e-3

    original.step(0.01)
    rescaled.step(0.01)
    left = _dense_ket(original.get_state())
    right = _dense_ket(rescaled.get_state())
    assert np.linalg.norm(left - right) / np.linalg.norm(left) < 5e-5


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_gram_balancing_transports_velocity_under_mixed_gauge(equivalent_peps_pair, backend):
    pytest.importorskip(backend)
    state, _ = equivalent_peps_pair
    gauged = state.copy()
    sites = (1, 1), (1, 2)
    bond = gauged.bond(*sites)
    first, second = (gauged[site] for site in sites)
    gauge = np.array([[0.6, 0.4j], [0.2, 1.5]])
    axis_first, axis_second = first.inds.index(bond), second.inds.index(bond)
    a = np.moveaxis(first.data, axis_first, -1)
    b = np.moveaxis(second.data, axis_second, 0)
    first.modify(data=np.moveaxis(a @ gauge, -1, axis_first))
    inverse_b = np.linalg.solve(gauge, b.reshape(2, -1)).reshape(b.shape)
    second.modify(data=np.moveaxis(inverse_b, 0, axis_second))
    np.testing.assert_allclose(_dense_ket(state), _dense_ket(gauged), atol=1e-12)

    terms = {(1, 1): np.array([[0, 1], [1, 0]])}
    options = dict(backend=backend, boundary_chi=4, ridge=1e-3, tol=1e-9, balance_sweeps=8)
    diagonal = [PepsTDVP(psi, terms, **options) for psi in (state, gauged)]
    gram = [PepsTDVP(psi, terms, balance_mode="gram", **options) for psi in (state, gauged)]
    diag_delta = np.linalg.norm(
        _projected_velocity(state, diagonal[0]) - _projected_velocity(gauged, diagonal[1])
    )
    gram_delta = np.linalg.norm(
        _projected_velocity(state, gram[0]) - _projected_velocity(gauged, gram[1])
    )
    assert gram_delta < diag_delta * 0.05
    assert gram_delta < 1e-4
    for driver in gram:
        driver.step(0.01)
        driver.step(0.01)
    left, right = (_dense_ket(driver.get_state()) for driver in gram)
    left, right = left / np.linalg.norm(left), right / np.linalg.norm(right)
    overlap = np.vdot(right, left)
    assert np.linalg.norm(left - overlap / abs(overlap) * right) < 2e-6


def test_truncated_torch_velocity_matches_jax_and_retains_no_gradient(
    equivalent_peps_pair, monkeypatch
):
    torch = pytest.importorskip("torch")
    pytest.importorskip("jax")

    def reject_autograd(*args, **kwargs):
        pytest.fail("Explicit Torch TDVP must not call autograd.")

    monkeypatch.setattr(torch.autograd, "grad", reject_autograd)
    monkeypatch.setattr(torch.autograd, "backward", reject_autograd)
    state, _ = equivalent_peps_pair
    native = state.copy()
    native.apply_to_arrays(lambda array: torch.tensor(array, requires_grad=True))
    x = np.array([[0, 1], [1, 0]])
    y = np.array([[0, -1j], [1j, 0]])
    terms = {
        (1, 1): x,
        ((1, 2), (1, 1)): np.kron(y, x),
        ((0, 1), (1, 1)): 0.3 * np.kron(x, x),
    }
    options = dict(boundary_chi=4, ridge=1e-3, tol=1e-9, balance_sweeps=4)
    reference = PepsTDVP(state, terms, backend="jax", **options)
    torch_terms = {
        k: torch.tensor(v, dtype=torch.complex128, requires_grad=True) for k, v in terms.items()
    }
    driver = PepsTDVP(native, torch_terms, **options)
    expected, exact_info = reference.velocity()
    velocity, info = driver.velocity()
    np.testing.assert_allclose(info.energy, exact_info.energy, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(info.shift, exact_info.shift, rtol=1e-8)
    for site, tensor in velocity.items():
        assert tensor.device == native[site].data.device
        assert tensor.dtype == native[site].data.dtype
        assert not tensor.requires_grad
        np.testing.assert_allclose(tensor.numpy(), expected[site], rtol=1e-6, atol=1e-7)
    assert all(tensor.data.requires_grad for tensor in native.tensors)

    reference.step(0.01)
    driver.step(0.01)
    result = driver.get_state()
    reference_state = reference.get_state()
    for site in np.ndindex(state.Lx, state.Ly):
        assert not result[site].data.requires_grad
        np.testing.assert_allclose(
            result[site].data.numpy(), reference_state[site].data, rtol=1e-7, atol=1e-8
        )
