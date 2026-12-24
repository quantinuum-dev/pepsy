"""Canonical-center diagnostics for the persistent Pauli DMT driver."""

import math

import numpy as np
import pytest
from scipy.linalg import expm

from pepsy.operators import PauliMPO
from pepsy.operators import _pauli_dmt as kernel
from pepsy.optimizers import PauliDMT
from test_pauli_dmt import _density


@pytest.mark.parametrize("mode", ["conjugate", "heisenberg"])
@pytest.mark.parametrize("method", ["protected-svd", "optimized"])
def test_overlap_uses_only_the_canonical_pair(monkeypatch, mode, method):
    state = _density()
    plain = PauliDMT(state, max_bond=10, mode=mode, truncation=method)
    run = PauliDMT(state, max_bond=10, mode=mode, truncation=method, track_overlap=True)
    assert plain.report.hs_overlap_product is None and plain.report.hs_error_sum is None
    assert run.report.hs_overlap_product == 1. and run.report.hs_error_sum == 0.
    h = PauliMPO.from_terms(2, [(1., "XY"), (.37, "IZ")]).to_dense()
    gate = expm(-.37j * h)

    def forbidden(*args, **kwargs):
        pytest.fail("Tracking a split should not scan regions or contract a difference MPO")

    monkeypatch.setattr(kernel._PauliDMTWorkspace, "_marginal_panels", forbidden)
    monkeypatch.setattr(kernel, "_canonical_difference_norm", forbidden)
    product, total = 1., 0.
    for j in (2, 3, 1, 2):
        u = np.kron(np.kron(np.eye(2**j), gate), np.eye(2**(4-j)))
        if mode == "heisenberg":
            u = u.conj().T
        target = u @ run.state.to_dense() @ u.conj().T
        report = run.apply_gate(gate, (j, j+1))
        baseline = plain.apply_gate(gate, (j, j+1))
        assert baseline.squared_hs_overlap is None and baseline.global_hs_error is None
        assert report.max_local_rdm_error is None
        actual = run.state.to_dense()
        error = np.linalg.norm(actual-target)
        overlap = abs(np.vdot(actual, target))**2 / (np.linalg.norm(target)*np.linalg.norm(actual))**2
        product *= overlap
        total += error
        assert report.squared_hs_overlap == pytest.approx(overlap, abs=2e-13)
        assert report.global_hs_error == pytest.approx(error, abs=2e-13)
        assert run.report.hs_overlap_product == pytest.approx(product, abs=2e-13)
        assert report.hs_error_sum == pytest.approx(total, abs=2e-13)
        for a, b in zip(run.state.to_pauli_cores(), plain.state.to_pauli_cores()):
            np.testing.assert_array_equal(a, b)
    assert total > 1.e-6 and product < 1.
    run.sync_canonicalization(0)
    assert run.report.hs_overlap_product == report.hs_overlap_product
    assert run.report.hs_error_sum == report.hs_error_sum


def test_interval_distinguishes_split_product_from_gate_distance(monkeypatch):
    state = _density()
    ident = np.eye(4, dtype=state.to_pauli_cores()[0].dtype).reshape(1, 1, 4, 4)
    run = PauliDMT(state, max_bond=10, track_overlap=True, measure_errors=True)
    r = run.apply_transfer_mpo(1, [ident]*4)
    assert len(r.bond_reports) == 3
    assert r.hs_overlap_product == pytest.approx(math.prod(b.squared_hs_overlap for b in r.bond_reports))
    assert r.hs_error_sum == pytest.approx(sum(b.global_hs_error for b in r.bond_reports))
    assert r.global_hs_error == pytest.approx(np.linalg.norm(state.to_dense()-run.state.to_dense()))
    assert r.global_hs_error <= r.hs_error_sum + 1.e-13
    assert r.max_local_rdm_error < 1.e-12
    previous = run.report
    split = kernel._PauliDMTWorkspace.split_pair

    def reject_second(workspace, *args, **kwargs):
        if workspace.reports:
            raise RuntimeError("injected second split failure")
        return split(workspace, *args, **kwargs)

    monkeypatch.setattr(kernel._PauliDMTWorkspace, "split_pair", reject_second)
    with pytest.raises(RuntimeError, match="injected"):
        run.apply_transfer_mpo(1, [ident]*4)
    assert run.report == previous


def test_evolve_accumulates_across_steps_without_storing_all_reports():
    state = _density()
    a, b = (PauliDMT(state, max_bond=10, track_overlap=True) for _ in range(2))
    terms = [np.diag([1., -1., -1., 1.])]*5
    a.evolve(terms, dt=.08, steps=2)
    b.evolve(terms, dt=.08)
    first = b.report
    b.evolve(terms, dt=.08)
    assert len(a.report.bond_reports) == len(first.bond_reports) == 8
    assert a.report.hs_overlap_product == pytest.approx(b.report.hs_overlap_product)
    assert a.report.hs_error_sum == pytest.approx(b.report.hs_error_sum)
    assert a.report.hs_error_sum > first.hs_error_sum > 0.
    assert a.report.global_hs_error is None


def test_center_distance_distinguishes_norm_gain_phase_and_zero():
    for scale in (1.e-170, 1., 1.e170):
        x = scale * np.array([[1j, 0.]])
        y = scale * np.array([[2., 2.]])
        err, log_value = kernel._center_distances(x, y)
        assert err / scale == pytest.approx(3.)
        assert math.exp(log_value) == pytest.approx(.5)
        assert kernel._center_distances(x, 0*x)[1] is None
        assert kernel._center_distances(0*x, y)[1] is None
        assert kernel._center_distances(x, x[:, ::-1])[1] == -math.inf
    with pytest.raises(ValueError, match="track_overlap"):
        PauliDMT(_density(), max_bond=10, track_overlap=1)


def test_real_pauli_relaxation_needs_the_cross_term():
    z = np.array([.5, 0., 0., .5]).reshape(1, 1, 4)
    state = PauliMPO.from_pauli_cores([z, z])
    gate = expm(-.45j * np.fliplr(np.eye(4)))
    target = gate @ state.to_dense() @ gate.conj().T
    run = PauliDMT(state, max_bond=1, regions=[(0, 1)], constraint_mode="relaxed",
                   constraint_weight=0., track_overlap=True)
    with pytest.warns(RuntimeWarning, match="relaxed"):
        split = run.apply_gate(gate, (0, 1))
    actual = run.state.to_dense()
    assert split.constraints_relaxed
    assert split.squared_hs_overlap == pytest.approx(
        abs(np.vdot(actual, target))**2 / (np.linalg.norm(actual)*np.linalg.norm(target))**2
    )
    assert split.global_hs_error == pytest.approx(np.linalg.norm(actual-target))
    ratio = np.linalg.norm(actual)**2 / np.linalg.norm(target)**2
    assert abs(split.squared_hs_overlap - ratio) > .1


def test_center_distance_is_detached_on_torch():
    torch = pytest.importorskip("torch")
    from pepsy.backends import TorchLinalgConfig

    rho = _density()
    cores = [torch.tensor(a.real, dtype=torch.float64) for a in rho.to_pauli_cores()]
    state = PauliMPO.from_pauli_cores(cores)
    grads = []
    with TorchLinalgConfig(stabilized=True, svd_gap_rtol=1e-9).activated():
        for enabled in (False, True):
            theta = torch.tensor(.17, dtype=torch.float64, requires_grad=True)
            u = torch.diag(torch.exp(1j * theta * torch.arange(4, dtype=theta.dtype)))
            run = PauliDMT(state, max_bond=10, track_overlap=enabled)
            r = run.apply_gate(u, (2, 3))
            if enabled:
                assert isinstance(r.squared_hs_overlap, float)
            probe = PauliMPO.from_terms(6, [(1., "IIXIII")])
            probe.inner(run.state).real.backward()
            grads.append(theta.grad.item())
    assert np.isfinite(grads).all()
    assert abs(grads[0]) > 1.e-8
    assert grads[0] == pytest.approx(grads[1])
