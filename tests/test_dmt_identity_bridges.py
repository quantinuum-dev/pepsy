"""Exact transport of shared identity channels through DMT windows."""

import numpy as np
import pytest

from examples.dmt_2d_dynamics import apply_density
from pepsy.operators import PauliMPO, _pauli_dmt, rzz
from pepsy.optimizers import MpoOptimizer, PauliDMT
from test_mpo_dmt_replay import dense, embed, mixture
from test_pauli_dmt_dense_gates import driver, unitary, zz
from test_pauli_dmt_large import product_mixture


@pytest.fixture
def expanded(monkeypatch):
    """Record which sites materialize a transfer action on a state core."""
    calls = []
    einsum = _pauli_dmt._einsum

    def record(equation, *args):
        if equation == "abp,xyqp->axbyq":
            calls.append(args[1])
        return einsum(equation, *args)

    monkeypatch.setattr(_pauli_dmt, "_einsum", record)
    return calls


@pytest.mark.parametrize("absorb", ["left", "right"])
@pytest.mark.parametrize("gate,dtype", [
    (zz(0.), "float32"), (zz(.31), "float64"), (unitary(), "complex128"),
])
def test_only_endpoints_expand_and_exact_target_is_canonical(expanded, absorb, gate, dtype):
    run = driver(rank=3, dtype=dtype)
    expected = apply_density(run.physical_state.to_dense(), gate, (4, 1), 6)
    start, ops = run.compile_gate(gate, (4, 1))
    report = run.apply_transfer_mpo(start, ops, absorb=absorb)
    assert len(expanded) == 2 and expanded[0] is ops[0] and expanded[1] is ops[-1]
    assert run.trace_guard_active and not report.preservation_errors
    tol = 2e-6 if dtype == "float32" else 2e-13
    np.testing.assert_allclose(run.physical_state.to_dense(), expected, atol=tol, rtol=0)
    center = 1 if absorb == "left" else 4
    assert run.info_c["cur_orthog"] == (center, center)
    for i, core in enumerate(run._workspace.cores):
        assert core.dtype == dtype
        if i != center:
            axis = 1 if i < center else 0
            matrix = np.moveaxis(core, axis, 0).reshape(core.shape[axis], -1)
            np.testing.assert_allclose(matrix @ matrix.conj().T, np.eye(len(matrix)), atol=tol, rtol=0)


@pytest.mark.parametrize("absorb", ["left", "right"])
def test_lossy_interval_matches_fully_expanded_bridge(absorb):
    fast = driver(rank=6, cap=12)
    reference = driver(rank=6, cap=12)
    start, ops = fast.compile_gate(rzz(.41), (0, 5))
    report = fast.apply_transfer_mpo(start, ops, absorb=absorb)
    reference.apply_transfer_mpo(start, [op.copy() for op in ops], absorb=absorb)
    assert any(b.discarded_weight > 0 for b in report.bond_reports)
    np.testing.assert_allclose(fast.physical_state.to_dense(), reference.physical_state.to_dense(),
                               atol=2e-12, rtol=0)


def test_matrix_unit_replay_transports_shared_identity(expanded):
    state, _, _ = mixture(5, rank=2)
    gate, sites = zz(.23), (4, 0)
    full = embed(gate, sites, 5)
    expected = full @ dense(state) @ full.conj().T
    opt = MpoOptimizer(state, [(gate, sites)], chi=16, mode="dmt", contraction_opt="greedy")
    result = opt.run(cutoff=0., dmt_check_regions=False, fidelity_samples=0)
    assert len(expanded) == 2
    np.testing.assert_allclose(dense(result), expected, atol=2e-13, rtol=0.)


def test_mutated_shared_bridge_stays_explicit_even_for_one_ulp(expanded):
    run = driver()
    start, ops = run.compile_gate(rzz(.2), (0, 5))
    run.apply_transfer_mpo(start, ops)
    assert len(expanded) == 2
    expanded.clear()
    ops[1][0, 0, 0, 0] = np.nextafter(1., 2.)
    run.apply_transfer_mpo(start, ops)
    assert len(expanded) == len(ops)


def test_trace_guard_detects_transport_error_and_rolls_back(monkeypatch):
    run = driver()
    start, ops = run.compile_gate(rzz(.4), (1, 4))
    before = run.state.to_dense()
    info = dict(run.info_c)
    original = _pauli_dmt._PauliDMTWorkspace._factor_interval

    def corrupt(self, far, near, **kwargs):
        original(self, far, near, **kwargs)
        if kwargs.get("bridge_width") == 4:
            self.cores[near] = self.cores[near] * 1.01

    monkeypatch.setattr(_pauli_dmt._PauliDMTWorkspace, "_factor_interval", corrupt)
    with pytest.raises(FloatingPointError, match="target trace"):
        run.apply_transfer_mpo(start, ops)
    np.testing.assert_array_equal(run.state.to_dense(), before)
    assert run.info_c == info and run.summary.gates == 0


@pytest.mark.parametrize("option", ["check_regions", "measure_errors", "rdm_check_every",
                                    "protected_observables"])
def test_target_diagnostics_have_complete_cores(option, expanded):
    state = product_mixture(6, rank=2)[0]
    value = {"rdm_check_every": 1, "protected_observables": state}.get(option, True)
    run = PauliDMT(state, max_bond=64, **{option: value})
    start, ops = run.compile_gate(rzz(.4), (0, 5))
    report = run.apply_transfer_mpo(start, ops)
    assert len(expanded) == len(ops)
    assert not report.preservation_errors
    expected = apply_density(state.to_dense(), zz(.2), (0, 5), 6)
    np.testing.assert_allclose(run.physical_state.to_dense(), expected, atol=2e-13, rtol=0)


def test_torch_trainable_identity_retains_each_occurrence_in_gradient(expanded):
    torch = pytest.importorskip("torch")
    zero = torch.tensor([.5, 0., 0., .5], dtype=torch.float64).reshape(1, 1, 4)
    run = PauliDMT(PauliMPO.from_pauli_cores([zero] * 4), max_bond=16)
    endpoint = torch.eye(4, dtype=torch.float64).reshape(1, 1, 4, 4)
    bridge = endpoint.clone().requires_grad_()
    run.apply_transfer_mpo(0, [endpoint, bridge, bridge, endpoint])
    assert len(expanded) == 4
    (gradient,) = torch.autograd.grad(run.state.to_dense().trace().real, bridge)
    assert gradient[0, 0, 0, 0].item() == pytest.approx(2.)


def test_forward_mode_identity_tangent_also_disables_implicit_transport():
    torch = pytest.importorskip("torch")
    bridge = torch.eye(4, dtype=torch.float64).reshape(1, 1, 4, 4)
    assert _pauli_dmt._fixed_identity_bridge(bridge)
    with torch.autograd.forward_ad.dual_level():
        dual = torch.autograd.forward_ad.make_dual(bridge, torch.ones_like(bridge))
        assert not dual.requires_grad
        assert not _pauli_dmt._fixed_identity_bridge(dual)
