"""Independent four-qubit checks for factorized PEPO density protection."""

import numpy as np
import pytest
import quimb.tensor as qtn

from pepsy.operators import PauliPEPO
from pepsy.optimizers import PepoOptimizer


def _initial():
    ket = np.array([1.0, 1j]) / np.sqrt(2)
    local = np.outer(ket, ket.conj())
    state = qtn.PEPO_product_operator([[local, local], [local, local]])
    # Product constructors can put bra first. Set +Y in named (upper, lower)
    # order so the coefficient check is independent of the input axis order.
    for site in state.gen_site_coos():
        t = state[site]
        data = local if t.inds[-2] == state.upper_ind(site) else local.T
        t.modify(data=data.reshape(t.shape))
    return state


def _gates():
    rng = np.random.default_rng(123)

    def unitary(d):
        return np.linalg.qr(rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)))[0]

    # The fourth edge has dimension one, so the first three updates form a tree.
    return [
        (unitary(2), ((1, 0),)),
        (unitary(4), ((0, 1), (0, 0))),
        (unitary(4), ((1, 0), (1, 1))),
        (unitary(4).reshape((2,) * 4), ((1, 1), (0, 1))),
        (unitary(4), ((0, 0), (1, 0))),
    ]


def _dense(start, gates):
    for gate, sites in gates:
        axes = [2 * x + y for x, y in sites]
        order = axes + [i for i in range(4) if i not in axes] + [4]
        d = 2 ** len(axes)
        perm = np.eye(16).reshape(2, 2, 2, 2, 16).transpose(order)
        action = (gate.reshape(d, d) @ perm.reshape(d, -1)).reshape(perm.shape)
        unitary = action.transpose(np.argsort(order)).reshape(16, 16)
        start = unitary @ start @ unitary.conj().T
    return start


def _reduce(rho, traced):
    n = 4
    data = rho.reshape((2,) * 8)
    for site in sorted(traced, reverse=True):
        data = np.trace(data, axis1=site, axis2=n + site)
        n -= 1
    return data.reshape(2**n, 2**n)


def test_native_storage_and_labels():
    state = _initial()
    np.testing.assert_allclose(
        _reduce(state.to_dense(), (1, 2, 3)), np.array([[1.0, -1j], [1j, 1.0]]) / 2, atol=1e-14
    )
    state.upper_ind_id = "u{}-{}"
    state.lower_ind_id = "l{}-{}"
    state.exponent = 0.75
    state[0, 0].transpose_(*reversed(state[0, 0].inds))
    native = PauliPEPO.from_pepo(state)
    assert all(t.dtype == "float64" for t in native.network)
    core = native.network[0, 0].data.reshape(-1)
    np.testing.assert_allclose(core, np.array([1.0, 0.0, 1.0, 0.0]) / np.sqrt(2), atol=1e-14)
    restored = native.to_pepo()
    assert restored.exponent == state.exponent
    for site in state.gen_site_coos():
        assert state[site].inds == restored[site].inds
        assert state[site].tags == restored[site].tags
    np.testing.assert_allclose(restored.to_dense(), state.to_dense(), atol=1e-13)
    rebuilt = PauliPEPO(native.network, lower_ind_id=state.lower_ind_id)
    np.testing.assert_allclose(rebuilt.to_pepo().to_dense(), state.to_dense(), atol=1e-13)


@pytest.mark.parametrize("basis", ["real-pauli", "computational"])
@pytest.mark.parametrize("environment", ["su", "bp"])
@pytest.mark.filterwarnings("ignore:Belief propagation did not converge")
def test_weighted_lossless_gates_and_input_ownership(basis, environment):
    state, gates = _initial(), _gates()
    initial = state.to_dense().copy()
    gates[0] = (np.diag([1.0, 0.7j]), (1, 0))
    opt = PepoOptimizer(
        state,
        gates,
        mode="protected-svd",
        basis=basis,
        environment=environment,
        chi=16,
        pauli_weight=0.6,
        bp_iterations=2,
        bp_damping=0.2,
    )
    output = opt.run()
    gates[0] = (gates[0][0], ((1, 0),))
    np.testing.assert_allclose(output.to_dense(), _dense(initial, gates), atol=1e-12)
    np.testing.assert_array_equal(state.to_dense(), initial)
    assert len(opt.get_step_records()) == 4
    for record in opt.get_step_records():
        assert record["trace_iterations"] <= 2
        assert ("norm_iterations" in record) == (environment == "bp")
        assert record["protected_residual"] < 1e-12


@pytest.mark.parametrize("basis", ["real-pauli", "computational"])
@pytest.mark.parametrize("environment", ["su", "bp"])
@pytest.mark.parametrize("method,chi", [("protected-svd", 8), ("optimized", 8), ("projected", 4)])
def test_lossy_tree_protects_physical_marginals(basis, environment, method, chi):
    state = _initial()
    gates = _gates()[:4]
    target = _dense(state.to_dense(), gates)
    opt = PepoOptimizer(
        state,
        gates,
        mode="protected-svd",
        basis=basis,
        environment=environment,
        chi=chi,
        pauli_weight=0.7,
        truncation=method,
        bp_iterations=25,
    )
    output = opt.run()
    actual = output.to_dense()
    assert output.max_bond() <= chi
    assert np.linalg.norm(actual - target) > 1e-5
    np.testing.assert_allclose(_reduce(actual, (0, 2)), _reduce(target, (0, 2)), atol=1e-11)
    if method != "projected":
        for axis in [0, 2]:
            np.testing.assert_allclose(
                _reduce(actual, (axis,)), _reduce(target, (axis,)), atol=1e-11
            )
    if basis == "real-pauli":
        np.testing.assert_allclose(actual, actual.conj().T, atol=1e-13)
    report = opt.get_step_records()[-1]
    assert report["target_rank"] > report["kept_rank"]
    assert report["trace_converged"]
    assert report["trace_error"] < 1e-12
    assert report["protected_residual"] < 1e-12


def test_native_replay_returns_unweighted_cores_and_rebuilds_messages():
    state = PauliPEPO.from_pepo(_initial())
    before = state.to_pepo().to_dense()
    gates = _gates()[:2]
    opt = PepoOptimizer(state, gates, mode="protected-svd", chi=4, pauli_weight=0.4)
    first = opt.run()
    second = opt.run()
    assert isinstance(second, PauliPEPO)
    assert all(t.dtype == "float64" for t in second.network)
    np.testing.assert_allclose(first.to_pepo().to_dense(), _dense(before, gates), atol=1e-12)
    np.testing.assert_allclose(second.to_pepo().to_dense(), _dense(before, gates * 2), atol=1e-12)
    np.testing.assert_array_equal(state.to_pepo().to_dense(), before)


def test_trace_only_and_infeasible_pair_are_distinct():
    state, gates = _initial(), _gates()[:4]
    opt = PepoOptimizer(
        state,
        gates,
        mode="protected-svd",
        chi=2,
        protection="trace",
        truncation="projected",
        bp_iterations=25,
    )
    assert abs(np.trace(opt.run().to_dense()) - 1) < 1e-11
    initial = state.to_dense().copy()
    opt = PepoOptimizer(state, gates, mode="protected-svd", chi=2, truncation="projected")
    with pytest.raises(ValueError, match="needs"):
        opt.run()
    np.testing.assert_array_equal(opt.state.to_dense(), initial)
    assert not opt.get_step_records()


def test_complex_virtual_gauge_and_finite_inputs():
    state = _initial()
    state[0, 0].modify(data=1j * state[0, 0].data)
    state[0, 1].modify(data=-1j * state[0, 1].data)
    with pytest.raises(ValueError, match="locally real"):
        PauliPEPO.from_pepo(state)
    gates = _gates()[:2]
    opt = PepoOptimizer(state, gates, mode="protected-svd", chi=4)
    np.testing.assert_allclose(opt.run().to_dense(), _dense(state.to_dense(), gates), atol=1e-12)
    opt.gates.append((np.full((4, 4), np.nan), ((0, 0), (0, 1))))
    before = opt.state.to_dense()
    with pytest.raises(ValueError, match="finite"):
        opt.run()
    np.testing.assert_array_equal(opt.state.to_dense(), before)


def test_complex_core_norm_and_linear_trace_on_a_tree():
    # A complex virtual gauge changes the norm messages. Both one-sided
    # density constraints must still be linear in the operator.
    state = PepoOptimizer(
        _initial(), _gates()[:3], mode="protected-svd", chi=4, basis="real-pauli"
    ).run()
    a, b = (0, 0), (0, 1)
    ix = state.bond(a, b)
    gauge = np.diag(np.array([1 + 1j, 2 - 1j, -1j, 0.8 + 0.1j]))
    gauge[1, 2] = 0.35j
    state[a].gate_(gauge, ix)
    state[b].gate_(np.linalg.inv(gauge).T, ix)
    gates = _gates()[3:4]
    target = _dense(state.to_dense(), gates)
    opt = PepoOptimizer(
        state,
        gates,
        mode="protected-svd",
        chi=8,
        environment="bp",
        bp_iterations=25,
        pauli_weight=0.6,
    )
    out = opt.run().to_dense()
    for axis in (0, 2):
        np.testing.assert_allclose(_reduce(out, (axis,)), _reduce(target, (axis,)), atol=1e-11)
    assert opt.get_step_records()[0]["border_residual"] < 1e-11


@pytest.mark.filterwarnings("ignore:Belief propagation did not converge")
def test_loop_records_frozen_defect_separately_from_physical_error():
    state, gates = _initial(), _gates()
    gates.append(gates[1])
    opt = PepoOptimizer(
        state,
        gates,
        mode="protected-svd",
        basis="real-pauli",
        chi=8,
        environment="bp",
        bp_iterations=1,
        bp_tol=1e-12,
    )
    out = opt.run().to_dense()
    record = opt.get_step_records()[-1]
    assert record["protected_residual"] < 1e-11
    assert not record["norm_converged"]
    assert record["norm_residual"] > 1e-12
    assert np.isfinite(out).all()
    assert np.linalg.norm(out - out.conj().T) < 1e-11
    assert np.linalg.norm(_reduce(out - _dense(state.to_dense(), gates), (2, 3))) > 1e-6


def test_native_mode_and_input_limits():
    native = PauliPEPO.from_pepo(_initial())
    with pytest.raises(ValueError, match="protected-svd"):
        PepoOptimizer(native, chi=4)
    with pytest.raises(ValueError, match="real-pauli"):
        PepoOptimizer(native, mode="protected-svd", chi=4, basis="computational")
    with pytest.raises(ValueError, match="protected-svd"):
        PepoOptimizer(_initial(), chi=4, pauli_weight=0.5)
    with pytest.raises(TypeError, match="float64"):
        PauliPEPO.from_pepo(_initial().astype("complex64"))
    with pytest.raises(ValueError, match="open boundaries"):
        PauliPEPO.from_pepo(qtn.PEPO_product_operator([[np.eye(2)] * 3] * 3, cyclic=True))


@pytest.mark.parametrize(
    "option,value",
    [
        ("basis", "wrong"),
        ("environment", "wrong"),
        ("pauli_weight", 0.0),
        ("pauli_weight", np.nan),
        ("bp_iterations", 0),
        ("bp_damping", 1.0),
        ("bp_tol", -1.0),
        ("max_weighted_norm_ratio", 0.99),
        ("max_weighted_norm_ratio", np.inf),
        ("max_weighted_norm_ratio", True),
        ("protection", "wrong"),
        ("truncation", "wrong"),
    ],
)
def test_invalid_controls(option, value):
    with pytest.raises(ValueError, match=option):
        PepoOptimizer(_initial(), mode="protected-svd", chi=4, **{option: value})


def _parity_path(scale):
    """(I + ZZZZ)/16 with compensating gauges on both exterior bonds."""
    state = PauliPEPO.from_pepo(_initial())
    net = state.network
    path = [(0, 0), (0, 1), (1, 1), (1, 0)]
    for j, site in enumerate(path):
        t = net[site]
        physical = net.site_ind(site)
        active = [net.bond(a, b) for a, b in zip(path, path[1:]) if site in (a, b)]
        other = [i for i in t.inds if i not in active and i != physical]
        order = other + active + [physical]
        data = np.zeros([1] * len(other) + [2] * len(active) + [4])
        data[0, 0, 0] = 1
        data[int(len(active) == 2), 1, 3] = scale if j in (1, 2) else 1 / scale
        t.modify(data=data.transpose([order.index(i) for i in t.inds]) / np.sqrt(2))
    return state


def test_reality_check_is_local_to_each_virtual_slice():
    op = _parity_path(1e-14).to_pepo()
    edge = ((0, 1), (1, 1))
    for site, phase in zip(edge, (1j, -1j)):
        op[site].gate_(np.diag([1.0, phase]), op.bond(*edge))
    np.testing.assert_allclose(op.to_dense(), _parity_path(1.0).to_pepo().to_dense(), atol=1e-14)
    with pytest.raises(ValueError, match="locally real"):
        PauliPEPO.from_pepo(op)
    out = PepoOptimizer(op, [(np.eye(4), edge)], chi=8, mode="protected-svd").run()
    np.testing.assert_allclose(out.to_dense(), op.to_dense(), atol=1e-12)


@pytest.mark.parametrize("mode", ["weighted-svd", "protected-svd"])
@pytest.mark.parametrize("env", ["su", "bp"])
def test_extreme_gauge_preserves_parity(mode, env):
    op = _parity_path(1e-8)
    expected = op.to_pepo().to_dense()
    before = [t.data.copy() for t in op.network]
    gates = [(np.eye(4), ((0, 1), (1, 1)))]
    opt = PepoOptimizer(op, gates, chi=8, mode=mode, environment=env, cutoff=0.0)
    out = opt.run()
    assert opt.get_step_records()[0]["kept_rank"] == 2
    np.testing.assert_allclose(out.to_pepo().to_dense(), expected, atol=1e-13)
    for old, t in zip(before, op.network):
        np.testing.assert_array_equal(old, t.data)


@pytest.mark.parametrize("env", ["su", "bp"])
@pytest.mark.parametrize("mode", ["weighted-svd", "protected-svd"])
@pytest.mark.parametrize("basis", ["real-pauli", "computational"])
def test_tiny_weights_allow_exact_replay_and_reject_lossy(mode, env, basis):
    state = _initial()
    gates = _gates()[:4]
    kw = dict(mode=mode, basis=basis, environment=env, pauli_weight=1e-4, cutoff=0.0)
    opt = PepoOptimizer(state, gates, chi=16, **kw)
    np.testing.assert_allclose(opt.run().to_dense(), _dense(state.to_dense(), gates), atol=1e-12)
    report = opt.get_step_records()[-1]
    assert report["solver"] == "unweighted-exact"
    assert report["kept_rank"] == 16
    assert report["metric_weight"] == 1.0
    opt = PepoOptimizer(state, gates, chi=8, **kw)
    with pytest.raises(ValueError, match="pauli_weight"):
        opt.run(physical_diagnostics="trace")
    np.testing.assert_array_equal(opt.state.to_dense(), state.to_dense())
    assert not opt.get_step_records() and not opt.get_physical_diagnostics()


def test_computational_identity_does_not_amplify_roundoff():
    state = qtn.PEPO_product_operator([[np.diag([1.0, 0.0])] * 2] * 2)
    for alpha in (1e-5, 1e-3, 0.4):
        opt = PepoOptimizer(
            state, [(np.eye(4), ((0, 0), (0, 1)))], mode="protected-svd", chi=8, pauli_weight=alpha
        )
        np.testing.assert_allclose(opt.run().to_dense(), state.to_dense(), atol=1e-11)


@pytest.mark.parametrize("env", ["su", "bp"])
def test_signed_trace_restart_and_zero_trace_guard(env):
    op = PauliPEPO.from_pepo(_initial())
    net = op.network
    for x, y in net.gen_site_coos():
        t = net[x, y]
        f = 0.5 if y else 1.0
        t.modify(data=np.array([f, 0.0, 0.0, f]).reshape(t.shape))
    edge = ((0, 0), (0, 1))
    for site, f in zip(edge, (0.5, 1.0)):
        net[site].gate_(np.array([[f], [-f]]), net.bond(*edge))
    kw = dict(chi=4, mode="protected-svd", environment=env, bp_iterations=20)
    opt = PepoOptimizer(op, [(np.eye(4), edge)], **kw)
    actual = opt.run().to_pepo().to_dense()
    assert opt.get_step_records()[0]["trace_restarted"]
    np.testing.assert_allclose(actual, np.diag([1.0] + [0.0] * 15), atol=1e-13)
    with pytest.raises(ValueError, match="Zero PEPO target"):
        PepoOptimizer(op, [(np.zeros((4, 4)), edge)], **kw).run()


def test_parallel_seam_bonds_rejected():
    state = qtn.PEPO_product_operator([[np.eye(2)] * 2] * 2, cyclic=True)
    with pytest.raises(ValueError, match="open boundaries"):
        PauliPEPO.from_pepo(state)


@pytest.mark.parametrize("basis", ["real-pauli", "computational"])
def test_weighted_bp_matches_dense_weighted_svd_without_trace_bp(basis, monkeypatch):
    from itertools import product
    from functools import reduce
    from pepsy.optimizers import _pepo_protected as kernel

    monkeypatch.setattr(kernel, "one_norm_bp", lambda *a, **kw: pytest.fail("unneeded trace BP"))
    state, gates = _initial(), _gates()[:4]
    target = _dense(state.to_dense(), gates)
    paulis = [
        np.eye(2),
        np.array([[0, 1], [1, 0]]),
        np.array([[0, -1j], [1j, 0]]),
        np.diag([1.0, -1.0]),
    ]
    strings = list(product(range(4), repeat=4))
    ops = np.stack([reduce(np.kron, [paulis[i] for i in p]) for p in strings]) / 4
    weights = np.array([0.4 ** sum(i != 0 for i in p) for p in strings])
    coeff = np.einsum("pij,ij->p", ops.conj(), target)
    u, s, vh = np.linalg.svd((coeff * weights).reshape(16, 16))
    assert s[7] - s[8] > 1e-6
    kept = ((u[:, :8] * s[:8]) @ vh[:8]).ravel() / weights
    expected = np.einsum("p,pij->ij", kept, ops)
    opt = PepoOptimizer(
        state,
        gates,
        chi=8,
        mode="weighted-svd",
        environment="bp",
        basis=basis,
        pauli_weight=0.4,
        bp_iterations=25,
    )
    np.testing.assert_allclose(opt.run().to_dense(), expected, atol=1e-12, rtol=0)
    report = opt.get_step_records()[-1]
    assert "trace_converged" not in report and "protected_residual" not in report
    assert report["solver"] == "svd" and report["protected_rank_cost"] == 0
    assert report["weighted_pair_error"] == pytest.approx(np.linalg.norm(s[8:]) / np.linalg.norm(s))


def test_plain_cutoff_and_options():
    op = PauliPEPO.from_pepo(_initial())
    opt = PepoOptimizer(op, _gates()[:2], chi=8, mode="weighted-svd", cutoff=0.99)
    assert isinstance(opt.run(), PauliPEPO)
    assert opt.get_step_records()[0]["kept_rank"] == 1
    for option in (dict(protection="pair"), dict(truncation="projected")):
        with pytest.raises(ValueError, match="protected-svd"):
            PepoOptimizer(op, chi=8, mode="weighted-svd", **option)


@pytest.mark.parametrize("native", [False, True])
def test_physical_diagnostics_are_independent_of_frozen_trace(native):
    state = _initial()
    state.exponent = 0.75
    start = state.to_dense()
    op = PauliPEPO.from_pepo(state) if native else state
    opt = PepoOptimizer(
        op,
        _gates(),
        chi=4,
        mode="protected-svd",
        pauli_weight=0.4,
        environment="bp",
        bp_iterations=100,
    )
    out = opt.run(physical_diagnostics="dense")
    data = (out.to_pepo() if native else out).to_dense()
    d = opt.get_physical_diagnostics()
    assert d["initial_trace"] == pytest.approx(np.trace(start))
    assert d["trace"] == pytest.approx(np.trace(data))
    assert d["trace_change"] > 0.1
    assert max(r["trace_error"] for r in opt.get_step_records()) < 1e-10
    assert d["hs_norm"] == pytest.approx(np.linalg.norm(data))
    assert d["hs_norm_ratio"] == pytest.approx(np.linalg.norm(data) / np.linalg.norm(start))
    assert d["hermiticity_error"] == pytest.approx(np.linalg.norm(data - data.conj().T))
    opt.gates = []
    opt.run(physical_diagnostics="trace")
    assert opt.get_physical_diagnostics()["trace"] == pytest.approx(np.trace(data))
    opt.run()
    assert opt.get_physical_diagnostics() == {}


def test_dense_diagnostic_preflight():
    op = qtn.PEPO_product_operator([[np.eye(2)] * 4] * 3)
    opt = PepoOptimizer(op, chi=4, mode="weighted-svd")
    with pytest.raises(ValueError, match="10 qubits"):
        opt.run(physical_diagnostics="dense")


@pytest.mark.parametrize("mode", ["weighted-svd", "protected-svd"])
def test_cached_bp_inputs_include_exterior_one_site_gate(mode):
    # The filter changes both norm and trace maps on a spectator site.
    # A fresh solve on the tree must give the same lossy central split.
    gates = _gates()[:3] + [(np.diag([1.0, 0.3j]), ((0, 0),))]
    last = _gates()[3:4]
    kw = dict(mode=mode, chi=8, environment="bp", pauli_weight=0.4, bp_iterations=25)
    op = PauliPEPO.from_pepo(_initial())
    joined = PepoOptimizer(op, gates + last, **kw).run()
    mid = PepoOptimizer(op, gates, **kw).run()
    fresh = PepoOptimizer(mid, last, **kw).run()
    np.testing.assert_allclose(
        joined.to_pepo().to_dense(), fresh.to_pepo().to_dense(), atol=1e-12, rtol=0
    )


@pytest.mark.parametrize("power", [-110, 85])
def test_bp_extreme_local_scale(power):
    op = PauliPEPO.from_pepo(_initial())
    t = op.network[0, 0]
    t.modify(data=t.data * 10.0**power)
    op.network.exponent = -power
    opt = PepoOptimizer(
        op, [(np.eye(4), ((0, 0), (0, 1)))], chi=4, mode="protected-svd", environment="bp"
    )
    out = opt.run()
    np.testing.assert_allclose(out.to_pepo().to_dense(), _initial().to_dense(), atol=1e-12)


def test_dense_diagnostics_detect_nonhermitian_input():
    state = _initial()
    t = state[0, 0]
    t.modify(data=1j * t.data)
    opt = PepoOptimizer(state, [(np.eye(2), (0, 0))], chi=4, mode="weighted-svd")
    opt.run(physical_diagnostics="dense")
    diagnostics = opt.get_physical_diagnostics()
    assert diagnostics["trace"] == pytest.approx(1j)
    assert diagnostics["hermiticity_error"] == pytest.approx(2.0)


def test_norm_guard_rejects_large_completion_transactionally():
    op = PauliPEPO.from_pepo(_initial())
    opt = PepoOptimizer(op, _gates(), chi=4, mode="protected-svd", max_weighted_norm_ratio=1.1)
    with pytest.raises(FloatingPointError, match="step 3.*weighted norm ratio"):
        opt.run(physical_diagnostics="dense")
    np.testing.assert_array_equal(opt.state.to_pepo().to_dense(), op.to_pepo().to_dense())
    assert not opt.get_step_records() and not opt.get_physical_diagnostics()
    with pytest.raises(ValueError, match="max_weighted_norm_ratio"):
        PepoOptimizer(op, chi=4, mode="weighted-svd", max_weighted_norm_ratio=2.0)


def test_weighted_svd_can_replay_a_traceless_operator():
    op = PauliPEPO.from_pepo(_initial())
    t = op.network[0, 0]
    t.modify(data=np.array([0.0, 1.0, 0.0, 0.0]).reshape(t.shape))
    initial = op.to_pepo().to_dense()
    gates = _gates()[:2]
    opt = PepoOptimizer(op, gates, mode="weighted-svd", chi=4, pauli_weight=0.4)
    out = opt.run(physical_diagnostics="trace")
    np.testing.assert_allclose(out.to_pepo().to_dense(), _dense(initial, gates), atol=1e-13)
    assert abs(opt.get_physical_diagnostics()["trace"]) < 1e-13


@pytest.mark.parametrize("basis", ["real-pauli", "computational"])
@pytest.mark.parametrize("environment", ["su", "bp"])
@pytest.mark.parametrize("chi,level", [(4, "projected-pair"), (8, "pair")])
def test_adaptive_pair_on_tree(basis, environment, chi, level):
    state, gates = _initial(), _gates()[:4]
    target = _dense(state.to_dense(), gates)
    opt = PepoOptimizer(
        state,
        gates,
        mode="protected-svd",
        protection="adaptive",
        basis=basis,
        environment=environment,
        chi=chi,
        pauli_weight=0.4,
        bp_iterations=25,
        bp_schedule="local",
    )
    out = opt.run()
    first, _, report = opt.get_step_records()
    assert first["effective_protection"] == "pair" and not first["rejections"]
    assert first["weighted_svd_error"] is None
    assert report["effective_protection"] == level
    if level == "projected-pair":
        assert report["rejections"] == (("pair", "error"),)
    assert report["weighted_pair_error"] <= 1.25 * report["weighted_svd_error"] + 1e-12
    assert report["weighted_norm_ratio"] <= 1.05
    assert report["pair_residual"] < 1e-12
    assert out.max_bond() <= chi
    np.testing.assert_allclose(_reduce(out.to_dense(), (0, 2)), _reduce(target, (0, 2)), atol=1e-11)


def test_adaptive_tight_pivot_rejects_growth_even_with_precise_borders():
    from pepsy.optimizers._pepo_protected import _compress

    # Rank four with both borders fixed forces A[4,4] = 0.1**2 / 0.001.
    # The projected split can keep the entire pair without that entry.
    matrix = np.diag([1.0, 0.5, 0.25, 0.001, 0.0, 0.0, 0.0, 0.0])
    matrix[3, 4] = matrix[4, 3] = 0.1
    panel = np.eye(4, 8)

    def split(protection):
        opt = PepoOptimizer(_initial(), chi=4, mode="protected-svd", protection=protection)
        return _compress(matrix, panel, panel, opt._protected, 4, 0.0, "rel", 0, exact_only=False)

    a, b, _, strict = split("pair")
    assert (a @ b.T)[4, 4] == pytest.approx(10.0)
    assert strict["weighted_norm_ratio"] > 8 and strict["protected_residual"] < 1e-10
    a, b, s, report = split("adaptive")
    assert len(s) == 4
    assert report["pivot_rcond"] == pytest.approx(0.001)
    assert report["effective_protection"] == "projected-pair"
    assert report["rejections"] == (("pair", "norm"),)
    assert report["weighted_norm_ratio"] <= 1
    np.testing.assert_allclose((a @ b.T)[:, :4], matrix[:, :4], atol=1e-12)


@pytest.mark.parametrize("environment", ["su", "bp"])
def test_adaptive_trace_then_explicit_unprotected_fallback(environment):
    state = PauliPEPO.from_pepo(_initial())
    gates = _gates()[:4]
    kw = dict(chi=2, environment=environment, bp_iterations=25, pauli_weight=0.4)
    protected = dict(mode="protected-svd", protection="adaptive", bp_schedule="local")
    opt = PepoOptimizer(state, gates, **protected, **kw)
    opt.run(physical_diagnostics="dense")
    record = opt.get_step_records()[-1]
    assert record["effective_protection"] == "trace"
    assert record["rejections"] == (("pair", "rank"), ("projected-pair", "rank"))
    assert record["pair_residual"] > 0.01 and record["protected_residual"] < 1e-12
    assert opt.get_physical_diagnostics()["trace_change"] < 1e-12

    opt = PepoOptimizer(state, gates, max_weighted_error_ratio=1.0, **protected, **kw)
    out = opt.run()
    expected = PepoOptimizer(state, gates, mode="weighted-svd", **kw).run()
    np.testing.assert_allclose(out.to_pepo().to_dense(), expected.to_pepo().to_dense(), atol=1e-12)
    record = opt.get_step_records()[-1]
    assert record["effective_protection"] == "none" and record["solver"] == "svd"
    assert record["rejections"][-1] == ("trace", "error")
    assert record["protected_residual"] is record["border_residual"] is None
    assert record["trace_error"] > 1e-6
    assert record["weighted_pair_error"] == pytest.approx(record["weighted_svd_error"])


@pytest.mark.parametrize("alpha,reason", [(1e-4, "pauli_weight"), (0.4, "Zero PEPO target")])
def test_adaptive_keeps_hard_failures_transactional(alpha, reason):
    state = _initial()
    gates = _gates()[:4]
    if alpha == 0.4:
        gates.append((np.zeros((4, 4)), ((0, 0), (1, 0))))
    opt = PepoOptimizer(
        state,
        gates,
        mode="protected-svd",
        protection="adaptive",
        chi=4,
        pauli_weight=alpha,
    )
    with pytest.raises(ValueError, match=reason):
        opt.run(physical_diagnostics="dense")
    np.testing.assert_array_equal(opt.state.to_dense(), state.to_dense())
    assert not opt.get_step_records() and not opt.get_physical_diagnostics()


@pytest.mark.parametrize(
    "mode,options,match",
    [
        ("protected-svd", dict(protection="adaptive", truncation="projected"), "truncation"),
        ("protected-svd", dict(max_weighted_error_ratio=2), "adaptive"),
        ("protected-svd", dict(protection="adaptive", max_weighted_error_ratio=0.9), "ratio"),
        ("protected-svd", dict(protection="adaptive", max_weighted_error_ratio=True), "ratio"),
        ("protected-svd", dict(protection="adaptive", max_weighted_error_ratio=np.nan), "ratio"),
        ("weighted-svd", dict(protection="adaptive"), "protected-svd"),
        ("weighted-svd", dict(bp_schedule="local"), "bp_schedule"),
        ("svd", dict(bp_schedule="local"), "bp_schedule"),
        ("protected-svd", dict(bp_schedule="other"), "bp_schedule"),
    ],
)
def test_adaptive_and_local_options(mode, options, match):
    with pytest.raises(ValueError, match=match):
        PepoOptimizer(_initial(), chi=4, mode=mode, **options)


@pytest.mark.parametrize("mode", ["weighted-svd", "protected-svd"])
@pytest.mark.parametrize("basis", ["real-pauli", "computational"])
def test_local_bp_matches_full_after_rank_changes_and_exterior_filter(mode, basis):
    gates = _gates()[:3] + [(np.diag([1.0, 0.3j]), ((0, 0),))] + _gates()[3:] + [_gates()[1]]
    kw = dict(
        mode=mode,
        chi=8,
        basis=basis,
        environment="bp",
        bp_iterations=100,
        pauli_weight=0.4,
        bp_tol=1e-11,
    )
    if mode == "protected-svd":
        kw["protection"] = "adaptive"
    full = PepoOptimizer(_initial(), gates, **kw)
    local = PepoOptimizer(_initial(), gates, bp_schedule="local", **kw)
    expected, actual = full.run(), local.run()
    np.testing.assert_allclose(actual.to_dense(), expected.to_dense(), atol=1e-10, rtol=0.0)
    records = local.get_step_records()
    for field in ("trace", "norm") if mode == "protected-svd" else ("norm",):
        assert records[0][field + "_schedule"] == "global"
        assert all(r[field + "_schedule"] == "local" for r in records[1:])
        assert all(r[field + "_converged"] and r[field + "_residual"] < 1e-11 for r in records)
        assert all(r[field + "_iterations"] <= 100 for r in records)
    assert any(r["norm_checks"] < 8 * r["norm_iterations"] for r in records)


@pytest.mark.parametrize("budget,damping", [(1, 0.0), (5, 0.25)])
@pytest.mark.filterwarnings("ignore:Belief propagation did not converge")
def test_local_bp_damping_and_one_sweep_use_full_checks(budget, damping):
    opt = PepoOptimizer(
        _initial(),
        _gates(),
        chi=8,
        mode="protected-svd",
        environment="bp",
        bp_schedule="local",
        bp_iterations=budget,
        bp_damping=damping,
    )
    opt.run()
    for rec in opt.get_step_records():
        assert rec["norm_schedule"] == rec["trace_schedule"] == "global"
        assert rec["norm_checks"] == 8 * rec["norm_iterations"]
        assert rec["trace_checks"] == 4 * rec["trace_iterations"]


def test_local_bp_without_supported_queues_falls_back_to_global(monkeypatch):
    from pepsy.optimizers import _pepo_protected as kernel

    monkeypatch.setattr(kernel, "quimb_bp_class", lambda _: lambda *a, **kw: object())
    kw = dict(chi=8, mode="protected-svd", environment="bp", bp_iterations=50)
    expected = PepoOptimizer(_initial(), _gates()[:4], **kw).run()
    opt = PepoOptimizer(_initial(), _gates()[:4], bp_schedule="local", **kw)
    np.testing.assert_allclose(opt.run().to_dense(), expected.to_dense(), atol=1e-12)
    assert all(
        r["norm_schedule"] == r["trace_schedule"] == "global" for r in opt.get_step_records()
    )


@pytest.mark.filterwarnings("ignore:Belief propagation did not converge")
def test_unfinished_local_bp_resumes_globally():
    gates = _gates() * 2
    opt = PepoOptimizer(
        _initial(),
        gates,
        chi=4,
        mode="weighted-svd",
        environment="bp",
        bp_schedule="local",
        bp_iterations=2,
        bp_tol=1e-13,
    )
    opt.run()
    records = opt.get_step_records()
    failures = [i for i, r in enumerate(records[:-1]) if not r["norm_converged"]]
    assert failures and any(records[i]["norm_schedule"] == "local" for i in failures)
    for i in failures:
        assert records[i]["norm_residual"] > 1e-13
        assert records[i + 1]["norm_schedule"] == "global"


def test_ising_cone_matches_full_statevector(monkeypatch):
    from pathlib import Path
    from scipy.linalg import expm

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from pepo_protected_ising_4x4 import _cone_density, vector_density, vector_gate

    shape = (3, 4)
    grid = qtn.PEPO_product_operator([[np.eye(2)] * 4] * 3)
    field = expm(0.13j * np.array([[0.0, 1.0], [1.0, 0.0]]))
    zz = expm(0.24j * np.diag([1.0, -1.0, -1.0, 1.0]))
    layer = [(field, (s,)) for s in grid.gen_site_coos()]
    gates = (layer + [(zz, e) for e in grid.gen_bond_coos()] + layer) * 2
    psi = np.full(2**12, 2.0**-6, dtype=complex)
    for gate, sites in gates:
        psi = vector_gate(psi, gate, sites, shape)
    for edge in [((0, 0), (0, 1)), ((1, 0), (0, 0))]:
        np.testing.assert_allclose(
            _cone_density(edge, gates, 2),
            vector_density(psi, edge, shape),
            atol=1e-13,
            rtol=0,
        )


def test_ising_groups_reconstruct_total_error(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from pepo_protected_ising_4x4 import compare

    data = compare(
        steps=1,
        chi=2,
        alpha=0.4,
        iterations=20,
        protection="adaptive",
        bp_schedule="local",
        by_entropy=True,
    )["bp"]
    groups = data["pairs_by_entropy"]
    assert sum(g["pairs"] for g in groups) == 24
    assert all(0 <= g["renyi2_bits"] <= 2 for g in groups)
    assert data["trace_local_solves"] and data["norm_local_solves"]
    assert sum(data["protection_counts"].values()) == 24
    assert data["rms_pair_error"] > 0.001
    assert sum(g["pairs"] * g["rms_pair_error"] ** 2 for g in groups) == pytest.approx(
        24 * data["rms_pair_error"] ** 2
    )


@pytest.mark.parametrize("basis", ["real-pauli", "computational"])
def test_plaquette_closing_gate_distinguishes_product_trace_from_physical_trace(basis):
    options = dict(
        chi=4,
        mode="protected-svd",
        protection="adaptive",
        environment="bp",
        basis=basis,
        pauli_weight=0.4,
        bp_iterations=50,
        bp_schedule="local",
    )
    seed = PepoOptimizer(_initial(), _gates(), **options)
    seed.run(physical_diagnostics="dense")
    assert seed.get_step_records()[-1]["trace_error"] < 1e-12
    assert seed.get_physical_diagnostics()["trace_change"] > 0.02
    opt = PepoOptimizer(_initial(), _gates(), loop_correction="plaquette", **options)
    opt.run(physical_diagnostics="dense")
    first, second, tree, loop = opt.get_step_records()
    assert first["loop_status"] == second["loop_status"] == "lossless"
    assert tree["loop_trace_rank_one_error"] < 1e-12
    assert loop["loop_trace_rank_one_error"] > 0.4
    assert loop["effective_protection"] == "trace"
    assert loop["loop_initial_trace_error"] == pytest.approx(
        seed.get_physical_diagnostics()["trace_change"]
    )
    assert loop["loop_error"] < 0.7 * loop["loop_initial_error"]
    assert loop["loop_trace_error"] < 1e-12
    assert loop["weighted_pair_error"] <= 1.25 * loop["weighted_svd_error"] + 1e-12
    assert opt.get_physical_diagnostics()["trace_change"] < 1e-12


def test_plaquette_does_not_relax_fully_reserved_strict_borders():
    kw = dict(chi=4, mode="protected-svd", environment="bp", bp_iterations=50, pauli_weight=0.4)
    expected = PepoOptimizer(_initial(), _gates(), **kw).run()
    opt = PepoOptimizer(_initial(), _gates(), loop_correction="plaquette", **kw)
    np.testing.assert_allclose(opt.run().to_dense(), expected.to_dense(), atol=1e-12)
    record = opt.get_step_records()[-1]
    assert record["loop_status"] == "seed" and record["loop_updates"] == 0
    assert record["loop_trace_error"] > 0.1 and record["border_residual"] < 1e-12


def test_plaquette_budget_only_needed_for_lossy_splits_and_failure_is_transactional():
    from pepsy.bp._compression_utils import CompressionBudgetError

    op = PauliPEPO.from_pepo(_initial())
    opt = PepoOptimizer(
        op,
        _gates()[:3],
        mode="protected-svd",
        chi=4,
        environment="bp",
        loop_correction="plaquette",
        loop_max_elements=1,
        bp_iterations=50,
    )
    before = opt.run().to_pepo().to_dense()
    opt.gates = _gates()[3:4]
    with pytest.raises(CompressionBudgetError, match="plaquette norm"):
        opt.run(physical_diagnostics="trace")
    np.testing.assert_array_equal(opt.state.to_pepo().to_dense(), before)
    assert not opt.get_step_records() and not opt.get_physical_diagnostics()


@pytest.mark.parametrize(
    "mode,env,options",
    [
        ("simple-update", "su", {}),
        ("weighted-svd", "su", {"loop_radius": -1}),
        ("weighted-svd", "su", {"loop_radius": True}),
        ("weighted-svd", "bp", {"loop_radius": 1, "loop_correction": "full"}),
        ("protected-svd", "bp", {"loop_correction": "wrong"}),
        ("protected-svd", "bp", {"loop_correction": None, "loop_sweeps": 1}),
        ("protected-svd", "bp", {"loop_sweeps": 0}),
        ("weighted-svd", "bp", {"loop_max_elements": True}),
        ("weighted-svd", "bp", {"loop_max_elements": 1.5}),
    ],
)
def test_plaquette_invalid_options(mode, env, options):
    with pytest.raises(ValueError, match="loop_"):
        PepoOptimizer(
            _initial(),
            mode=mode,
            environment=env,
            chi=4,
            **{"loop_correction": "plaquette", **options},
        )
