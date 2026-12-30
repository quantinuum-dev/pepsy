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
        ("protection", "wrong"),
        ("truncation", "wrong"),
    ],
)
def test_invalid_controls(option, value):
    with pytest.raises(ValueError, match=option):
        PepoOptimizer(_initial(), mode="protected-svd", chi=4, **{option: value})
