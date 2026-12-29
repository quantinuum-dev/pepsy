"""Common ordered gate streams for MPS, ordinary MPO and real Pauli DMT."""

import numpy as np
import pytest
import quimb.tensor as qtn

from pepsy.operators import PauliMPO, rzz
from pepsy.optimizers import MpoOptimizer, MpsOptimizer, PauliDMT
from test_mpo_dmt_replay import dense, embed, gate, mixture


def pauli_zero(native=np.asarray, alpha=.25, **kwargs):
    zero = native(np.array([.5, 0., 0., .5 * alpha])[None, None])
    state = PauliMPO.from_pauli_cores([zero] * 4)
    return PauliDMT(state, max_bond=16, pauli_weight=alpha, **kwargs)


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_common_symbolic_and_dense_stream_matches_pure_state(backend):
    native = np.asarray if backend == "numpy" else pytest.importorskip("torch").as_tensor
    psi = qtn.MPS_computational_state("0000", dtype="complex128")
    rho = qtn.MPO_product_operator([np.diag([1., 0.]).astype(complex)] * 4)
    psi.apply_to_arrays(native)
    rho.apply_to_arrays(native)
    # This first queue contains only bundled symbolic descriptors.
    gates = [(("ry", .61), 3), (("RX", -.31), 0)]
    mps = MpsOptimizer(psi, gates, chi=16, mode="svd", contraction_opt="greedy")
    mpo = MpoOptimizer(rho, gates, chi=16, mode="dmt", contraction_opt="greedy")
    pauli = pauli_zero(native, gates=gates)
    theta = .37 if backend == "numpy" else native(np.array(.37))
    for opt in (mps, mpo, pauli):
        opt.add_gates([("RZZ", theta, 3, 0), ("CNOT", 3, 0), ("rx-0.1", 1),
                       (native(gate(4)), (2, 1))])
    assert tuple(where for _, where in pauli.gate_stream) == tuple(mpo.where) == tuple(mps.where)
    if backend == "torch":
        assert all(isinstance(g, type(theta)) for g, _ in pauli.gate_stream)
    for _ in range(2):
        mps.run(cutoff=0., progbar=False)
        mpo.run(cutoff=0., progbar=False)
        stored = pauli.run()
        psi = np.asarray(mps.p.to_dense()).reshape(-1)
        expected = np.outer(psi, psi.conj())
        np.testing.assert_allclose(dense(mpo.p), expected, atol=2e-12, rtol=0)
        np.testing.assert_allclose(pauli.physical_state.to_dense(), expected, atol=2e-12, rtol=0)
        assert all("float64" in str(c.dtype) for c in stored.to_pauli_cores())
    assert pauli.summary.gates == 12 and pauli.time == 0.


def test_pauli_queue_snapshots_reuses_and_validates_before_replacement(monkeypatch):
    source = gate(8)
    queue = [(source, (0, 2)), (source, (1, 3)), (source, (3, 1))]
    run, reference = pauli_zero(), pauli_zero()
    calls = []
    compile_gate = run.compile_gate

    def counted(matrix, where):
        calls.append(where)
        return compile_gate(matrix, where)

    monkeypatch.setattr(run, "compile_gate", counted)
    run.set_gates(queue)
    assert calls == [(0, 2), (3, 1)]
    for _ in range(2):
        for matrix, where in queue:
            reference.apply_gate(matrix, where)
    source[:] = 0
    run.gate_stream[0][0][:] = 0
    for bad in [[("X", 0), ("measure", 1)], [("rzz", .1, 0, 4)],
                [((gate(), None), (0, 2))], [(np.eye(4), (0,))]]:
        with pytest.raises(ValueError):
            run.set_gates(bad)
    with pytest.raises(ValueError):
        run.add_gates([("X", 0), ("rzz", .1, 0, 0)])
    assert run.summary.gates == 0 and len(run.gate_stream) == 3
    result = run.run(steps=2)
    assert run.summary.gates == 6 and calls.count((0, 2)) == 1
    assert run.info_c == reference.info_c
    np.testing.assert_allclose(result.to_dense(), reference.state.to_dense(), atol=2e-13)
    run.set_gates([])
    run.run()
    assert run.summary.gates == 6


@pytest.mark.parametrize("bad", [
    ("X", True), (("rzz", .2), (False, 3)),
    (np.eye(2), False), (np.eye(4), (0, True)),
])
def test_boolean_gate_sites_cannot_replace_an_integer_site_stream(bad):
    initial = [("Z", np.int64(2))]
    mps = MpsOptimizer(qtn.MPS_computational_state("0000", dtype="complex128"),
                       initial, chi=16, mode="svd")
    mpo = MpoOptimizer(qtn.MPO_identity(4, dtype="complex128"), initial, chi=16, mode="dmt")
    pauli = pauli_zero(gates=initial)
    for run in (mps, mpo, pauli):
        with pytest.raises(TypeError, match="integer"):
            run.set_gates([("X", 0), bad])
    assert tuple(mps.where) == tuple(mpo.where) == tuple(w for _, w in pauli.gate_stream) == ((2,),)


def test_layout_rejects_boolean_gate_site_before_remapping():
    with pytest.raises(TypeError, match="integer"):
        MpsOptimizer.gate_stream_layout([(np.eye(2), True)], L=4)


@pytest.mark.parametrize("matrix,where", [(np.eye(2), 0), (rzz(.3), (0, 3))])
def test_pauli_rejects_overflow_before_replacing_or_extending_queue(matrix, where):
    run = pauli_zero(native=lambda x: x.astype(np.float32), gates=[("X", 2)])
    huge = (1e22 * matrix).astype(np.complex64)
    assert np.isfinite(huge).all()
    with np.errstate(over="ignore", invalid="ignore"):
        with pytest.raises(FloatingPointError, match="nonfinite transfer"):
            run.compile_gate(huge, where)
        for install in (run.set_gates, run.add_gates):
            with pytest.raises(FloatingPointError, match="nonfinite transfer"):
                install([("X", 0), (huge, where)])
    assert run.summary.gates == 0
    run.run()
    assert run.summary.gates == 1
    np.testing.assert_allclose(run.physical_state.to_dense(), np.diag(np.eye(16)[2]), atol=1e-6)


def test_pauli_validates_shared_bridge_once_per_application(monkeypatch):
    from pepsy.operators import _pauli_dmt

    run = pauli_zero()
    start, cores = run.compile_gate(rzz(.3), (0, 3))
    bridge = cores[1]
    assert bridge is cores[2]
    dispatch = _pauli_dmt.ar.do
    checks = []

    def counted(name, *args, **kwargs):
        if name == "isfinite" and args[0] is bridge:
            checks.append(1)
        return dispatch(name, *args, **kwargs)

    monkeypatch.setattr(_pauli_dmt.ar, "do", counted)
    run.apply_transfer_mpo(start, cores)
    assert len(checks) == 1
    bridge[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        run.apply_transfer_mpo(start, cores)
    assert run.summary.gates == 1


def test_pauli_queue_respects_picture_and_gate_sequence():
    run = pauli_zero(gates=[("RY", .2, 0), ("RZZ", .7, 0, 3)], variant="operator")
    run.mode = "heisenberg"
    expected = run.physical_state.to_dense()
    for matrix, where in run.gate_stream:
        u = embed(matrix.reshape((2 ** len(where),) * 2), where, 4)
        expected = u.conj().T @ expected @ u
    run.run()
    np.testing.assert_allclose(run.physical_state.to_dense(), expected, atol=2e-13)


def test_standalone_descriptors_and_single_site_tuples_replay_in_order():
    # A descriptor can be supplied on its own or as one entry in a stream.
    initial = (("ry", .43), (3,))
    psi = qtn.MPS_computational_state("0000", dtype="complex128")
    rho = qtn.MPO_product_operator([np.diag([1., 0.]).astype(complex)] * 4)
    mps = MpsOptimizer(psi, initial, chi=16, mode="svd", contraction_opt="greedy")
    mpo = MpoOptimizer(rho, initial, chi=16, mode="dmt", contraction_opt="greedy")
    pauli = pauli_zero(gates=initial)
    for opt in (mps, mpo, pauli):
        opt.add_gates((("rzz", .71), (3, 0)))
        opt.add_gates((("X", [0]), ("rot", -.15, "Y", (2,))))
    expected_sites = ((3,), (3, 0), (0,), (2,))
    assert tuple(mps.where) == tuple(mpo.where) == expected_sites
    assert tuple(w for _, w in pauli.gate_stream) == expected_sites
    mps.run(cutoff=0., progbar=False)
    mpo.run(cutoff=0., progbar=False)
    pauli.run()
    state = np.asarray(mps.p.to_dense()).reshape(-1)
    expected = np.outer(state, state.conj())
    np.testing.assert_allclose(dense(mpo.p), expected, atol=2e-12, rtol=0)
    np.testing.assert_allclose(pauli.physical_state.to_dense(), expected, atol=2e-12, rtol=0)


@pytest.mark.parametrize("axes,sites", [("ZZ", (3, 0)), ("X Y", (0, 3)), ("Y", 2)])
def test_symbolic_pauli_rotation_preserves_native_angle_gradient(axes, sites):
    torch = pytest.importorskip("torch")
    theta = torch.tensor(.31, dtype=torch.float64, requires_grad=True)
    psi = qtn.MPS_computational_state("0000", dtype="complex128")
    rho = qtn.MPO_identity(4, dtype="complex128")
    for state in (psi, rho):
        state.apply_to_arrays(torch.as_tensor)
    mps = MpsOptimizer(psi, [], chi=16, mode="svd")
    mpo = MpoOptimizer(rho, [], chi=16, mode="dmt")
    pauli = pauli_zero(torch.as_tensor)
    x = np.array([[0, 1], [1, 0]])
    y = np.array([[0, -1j], [1j, 0]])
    generator = torch.as_tensor({"ZZ": np.diag([1, -1, -1, 1]), "X Y": np.kron(x, y),
                                 "Y": y}[axes], dtype=torch.complex128)
    reference = torch.linalg.matrix_exp(-.5j * theta * generator)
    for run in (mps, mpo, pauli):
        run.set_gates([("rot", theta, axes, sites)])
        gate, _ = run.gate_stream[0]
        torch.testing.assert_close(gate, reference)
        assert gate.requires_grad
        # Project onto the generator to check the sine term and its sign.
        amplitude = (generator.conj() * gate).sum().imag / len(generator)
        gradient, = torch.autograd.grad(amplitude, theta)
        torch.testing.assert_close(gradient, -.5 * torch.cos(theta / 2))


def test_pauli_rot_gradient_survives_distant_gate_replay():
    torch = pytest.importorskip("torch")
    core = torch.tensor([.5, .1, .02, .03], dtype=torch.float64)[None, None]
    theta = torch.tensor(.43, dtype=torch.float64, requires_grad=True)
    run = PauliDMT(PauliMPO.from_pauli_cores([core] * 4), max_bond=16, pauli_weight=.25)
    before = run.physical_state.to_dense()[0, 1]
    run.set_gates((("rot", theta, "ZZ"), (3, 0)))
    with pytest.raises(ValueError, match="scalar angle"):
        run.set_gates([("rot", torch.ones(2), "ZZ", (3, 0))])
    run.run()
    # The two basis vectors differ on just one ZZ endpoint.
    expected = before * torch.exp(-1j * theta)
    actual = run.physical_state.to_dense()[0, 1]
    torch.testing.assert_close(actual, expected)
    gradient, = torch.autograd.grad(actual.real, theta)
    torch.testing.assert_close(gradient, expected.imag)


def test_trainable_symbolic_zz_angle_stays_on_torch():
    torch = pytest.importorskip("torch")
    angle = torch.tensor(.31, dtype=torch.float64, requires_grad=True)
    gates = [(("rzz", angle), (3, 0))]
    rho = qtn.MPO_identity(4, dtype="complex128")
    rho.apply_to_arrays(torch.as_tensor)
    mpo = MpoOptimizer(rho, gates, chi=16, mode="dmt", contraction_opt="greedy")
    pauli = pauli_zero(torch.as_tensor, gates=gates)
    for run in (mpo, pauli):
        matrix, where = run.gate_stream[0]
        assert where == (3, 0)
        entry = matrix.reshape(4, 4)[0, 0].imag
        grad, = torch.autograd.grad(entry, angle)
        torch.testing.assert_close(grad, -.5 * torch.cos(angle / 2))
    mpo.run(cutoff=0., progbar=False)
    assert mpo.compile_gate_stream()["prepared_cache_size"] == 0


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_ordinary_dmt_reuses_interval_and_refreshes_mutated_gate(backend, monkeypatch):
    from pepsy.optimizers.mpo import dmt

    rho, _, _ = mixture(4, rank=4)
    u = gate(42)
    if backend == "torch":
        torch = pytest.importorskip("torch")
        rho.apply_to_arrays(torch.as_tensor)
        u = torch.as_tensor(u)
    opt = MpoOptimizer(rho, [(u, (3, 0))], chi=16, mode="dmt", contraction_opt="greedy")
    calls = []
    original = dmt._gate_interval

    def counted(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(dmt, "_gate_interval", counted)
    for count in (1, 1, 2, 3):
        if count == 2:
            u[:] = gate(17) if backend == "numpy" else torch.as_tensor(gate(17))
        if count == 3:
            opt.clear_gate_cache()
        full = embed(np.asarray(u), (3, 0), 4)
        expected = full @ dense(opt.p) @ full.conj().T
        result = opt.run(cutoff=0., progbar=False)
        np.testing.assert_allclose(dense(result), expected, atol=2e-12)
        assert len(calls) == count and opt.compile_gate_stream()["prepared_cache_size"] == 1
    opt.set_gates([(rzz(.6), (0, 3))])
    assert opt.compile_gate_stream()["prepared_cache_size"] == 0
