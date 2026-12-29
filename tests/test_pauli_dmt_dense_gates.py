"""Dense gates through the public Pauli DMT compiler and interval update."""

import numpy as np
import pytest

from examples.dmt_2d_dynamics import apply_density
from pepsy.operators import PauliDMTBondReport, PauliDMTReport, PauliMPO, rzz
from pepsy.optimizers import PauliDMT
from test_pauli_dmt_large import _P, product_mixture
from test_pauli_dmt_lattice import dense_marginal


def zz(theta):
    return np.diag(np.exp(-1j * theta * np.array([1, -1, -1, 1])))


def unitary():
    rng = np.random.default_rng(136)
    return np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))[0]


def driver(*, alpha=.25, rank=2, dtype="float64", cap=64, **kwargs):
    state, _, _ = product_mixture(6, rank=rank, strength=.6)
    cores = [(c * [1, alpha, alpha, alpha]).astype(dtype) for c in state.to_pauli_cores()]
    return PauliDMT(PauliMPO.from_pauli_cores(cores), pauli_weight=alpha, max_bond=cap, **kwargs)


@pytest.mark.parametrize("gate,width", [
    (np.kron(np.array([[0, 1j], [1j, 0]]), np.diag([1, 1j])), 1),
    (zz(0.), 1), (zz(np.pi / 2), 1), (zz(np.pi / 4), 4),
    (np.diag([.5+.2j, -.2j, -.2j, .5+.2j]), 4),
    (2j * np.diag([1, -1, -1, 1]), 1),
    (zz(.035), 4), (zz(1e-9), 4), (np.eye(4)[[0, 1, 3, 2]], 4),
    (np.eye(4) + .3j * np.kron(_P[1], _P[2]) + .2 * np.kron(_P[2], _P[3]), 9),
    (unitary(), 16),
])
def test_reusable_compilation_has_schmidt_width_and_shared_bridge(gate, width):
    run = driver(cutoff=.1)
    info = dict(run.info_c)
    start, cores = run.compile_gate(gate, (4, 1))
    assert start == 1 and len(cores) == 4
    assert cores[0].shape == (1, width, 4, 4)
    assert cores[-1].shape == (width, 1, 4, 4)
    assert cores[1] is cores[2]
    assert all(x.dtype == np.float64 for x in cores)
    assert run.info_c == info and run.summary.gates == 0
    # Test the channel itself independently of any state cutoff.
    p = np.stack([np.kron(a, b) for a in _P for b in _P])
    s = np.kron([1, .25, .25, .25], [1, .25, .25, .25])
    expected = np.einsum("aij,bji->ab", p, gate @ p @ gate.conj().T).real / 4
    actual = np.einsum("koi,kpj->poji", cores[0][0], cores[-1][:, 0]).reshape(16, 16)
    np.testing.assert_allclose(actual, expected * s[:, None] / s, atol=2e-14, rtol=1e-14)


@pytest.mark.parametrize("angle,rank", [(0., 1), (.13, 2), (np.pi / 4, 2), (np.pi / 2, 1)])
def test_zz_conjugation_squares_gate_schmidt_rank(angle, rank):
    gate = zz(angle)
    grouped = gate.reshape((2,) * 4).transpose(0, 2, 1, 3).reshape(4, 4)
    assert np.linalg.matrix_rank(grouped) == rank
    channel = np.kron(gate, gate.conj()).reshape((2,) * 8)
    cut = channel.transpose(0, 2, 4, 6, 1, 3, 5, 7).reshape(16, 16)
    _, cores = driver().compile_gate(gate, (0, 5))
    assert np.linalg.matrix_rank(cut) == cores[0].shape[1] == rank ** 2


@pytest.mark.parametrize("mode", ["conjugate", "heisenberg"])
@pytest.mark.parametrize("where", [(4, 1), (3, 2)])
def test_native_rzz_tensor_skips_gate_svd_and_respects_weight_and_picture(monkeypatch, mode, where):
    from pepsy.operators import _pauli_dmt

    gate = rzz(.37)
    run = driver(mode=mode)
    target = apply_density(run.physical_state.to_dense(),
                           zz(.185 if mode == "conjugate" else -.185), where, 6)

    def forbidden(*args, **kwargs):
        pytest.fail("RZZ compilation must not decompose the gate numerically.")

    with monkeypatch.context() as patch:
        patch.setattr(_pauli_dmt, "_svd", forbidden)
        _, cores = run.compile_gate(gate, where)
        assert cores[0].shape == (1, 4, 4, 4)
        run.apply_gate(gate, where)
    np.testing.assert_allclose(run.physical_state.to_dense(), target, atol=2e-13, rtol=0)


def test_near_zz_keeps_off_diagonal_amplitudes():
    gate = zz(.23)
    gate[1, 0] = 1e-10j
    run = driver()
    _, cores = run.compile_gate(gate, (0, 5))
    p = np.stack([np.kron(a, b) for a in _P for b in _P])
    scale = np.kron([1., .25, .25, .25], [1., .25, .25, .25])
    expected = np.einsum("aij,bji->ab", p, gate @ p @ gate.conj().T).real / 4
    actual = np.einsum("koi,kpj->opij", cores[0][0], cores[-1][:, 0]).reshape(16, 16)
    np.testing.assert_allclose(actual, expected * scale[:, None] / scale, atol=2e-14, rtol=0)


@pytest.mark.parametrize("mode", ["conjugate", "heisenberg"])
@pytest.mark.parametrize("where", [(4, 1), (2, 3), (3, 2), (2,)])
def test_standalone_dense_gate_matches_ordered_action(where, mode):
    state = driver(alpha=1.).state
    gate = unitary() if len(where) == 2 else np.array([[1, 1j], [1, -1j]]) / np.sqrt(2)
    action = gate if mode == "conjugate" else gate.conj().T
    target = apply_density(state.to_dense(), action, where, 6)
    result, report = state.apply_gate_dmt(
        gate, where, max_bond=64, mode=mode, inplace=True, return_report=True,
        variant="operator" if mode == "heisenberg" else "density",
    )
    assert result is state and result.compression_report is report
    assert len(report.bond_reports) == max(where) - min(where)
    assert all(c.dtype == np.float64 for c in result.to_pauli_cores())
    np.testing.assert_allclose(result.to_dense(), target, atol=2e-13, rtol=0)


def test_standalone_rejected_interval_is_transactional():
    state = driver(rank=1, cap=1, alpha=1.).state
    before, info, report = state.to_pauli_cores(), dict(state.info_c), state.compression_report
    with pytest.raises(ValueError, match="protected budget"):
        state.apply_gate_dmt(zz(.31), (5, 0), max_bond=1, inplace=True)
    assert state.info_c == info and state.compression_report is report
    for actual, expected in zip(state.to_pauli_cores(), before, strict=True):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("mode", ["conjugate", "heisenberg"])
@pytest.mark.parametrize("where", [(1, 4), (4, 1), (3, 2), (2,)])
def test_dense_actions_and_reports_in_operand_order(where, mode):
    run = driver(mode=mode, variant="operator" if mode == "heisenberg" else "density")
    gate = unitary() if len(where) == 2 else np.array([[1, 1j], [1, -1j]]) / np.sqrt(2)
    action = gate if mode == "conjugate" else gate.conj().T
    target = apply_density(run.physical_state.to_dense(), action, where, 6)
    result = run.apply_gate(gate, where)
    distance = max(where) - min(where)
    assert isinstance(result, PauliDMTBondReport if distance == 1 else PauliDMTReport)
    assert len(run.report.bond_reports) == distance
    assert run.info_c["cur_orthog"] == (max(where),) * 2
    assert run.summary.gates == 1 and run.time == 0.
    np.testing.assert_allclose(run.physical_state.to_dense(), target, atol=2e-13, rtol=0)
    assert all(c.dtype == np.float64 for c in run.state.to_pauli_cores())


@pytest.mark.parametrize("dtype", ["float32", "float64", "complex64", "complex128"])
@pytest.mark.parametrize("factorization", ["auto", "fixed"])
def test_compiled_map_replays_in_both_sweep_directions(dtype, factorization):
    run = driver(dtype=dtype, alpha=1.)
    original = run.state.to_dense()
    gate = zz(.23)
    prepared = run.compile_gate(gate, (0, 4), factorization=factorization)
    assert all(c.dtype == dtype for c in prepared[1])
    assert prepared[1][0].shape[1] == (4 if factorization == "auto" else 16)
    for center in (4, 0):
        run.apply_transfer_mpo(*prepared)
        assert run.info_c["cur_orthog"] == (center, center)
    expected = apply_density(original, gate @ gate, (0, 4), 6)
    tol = 2e-13 if np.finfo(dtype).eps < 1e-10 else 2e-6
    np.testing.assert_allclose(run.state.to_dense(), expected, atol=tol, rtol=0)


def test_distant_gate_preserves_post_gate_regions_under_actual_truncation():
    regions = ((0, 2), (1, 4), (2, 3), (4, 5))
    run = driver(rank=10, cap=10, regions=regions, check_regions=True, diagnostics=True)
    target = apply_density(run.physical_state.to_dense(), zz(.3), (1, 4), 6)
    report = run.apply_gate(zz(.3), (1, 4))
    actual = run.physical_state.to_dense()
    assert max(report.final_bond_dimensions) <= 10
    assert np.linalg.norm(actual - target) > 1e-6
    assert not report.preservation_errors
    for region in regions:
        np.testing.assert_allclose(dense_marginal(actual, 6, region), dense_marginal(target, 6, region),
                                   atol=1e-12, rtol=0)


def test_rejected_compilation_and_split_preserve_live_workspace():
    run = driver(rank=1, cap=1)
    run.apply_gate(np.eye(2), 3)
    before = run.state.to_dense()
    info, report, summary = dict(run.info_c), run.report, run.summary
    for gate, where in [(np.eye(2), (2, 5)), (np.eye(4), (0, 0)), (np.eye(8), (0, 1, 2)),
                        (np.eye(4) * np.nan, (1, 4)), (np.eye(4), (1, 6)), (zz(.31), (5, 0))]:
        with pytest.raises(ValueError):
            run.apply_gate(gate, where)
        assert run.info_c == info and run.report == report and run.summary == summary
        np.testing.assert_array_equal(run.state.to_dense(), before)


@pytest.mark.parametrize("where,error", [
    ((0, 1), FloatingPointError), ((1, 0), FloatingPointError), ((1, 4), ValueError), (0, ValueError),
])
def test_nonfinite_gate_leaves_previous_bond_report_and_center_intact(where, error):
    run = driver()
    run.apply_gate(zz(.31), (3, 4))
    before = run.state.to_pauli_cores()
    info, report, summary = dict(run.info_c), run.report, run.summary
    assert report.bond_reports and info["cur_orthog"] == (4, 4)
    gate = np.eye(2 if where == 0 else 4, dtype=complex)
    gate[0, 0] = complex(1., np.nan)
    with pytest.raises(error, match="finite"):
        run.apply_gate(gate, where)
    assert run.info_c == info and run.report == report and run.summary == summary
    for actual, expected in zip(run.state.to_pauli_cores(), before, strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_trainable_product_gate_warns_and_fixed_transfer_retains_entangling_derivative():
    torch = pytest.importorskip("torch")
    core = torch.tensor([.5, .1, .02, .03], dtype=torch.float64)[None, None]
    run = PauliDMT(PauliMPO.from_pauli_cores([core] * 3), max_bond=16, pauli_weight=.25)
    theta = torch.tensor(0., dtype=torch.float64, requires_grad=True)
    gate = torch.diag(torch.exp(-1j * theta * theta.new_tensor([1, -1, -1, 1])))
    with pytest.warns(RuntimeWarning, match="constant operator Schmidt rank"):
        _, compact = run.compile_gate(gate, (0, 2))
    assert compact[0].shape[1] == 1
    _, cores = run.compile_gate(gate, (0, 2), factorization="fixed")
    # d/dθ exp(-iθ ZZ) XI exp(iθ ZZ) at zero is 2 YZ.
    # The output has one more nonidentity factor than the input.
    yz_from_xi = cores[0][0, :, 2, 1] @ cores[-1][:, 0, 3, 0]
    yz_from_xi.backward()
    assert theta.grad.item() == pytest.approx(2 * .25, abs=1e-14)


def test_zero_gate_keeps_zero_transfer_derivative():
    torch = pytest.importorskip("torch")
    core = torch.tensor([.5, 0., 0., 0.], dtype=torch.float64)[None, None]
    run = PauliDMT(PauliMPO.from_pauli_cores([core] * 3), max_bond=16, variant="operator")
    gate = torch.zeros((4, 4), dtype=torch.complex128, requires_grad=True)
    _, cores = run.compile_gate(gate, (2, 0))
    assert cores[0].shape[1] == 1
    channel = torch.einsum("koi,kpj->opij", cores[0][0], cores[-1][:, 0])
    channel.sum().backward()
    assert torch.count_nonzero(channel) == torch.count_nonzero(gate.grad) == 0


@pytest.mark.parametrize("angle", [.31, np.pi / 4])
def test_trainable_zz_keeps_compact_rank_and_correct_gradient(angle):
    torch = pytest.importorskip("torch")
    core = torch.tensor([.5, .1, .02, .03], dtype=torch.float64)[None, None]
    run = PauliDMT(PauliMPO.from_pauli_cores([core] * 5), max_bond=32, pauli_weight=.25)
    theta = torch.tensor(angle, dtype=torch.float64, requires_grad=True)
    signs = torch.tensor([1., -1., -1., 1.], dtype=torch.float64)
    gate = torch.diag(torch.exp(-1j * theta * signs))
    expected = apply_density(run.physical_state.to_dense().numpy(), zz(angle), (4, 0), 5)
    start, cores = run.compile_gate(gate, (4, 0))
    assert cores[0].shape[1] == 4
    assert all(x.device == core.device and x.dtype == core.dtype for x in cores)
    run.apply_transfer_mpo(start, cores)
    actual = run.physical_state.to_dense()
    np.testing.assert_allclose(actual.detach().numpy(), expected, atol=1e-13, rtol=0)
    actual[0, 1].real.backward()
    assert theta.grad.item() == pytest.approx(2 * expected[0, 1].imag, abs=1e-12)
