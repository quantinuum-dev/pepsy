"""Block transport and square center reuse on actual width-four intervals."""

import numpy as np
import pytest

from examples.dmt_2d_dynamics import apply_density
from pepsy.operators import PauliMPO, _dmt_zz, _pauli_dmt
from pepsy.operators.mpo_dmt import _gate_interval
from pepsy.operators.pauli_mpo import _host_array
from pepsy.optimizers import MpoOptimizer, PauliDMT
from test_mpo_dmt_replay import dense, embed, marginal, mixture
from test_pauli_dmt_dense_gates import driver, zz
from test_pauli_dmt_large import product_mixture


@pytest.fixture
def blocks(monkeypatch):
    calls = []
    factor = _dmt_zz.factor_blocks

    def record(cores, start, target, groups):
        calls.append((start, target, groups))
        factor(cores, start, target, groups)

    monkeypatch.setattr(_dmt_zz, "factor_blocks", record)
    return calls


def check_gauge(workspace, center):
    assert workspace.center == center
    for i, a in enumerate(workspace.cores):
        if i != center:
            matrix = np.moveaxis(_host_array(a), int(i < center), 0)
            matrix = matrix.reshape(len(matrix), -1)
            np.testing.assert_allclose(matrix @ matrix.conj().T, np.eye(len(matrix)),
                                       atol=2e-13, rtol=0.)


@pytest.mark.parametrize("absorb", ["left", "right"])
@pytest.mark.parametrize("alpha,mode,dtype", [
    (.25, "conjugate", "float64"), (1., "heisenberg", "complex128"),
])
def test_exact_pauli_blocks_reuse_only_square_centers(
    blocks, monkeypatch, absorb, alpha, mode, dtype,
):
    run = driver(rank=32, dtype=dtype, alpha=alpha, mode=mode)
    gate = zz(.173)
    expected = apply_density(run.physical_state.to_dense(),
                             gate if mode == "conjugate" else gate.conj().T, (5, 0), 6)
    start, ops = run.compile_gate(gate, (5, 0))
    snapshots = [x.copy() for x in ops]
    split = _pauli_dmt._PauliDMTWorkspace._split_pair
    reused = []

    def inspect(ws, bond, transfer, direction, limit, target, left, right, **kwargs):
        a, b = ws.cores[bond:bond + 2]
        assert (left is None) == (absorb == "right" and a.shape[1] == 4 * a.shape[0])
        assert (right is None) == (absorb == "left" and b.shape[0] == 4 * b.shape[1])
        reused.append(left is None or right is None)
        return split(ws, bond, transfer, direction, limit, target, left, right, **kwargs)

    monkeypatch.setattr(_pauli_dmt._PauliDMTWorkspace, "_split_pair", inspect)
    run.apply_transfer_mpo(start, ops, absorb=absorb)
    center = 0 if absorb == "left" else 5
    assert blocks == [(center, 5 - center, ((0, 3), (1, 2)))]
    assert any(reused) and not all(reused)
    for op, saved in zip(ops, snapshots):
        np.testing.assert_array_equal(op, saved)
    check_gauge(run._workspace, center)
    np.testing.assert_allclose(run.physical_state.to_dense(), expected, atol=2e-13, rtol=0.)


@pytest.mark.parametrize("absorb", ["left", "right"])
@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_lossy_weighted_sweep_preserves_physical_regions(blocks, absorb, backend):
    regions = [(i, i + 1, i + 2) for i in range(4)]
    rho = product_mixture(6, rank=32, strength=.6)[0]
    cores = [a * [1., .25, .25, .25] for a in rho.to_pauli_cores()]
    if backend == "torch":
        torch = pytest.importorskip("torch")
        cores = [torch.as_tensor(a) for a in cores]
    state = PauliMPO.from_pauli_cores(cores)
    opts = dict(max_bond=32, pauli_weight=.25, regions=regions, region_selection="rank_aware",
                max_refinement_sweeps=0, track_overlap=True)
    run, reference = PauliDMT(state, **opts), PauliDMT(state, **opts)
    gate = zz(.23)
    expected = apply_density(rho.to_dense(), gate, (0, 5), 6)
    start, ops = run.compile_gate(gate, (0, 5))
    report = run.apply_transfer_mpo(start, ops, absorb=absorb)
    # Independent copies force explicit expansion and the original dense QR.
    reference.apply_transfer_mpo(start, [x * 1 for x in ops], absorb=absorb)
    assert len(blocks) == 1 and not report.preservation_errors
    assert any(b.discarded_weight > 0 for b in report.bond_reports)
    assert max(report.final_bond_dimensions) <= 32
    actual = _host_array(run.physical_state.to_dense())
    np.testing.assert_allclose(actual, _host_array(reference.physical_state.to_dense()),
                               atol=2e-12, rtol=0.)
    for region in regions:
        np.testing.assert_allclose(marginal(actual, 6, region), marginal(expected, 6, region),
                                   atol=2e-13, rtol=0.)
    check_gauge(run._workspace, 0 if absorb == "left" else 5)


@pytest.mark.parametrize("absorb", ["left", "right"])
@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_matrix_units_keep_four_complex_sectors(blocks, absorb, backend):
    state = mixture(6, rank=32)[0]
    gate = np.diag([.5 + .2j, -.2j, -.2j, .5 + .2j])
    full = embed(gate, (5, 0), 6)
    expected = full @ dense(state) @ full.conj().T
    if backend == "torch":
        torch = pytest.importorskip("torch")
        state.apply_to_arrays(torch.as_tensor)
        gate = torch.as_tensor(gate)
    ops = _gate_interval(gate, gate, (5, 0), state)
    opt = MpoOptimizer(state, [], chi=64, mode="dmt", contraction_opt="greedy")
    out = opt.apply_transfer_mpo(0, ops, absorb=absorb, cutoff=0.)
    assert len(blocks) == 1 and blocks[0][2] == ((0,), (1,), (2,), (3,))
    np.testing.assert_allclose(dense(out), expected, atol=2e-13, rtol=0.)
    check_gauge(opt._dmt_canonical_cache.workspace, 0 if absorb == "left" else 5)


@pytest.mark.parametrize("absorb", ["left", "right"])
def test_recheck_mutated_far_endpoint_without_tolerance(blocks, absorb):
    run = driver(rank=32)
    start, ops = run.compile_gate(zz(.2), (0, 5))
    run.apply_transfer_mpo(start, ops, absorb=absorb)
    assert len(blocks) == 1
    far = ops[0] if absorb == "left" else ops[-1]
    far[0, 0, 3, 3] = np.nextafter(far[0, 0, 3, 3], 2.)
    run.apply_transfer_mpo(start, ops, absorb=absorb)
    assert len(blocks) == 1


def test_failed_block_sweep_does_not_publish_cores_or_overlap(monkeypatch):
    run = driver(rank=32, cap=32, track_overlap=True)
    before = run.state.to_dense()
    info = dict(run.info_c)
    factor = _dmt_zz.factor_blocks

    def corrupt(cores, start, target, groups):
        factor(cores, start, target, groups)
        cores[target] = cores[target] * 1.01

    monkeypatch.setattr(_dmt_zz, "factor_blocks", corrupt)
    with pytest.raises(FloatingPointError, match="target trace"):
        run.apply_gate(zz(.2), (0, 5))
    np.testing.assert_array_equal(run.state.to_dense(), before)
    assert run.info_c == info and run.summary.gates == 0
    assert run.report.hs_error_sum == 0.


@pytest.mark.parametrize("opts", [dict(rank=8), dict(rank=32, dtype="float32"),
                                   dict(rank=32, measure_errors=True)])
def test_small_single_precision_and_measured_intervals_use_full_qr(blocks, opts):
    run = driver(**opts)
    run.apply_gate(zz(.2), (0, 5))
    assert not blocks


def test_torch_forward_and_reverse_gradients_disable_regrouping():
    torch = pytest.importorskip("torch")
    cores = product_mixture(6, rank=32)[0].to_pauli_cores()
    run = PauliDMT(PauliMPO.from_pauli_cores([torch.as_tensor(a) for a in cores]), max_bond=64)
    ws = run._workspace
    _, ops = run.compile_gate(zz(.2), (0, 5))
    assert _dmt_zz.prepare_blocks(ws, list(ops), 0, 5, 5)
    with torch.autograd.forward_ad.dual_level():
        dual = torch.autograd.forward_ad.make_dual(ops[0], torch.ones_like(ops[0]))
        assert _dmt_zz.prepare_blocks(ws, [dual, *ops[1:]], 0, 5, 5) is None
    ops[-1].requires_grad_()
    assert _dmt_zz.prepare_blocks(ws, list(ops), 0, 5, 5) is None
    ops[-1].requires_grad_(False)
    ws.cores[2].requires_grad_()
    assert _dmt_zz.prepare_blocks(ws, list(ops), 0, 5, 5) is None
