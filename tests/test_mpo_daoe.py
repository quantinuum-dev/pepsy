"""DAOE on a physical MPO, checked independently in Pauli coordinates."""

from functools import reduce
from itertools import product

import numpy as np
import pytest
import quimb.tensor as qtn

from _dmt_test_helpers import fixed_square_regions
from test_mpo_dmt_replay import dense, embed, gate, marginal, mixture, mpo_marginal
from pepsy.operators import PauliDampingMPO
from pepsy.optimizers import MpoOptimizer
from pepsy.tensors import OneDMap


def damp_dense(rho, damping):
    """Enumerate all Pauli strings on a small lattice as a test oracle."""
    pauli = (np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1]))
    result = np.zeros_like(rho, dtype=complex)
    for word in product(range(4), repeat=damping.nsites):
        op = reduce(np.kron, [pauli[s] for s in word])
        weight = sum(s != 0 for s in word)
        factor = np.exp(-damping.gamma * max(weight - damping.max_weight, 0))
        result += factor * np.vdot(op, rho) * op / len(rho)
    return result


@pytest.mark.parametrize("mode", ["daoe", "dmt"])
@pytest.mark.parametrize("every", [None, 2])
def test_scheduled_damping_matches_exact_pauli_action(mode, every):
    initial, _, _ = mixture(4, rank=5)
    initial.exponent = 0.25
    queue = [
        (gate(19), (3, 0)),
        (np.diag([1.0, 1j]), (1,)),
        (gate(4), (2, 1)),
        (gate(7), (0, 2)),
        (gate(9), (2, 3)),
    ]
    damping = PauliDampingMPO(4, 1, 0.45)
    opt = MpoOptimizer(initial, queue, chi=16, mode=mode, contraction_opt="greedy")
    kwargs = (
        dict(
            dmt_regions=opt.dmt_lattice_regions(OneDMap(2, 2), region_shape="L"),
            dmt_diagnostics=True,
            dmt_check_regions=True,
        )
        if mode == "dmt"
        else {}
    )
    target = dense(initial)
    norms = {}
    for step, (g, sites) in enumerate(queue, 1):
        full = embed(g, sites, 4)
        target = full @ target @ full.conj().T
        if step in ([5] if every is None else [2, 4]):
            before = np.linalg.norm(target)
            target = damp_dense(target, damping)
            norms[step] = (before, np.linalg.norm(target))
    actual = opt.run(daoe=damping, daoe_every=every, cutoff=0.0, timing=True, **kwargs)
    np.testing.assert_allclose(dense(actual), target, atol=2e-12)
    assert len(opt.get_dmt_reports()) == (len(queue) if mode == "dmt" else 0)
    events = opt.get_daoe_reports()
    assert [event["after_gate"] for event in events] == list(norms)
    for event in events:
        assert (event["norm_before"], event["norm_after"]) == pytest.approx(
            norms[event["after_gate"]]
        )
        assert (event["dmt_report"] is not None) == (mode == "dmt")
    assert opt.get_run_timing()["stages"]["daoe.filter"]["calls"] == len(events)
    assert opt.norm_diagnostics()["cumulative_fidelity"] is None


@pytest.mark.parametrize("periodic, count", [(False, 16), (True, 36)])
def test_l_regions_follow_physical_axes_and_storage_permutation(periodic, count):
    mapper = OneDMap(3, 3, mode="snake-row-major")
    opt = MpoOptimizer(qtn.MPO_identity(9), chi=24, mode="dmt", contraction_opt="greedy")
    order = (7, 1, 2, 3, 4, 5, 6, 0, 8)
    opt.apply_layout(order)
    corners = opt.dmt_lattice_regions(mapper, region_shape="L", periodic=periodic)
    assert len(corners) == count
    assert corners == fixed_square_regions(
        3, 3, mapper=mapper, site_order=order, periodic=periodic, kind="l_shapes"
    )
    assert set(corners) < set(opt.dmt_lattice_regions(mapper, periodic=periodic))
    with pytest.raises(ValueError, match="region_shape"):
        opt.dmt_lattice_regions(mapper, region_size=4, region_shape="L")


def test_lossy_filter_preserves_all_physical_l_densities():
    initial, _, _ = mixture(9, rank=64)
    opt = MpoOptimizer(initial, chi=24, contraction_opt="greedy")
    regions = fixed_square_regions(3, 3, map_mode="snake-row-major", kind="l_shapes")
    out, report = opt.apply_daoe(
        max_weight=3,
        gamma=0.2,
        regions=regions,
        cutoff=0.0,
        return_report=True,
        measure_errors=True,
        check_regions=True,
    )
    assert out.max_bond() <= 24
    assert report.global_hs_error > 1e-6
    assert report.max_local_rdm_error < 2e-12
    for region in regions:
        np.testing.assert_allclose(
            mpo_marginal(out, region), mpo_marginal(initial, region), atol=2e-12
        )
    (event,) = opt.get_daoe_reports()
    assert event["after_gate"] == 0 and event["dmt_report"] is report
    assert event["norm_after"] == pytest.approx(np.linalg.norm(dense(out)))


def test_consecutive_dmt_filters_preserve_each_local_post_gate_target():
    initial, _, _ = mixture(6, rank=32)
    queue = [(gate(3), (0, 5)), (gate(4), (2, 3)), (gate(9), (4, 1))]
    opt = MpoOptimizer(initial, queue, chi=16, mode="dmt", contraction_opt="greedy")
    corners = opt.dmt_lattice_regions(OneDMap(2, 3), region_shape="L")
    snapshots = [dense(initial)]

    def check(candidate):
        g, where = queue[len(snapshots) - 1]
        full = embed(g, where, 6)
        target = full @ snapshots[-1] @ full.conj().T
        actual = dense(candidate)
        for region in corners:
            np.testing.assert_allclose(
                marginal(actual, 6, region), marginal(target, 6, region), atol=2e-12
            )
        snapshots.append(actual)
        return True

    with pytest.warns(RuntimeWarning, match="finite_check"):
        opt.run(
            daoe=PauliDampingMPO(6, 3, 0.3),
            daoe_every=1,
            dmt_regions=corners,
            dmt_check_regions=True,
            finite_check=check,
            cutoff=0.0,
        )
    assert len(snapshots) == 4
    assert len(opt.get_daoe_reports()) == 3


@pytest.mark.parametrize("mode", ["daoe", "dmt"])
def test_real_traceless_operator_in_place(mode):
    z = np.diag([1.0, -1.0])
    initial = qtn.MPO_product_operator([z, np.eye(2), z, z], upper_ind_id="u{}", lower_ind_id="v{}")
    expected = np.exp(-0.6) * dense(initial)
    opt = MpoOptimizer(initial, chi=8, mode=mode, inplace=True, contraction_opt="greedy")
    kwargs = dict(variant="operator") if mode == "dmt" else {}
    result = opt.apply_daoe(max_weight=1, gamma=0.3, **kwargs)
    assert result is initial
    np.testing.assert_allclose(dense(result), expected, atol=2e-13)
    assert all(np.isrealobj(t.data) for t in result)
    assert opt.get_daoe_reports()[0]["compression"] == ("dmt" if mode == "dmt" else "svd")


def test_invalid_schedules_and_identity_filter_are_side_effect_free():
    opt = MpoOptimizer(qtn.MPO_identity(4), chi=2, mode="daoe", contraction_opt="greedy")
    original = opt.p
    for every in (False, 0, -1, 2.5):
        with pytest.raises(ValueError, match="daoe_every"):
            opt.run(daoe=PauliDampingMPO(4, 1, 0.1), daoe_every=every)
    with pytest.raises(TypeError, match="PauliDampingMPO"):
        opt.run()
    with pytest.raises(ValueError, match="length"):
        opt.apply_daoe(PauliDampingMPO(3, 1, 0.1))
    assert opt.run(daoe=PauliDampingMPO(4, 1, 0.2)) is original
    assert opt.apply_daoe(max_weight=1, gamma=0.0) is original
    assert opt.apply_daoe(max_weight=4, gamma=0.1) is original
    assert opt.get_daoe_reports() == ()
    qutrit = qtn.MPO_product_operator([np.eye(3)] * 4)
    opt = MpoOptimizer(qutrit, chi=4, contraction_opt="greedy")
    with pytest.raises(ValueError, match="qubit"):
        opt.apply_daoe(max_weight=1, gamma=0.1)


def test_failed_damping_restores_previous_run_and_reports(monkeypatch):
    from pepsy.optimizers.mpo.daoe import DampingPlan

    initial, _, _ = mixture(4, rank=4)
    opt = MpoOptimizer(
        initial,
        [(gate(0), (3, 1)), (gate(2), (0, 2))],
        chi=16,
        mode="dmt",
        contraction_opt="greedy",
    )
    damping = PauliDampingMPO(4, 1, 0.3)
    opt.run(daoe=damping, dmt_diagnostics=True)
    before = dense(opt.p)
    center = opt.info_c.copy()
    reports = opt.get_daoe_reports(), opt.get_dmt_reports()
    original = DampingPlan.protected

    def fail_second(plan, optimizer, step, *args):
        if step == 2:
            raise FloatingPointError("filter failure")
        return original(plan, optimizer, step, *args)

    monkeypatch.setattr(DampingPlan, "protected", fail_second)
    with pytest.raises(FloatingPointError, match="filter failure"):
        opt.run(daoe=damping, daoe_every=1, dmt_diagnostics=True, atomic=True)
    np.testing.assert_array_equal(dense(opt.p), before)
    assert opt.info_c == center
    assert (opt.get_daoe_reports(), opt.get_dmt_reports()) == reports


def test_daoe_follows_complete_kraus_sum_and_keeps_its_trace_ledger():
    initial, _, _ = mixture(3, rank=4)
    operators = (np.diag([1.0, 0.8]), np.array([[0.0, 0.6], [0.0, 0.0]]))
    event = MpoOptimizer.kraus_event(operators, 1)
    opt = MpoOptimizer(initial, [event], chi=8, mode="daoe", contraction_opt="greedy")
    damping = PauliDampingMPO(3, 0, 0.25)
    maps = [embed(k, (1,), 3) for k in operators]
    target = sum(k @ dense(initial) @ k.conj().T for k in maps)
    result = opt.run(daoe=damping, cutoff=0.0)
    np.testing.assert_allclose(dense(result), damp_dense(target, damping), atol=2e-12)
    assert opt.channel_diagnostics()["trace_preserving"]
    assert [event["after_gate"] for event in opt.get_daoe_reports()] == [1]


def test_daoe_declines_block_sparse_inputs_before_applying_gates():
    pytest.importorskip("symmray.fermionic_local_operators")
    from pepsy.tensors import Fermion, ps_to_mpo

    fermion = Fermion(spinful=False, symmetry="U1", dtype="complex128")
    initial = ps_to_mpo(4, fermion=fermion, occupations=[1, 0, 1, 0])
    opt = MpoOptimizer(
        initial,
        [(fermion.hopping_gate(0.1, t=1.0), (0, 1))],
        chi=16,
        mode="dmt",
        contraction_opt="greedy",
    )
    before = opt.p
    with pytest.raises(NotImplementedError, match="dense open-boundary"):
        opt.run(daoe=PauliDampingMPO(4, 1, 0.35))
    assert opt.p is before


def test_mapped_ising_example_compares_the_same_first_period():
    from examples.mpo_daoe_ising import compare

    rows = list(compare(steps=1, gammas=(0.0, 0.1)))
    assert len(rows) == 4
    undamped, damped = (row for row in rows if row["compression"] == "L-DMT")
    assert damped["hs_norm"] < undamped["hs_norm"]
    assert damped["trace_error"] < 2e-12
    assert damped["pair_rms"] == pytest.approx(undamped["pair_rms"], abs=2e-12)


@pytest.mark.parametrize("backend", ["torch", "jax"])
@pytest.mark.parametrize("mode", ["daoe", "dmt"])
def test_filter_stays_on_native_backend(backend, mode):
    import autoray as ar

    lib = pytest.importorskip(backend)
    initial, _, _ = mixture(4, rank=4, dtype="complex64")
    damping = PauliDampingMPO(4, 1, 0.35)
    expected = damp_dense(dense(initial), damping)
    initial.apply_to_arrays(lib.as_tensor if backend == "torch" else lib.numpy.asarray)
    opt = MpoOptimizer(initial, chi=16, mode=mode, contraction_opt="greedy")
    result = opt.apply_daoe(damping, cutoff=0.0)
    assert all(ar.infer_backend(t.data) == backend for t in result)
    np.testing.assert_allclose(dense(result), expected, atol=3e-6)
