"""Stateful DMT replay on the shared unitary gate stream."""

import numpy as np
import pytest
import quimb.tensor as qtn

from _mps_test_helpers import _assert_canonical_center, _dense_operator_rdm, _dense_qubit_rdm, _evolve_dense_qubits
from _dmt_test_helpers import fixed_square_regions
from pepsy.operators import PauliMPO, square_lattice_dmt_regions
from pepsy.optimizers import DmtOptimizer, MpsOptimizer
from pepsy.tensors import OneDMap


pytestmark = pytest.mark.mps


@pytest.mark.parametrize("adjoint, limit_key, cost_key", [
    (False, "gate_batch_max_log10_flops", "log10_flops"),
    (True, "gate_batch_max_peak_bytes", "peak_memory_bytes"),
])
def test_exact_gate_cost_budget_reuses_the_fixed_layout_plan(adjoint, limit_key, cost_key):
    state = qtn.MPS_computational_state("0010", dtype="complex128")
    gates = [("H", 0), ("rzz", .24, 0, 3), ("rzz", .31, 1, 2), ("H", 3)]
    moment = PauliMPO.collective_z_squared(state.L).to_mpo()
    settings = dict(chi=4, mode="gate-exact", n_steps=0, solver="dmrg", contraction_opt="greedy",
                    mps_cumulative_fidelity=None, patches=((0, 2, 3), (0,)), initial_guess="fit",
                    observables=((moment, 1.),))
    probe = DmtOptimizer(state, gates, **settings)
    _, singles = probe.run(adjoint=adjoint, gate_batch_size=1, return_info=True, gate_batch_max_log10_flops=20.)
    limit = max(b["contraction_cost"][cost_key] for b in singles["batches"])
    if cost_key == "log10_flops":
        limit += 1e-12

    fitter = DmtOptimizer(state, gates, **settings)
    stream = tuple(fitter.gate_stream)
    if adjoint:
        stream = tuple((np.asarray(gate).conj().T, sites) for gate, sites in reversed(stream))
    expected = state.to_dense().ravel()
    for reused in (False, True):
        expected = _evolve_dense_qubits(expected, stream, state.L)
        _, info = fitter.run(adjoint=adjoint, return_info=True, **{limit_key: limit})
        assert info["gate_batch_plan_reused"] is reused
        assert len(info["batches"]) > 1
        assert tuple(i for batch in info["batches"] for i in batch["gate_indices"]) == info["gate_indices"]
        for batch in info["batches"]:
            assert batch["contraction_cost"][cost_key] <= limit
        assert abs(np.vdot(expected, fitter.to_dense())) ** 2 == pytest.approx(1., abs=2e-11)

    original = fitter.to_dense().copy()
    with pytest.raises(ValueError, match="exceeds the exact DMT contraction budget"):
        fitter.run(gate_batch_max_peak_bytes=1)
    np.testing.assert_array_equal(fitter.to_dense(), original)


def test_exact_gate_cost_budget_only_sizes_the_post_handoff_gates():
    state = qtn.MPS_computational_state("0000", dtype="complex128")
    entangle = np.sqrt(.99) * np.eye(4) + .1j * np.kron(np.eye(2)[::-1], np.eye(2)[::-1])
    gates = [("X", 0), (entangle, (1, 2)), ("X", 3)]
    fitter = DmtOptimizer(state, gates, chi=1, mode="gate-exact", n_steps=0, solver="dmrg",
                          contraction_opt="greedy", initial_guess="fit")
    _, info = fitter.run(gate_batch_max_log10_flops=8.5, mps_min_cumulative_fidelity=.998, return_info=True)
    assert info["mps_replay"]["gate_indices"] == (0,)
    assert info["mps_replay"]["rejected_gate_index"] == 1
    assert info["mps_cumulative_fidelity"] is None
    assert tuple(i for batch in info["batches"] for i in batch["gate_indices"]) == (1, 2)


def test_exact_gate_cost_budget_accounts_for_scalar_patches():
    state = qtn.MPS_computational_state("000000", dtype="complex128")
    gates = [("H", 0), ("rzz", .22, 0, 3)]
    options = dict(chi=2, mode="gate-exact", solver="dmrg", n_steps=0, initial_guess="previous",
                   mps_cumulative_fidelity=None, contraction_opt="greedy",
                   patching=dict(lattice_shape=(2, 3), region_size=2, patch_shape=(2, 2)))
    fit = DmtOptimizer(state, gates, **options)
    limits = dict(gate_batch_size=1, gate_batch_max_log10_flops=20., return_info=True)
    _, scalar = fit.run(**limits)
    assert scalar["batches"][0]["fit"]["local_target_source"] == "layered_circuit"
    _, repeat = fit.run(**limits)
    assert repeat["gate_batch_plan_reused"]

    fit.rdm_loss = "dense"
    _, dense = fit.run(**limits)
    assert dense["batches"][0]["fit"]["local_target_source"] == "circuit_lightcone"
    assert not dense["gate_batch_plan_reused"]
    scalar_limit = max(batch["contraction_cost"]["log10_flops"] for batch in scalar["batches"])
    dense_limit = max(batch["contraction_cost"]["log10_flops"] for batch in dense["batches"])
    assert dense_limit < scalar_limit

    # A budget that fits a dense readout cannot admit the same scalar schedule.
    fit.rdm_loss = "auto"
    before = fit.p
    with pytest.raises(ValueError, match="exceeds the exact DMT contraction budget"):
        fit.run(gate_batch_size=1, gate_batch_max_log10_flops=(scalar_limit + dense_limit) / 2)
    assert fit.p is before
    assert fit.info is dense


@pytest.mark.parametrize("slack", [0., .05])
@pytest.mark.parametrize("refiner", ["mma", "ccsaq"])
def test_mpo_nlopt_refines_global_fidelity_within_rdm_bound(slack, refiner):
    pytest.importorskip("nlopt")
    torch = pytest.importorskip("torch")
    local_a = np.diag([.8, .2]).astype(complex)
    local_b = np.array([[.55, .18 + .08j], [.18 - .08j, .45]])
    identity = np.eye(2)
    x = np.array([[0., 1.], [1., 0.]])
    projector = np.diag([1., 0.])
    cnot = np.kron(projector, identity) + np.kron(identity - projector, x)
    rotation = np.cos(.31) * identity - 1j * np.sin(.31) * x
    basis_change = np.array([[1., -1j], [1., 1j]]) / np.sqrt(2.)
    operator = np.kron(rotation, basis_change) @ cnot
    target = operator @ np.kron(local_a, local_b) @ operator.conj().T
    state = qtn.MPO_product_operator([torch.as_tensor(local_a), torch.as_tensor(local_b)])
    step = qtn.MatrixProductOperator.from_dense(torch.as_tensor(operator), dims=[2, 2], cutoff=0.)
    opt = DmtOptimizer(
        state, chi=1, patches=((0,),), initial_guess="previous",
        mps_cumulative_fidelity=None, contraction_opt="greedy",
        local_slack=slack, n_steps=2, refine_steps=30, refine_solver=refiner,
        refine_objective="fidelity",
    )

    result, info = opt.run(mpo=step, return_info=True)
    fitted = result.to_dense().detach().numpy()
    fidelity = (abs(np.vdot(target, fitted)) / np.linalg.norm(target) / np.linalg.norm(fitted)) ** 2
    rdm_error = np.linalg.norm(np.trace((fitted - target).reshape((2,) * 4), axis1=1, axis2=3)) ** 2
    assert info["refinement_solver"] == refiner
    assert info["refinement_accepted"]
    assert info["local_reference_density_error"] < info["initial_density_error"]
    assert info["local_density_limit"] == pytest.approx((1 + slack) * info["local_reference_density_error"])
    assert rdm_error <= info["local_density_limit"]
    assert fidelity > info["local_reference_hilbert_schmidt_fidelity"] + .05
    assert info["density_error"] == pytest.approx(rdm_error, abs=1e-12)
    assert info["hilbert_schmidt_fidelity"] == pytest.approx(fidelity, abs=1e-12)
    assert info["refinement_error"] == pytest.approx(1 - fidelity, abs=1e-12)
    assert info["hilbert_schmidt_error"] == pytest.approx(np.linalg.norm(fitted - target) ** 2, abs=1e-12)
    assert result.max_bond() == 1
    assert np.trace(fitted) == pytest.approx(1.)


def test_ell_selects_connected_periodic_patches_for_density_matching():
    mapper = OneDMap(3, 3, mode="snake-row-major")
    state = qtn.MPS_computational_state("0" * 9, dtype="complex128")
    target = qtn.MPS_computational_state("1" + "0" * 8, dtype="complex128")
    regions = square_lattice_dmt_regions(3, 3, region_size=3, mapper=mapper, periodic=True)
    optimizer = DmtOptimizer(
        state, chi=2, mapper=mapper, ell=3, periodic=True, n_steps=0,
        initial_guess="previous", contraction_opt="greedy", rdm_loss="dense",
    )
    _, info = optimizer.run(global_target=target, return_info=True)
    expected = 2 * sum(0 in support for support in regions) / len(regions)
    assert info["initial_density_error"] == pytest.approx(expected, abs=2e-13)


@pytest.mark.parametrize("mode", DmtOptimizer.supported_modes())
def test_dmt_optimizer_reuses_the_gate_queue_on_the_live_state(mode):
    state = qtn.MPS_computational_state("0000", dtype="complex128")
    original = state.to_dense().ravel().copy()
    angle = .31
    h = np.array([[1., 1.], [1., -1.]]) / np.sqrt(2.)
    rzz = np.diag(np.exp(-.5j * angle * np.array([1., -1., -1., 1.])))
    x = np.array([[0., 1.], [1., 0.]])
    stream = MpsOptimizer(state, [("H", 3), (("rzz", angle), (3, 0))], chi=4).gate_stream
    opt = DmtOptimizer(state, iter(stream), chi=4, mode=mode, n_steps=0, solver="dmrg", contraction_opt="greedy")
    assert opt.chi == 4
    assert opt.add_gates((x, 1)) is opt
    assert tuple(sites for _, sites in opt.gate_stream) == ((3,), (3, 0), (1,))
    batch_options = {"gate_batch_size": 1} if mode == "gate-exact" else {"reference_mode": "direct"}
    directed = ((h, (3,)), (rzz, (3, 0)), (x, (1,)))
    expected = original
    for _ in range(2):
        expected = _evolve_dense_qubits(expected, directed, state.L)
        result, info = opt.run(return_info=True, **batch_options)
        assert result is opt.p
        assert info is opt.info
        assert info["gate_indices"] == (0, 1, 2)
        assert info["mps_replay"]["mode"] == "dmrg"
        assert info["batches"] == ()
        assert abs(np.vdot(expected, opt.to_dense())) ** 2 == pytest.approx(1., abs=2e-12)
    assert len(opt.gate_stream) == 3
    np.testing.assert_array_equal(state.to_dense().ravel(), original)


@pytest.mark.parametrize("mode", DmtOptimizer.supported_modes())
@pytest.mark.parametrize("adjoint", [False, True])
def test_dmt_optimizer_carries_fidelity_and_retries_threshold_gate_on_dmt(mode, adjoint):
    state = qtn.MPS_computational_state("0000", dtype="complex128")
    x = np.array([[0., 1.], [1., 0.]])
    loss = 2e-4
    entangle = np.sqrt(1. - loss) * np.eye(4) + 1j * np.sqrt(loss) * np.kron(x, x)
    gates = [(x, (0,)), (entangle, (1, 2))]
    stream = [(entangle.conj().T, (1, 2)), gates[0]] if adjoint else gates
    settings = dict(mode=mode, n_steps=0, solver="dmrg", contraction_opt="greedy")
    batch_options = {"gate_batch_size": 1} if mode == "gate-exact" else {"reference_mode": "direct"}
    opt = DmtOptimizer(state, stream, chi=1, **settings)

    for count in (1, 2):
        opt.run(adjoint=adjoint, **batch_options)
        assert opt.info["batches"] == ()
        assert opt.info["mps_replay"]["gate_indices"] == ((1, 0) if adjoint else (0, 1))
        assert opt.mps_cumulative_fidelity == pytest.approx((1. - loss) ** count, abs=2e-12)

    # The third trial would carry the product below 0.9995 even though
    # each individual weak entangling gate retains about 0.9998.
    prefix = opt.p.gate(x, (0,), contract=True)
    suffix = [gates[-1], (x, (3,))]
    expected = DmtOptimizer(prefix, suffix, chi=1, mps_cumulative_fidelity=None, **settings).run(**batch_options)
    if adjoint:
        opt.set_gates([suffix[-1], *stream])
    else:
        opt.add_gates(suffix[-1])
    result, info = opt.run(adjoint=adjoint, return_info=True, **batch_options)
    assert info["mps_replay"]["gate_indices"] == ((2,) if adjoint else (0,))
    assert info["mps_replay"]["rejected_gate_index"] == 1
    assert info["mps_replay"]["rejected_retained_fidelity"] == pytest.approx((1. - loss) ** 3, abs=2e-12)
    assert tuple(i for batch in info["batches"] for i in batch["gate_indices"]) == ((1, 0) if adjoint else (1, 2))
    assert abs(np.vdot(result.to_dense(), expected.to_dense())) ** 2 == pytest.approx(1., abs=2e-12)
    assert opt.mps_cumulative_fidelity is None

    opt.set_gates([("X", 0)]).run(**batch_options)
    assert opt.info["mps_replay"] is None
    assert opt.info["batches"][0]["gate_indices"] == (0,)
    assert opt.mps_cumulative_fidelity is None


def test_dmt_optimizer_uses_dmt_when_the_incoming_fidelity_equals_the_floor():
    state = qtn.MPS_computational_state("00", dtype="complex128")
    opt = DmtOptimizer(state, [("X", 0)], chi=1, mode="gate-exact", mps_cumulative_fidelity=.9995,
                       solver="dmrg", n_steps=0, contraction_opt="greedy")
    _, info = opt.run(return_info=True)
    assert info["mps_replay"] is None
    assert info["batches"][0]["gate_indices"] == (0,)
    assert opt.mps_cumulative_fidelity is None


@pytest.mark.parametrize("mode", DmtOptimizer.supported_modes())
def test_dmt_optimizer_defaults_to_midpoint_with_variable_bonds(mode):
    state = qtn.MPS_computational_state("0000", dtype="complex128")
    opt = DmtOptimizer(state, [("X", 0)], chi=3, mode=mode, fixed_bond_layout=False,
                       mps_cumulative_fidelity=None, n_steps=0, solver="dmrg", contraction_opt="greedy")
    result, info = opt.run(return_info=True)

    assert info["batches"][0]["fit"]["center_site"] == state.L // 2
    _assert_canonical_center(result, state.L // 2)


def test_dmt_optimizer_normalizes_the_canonical_seed_before_joint_solve(monkeypatch):
    pytest.importorskip("jax")
    from pepsy.solvers.gradient import GradientOptimizer

    state = qtn.MPS_computational_state("0000", dtype="complex128")
    state[0].modify(data=3. * state[0].data)
    center = 1
    run = GradientOptimizer.run
    seed_norms = []

    def record_seed_norm(self, *, params_init, **kwargs):
        seed_norms.append(np.linalg.norm(np.asarray(params_init[center])))
        return run(self, params_init=params_init, **kwargs)

    monkeypatch.setattr(GradientOptimizer, "run", record_seed_norm)
    opt = DmtOptimizer(state, [("H", 1)], chi=2, mode="gate-exact", center_site=center,
                       mps_cumulative_fidelity=None, initial_guess="previous", n_steps=1,
                       contraction_opt="greedy")
    result = opt.run()

    assert seed_norms == pytest.approx([1.], abs=2e-12)
    _assert_canonical_center(result, center)
    assert np.linalg.norm(state.to_dense()) == pytest.approx(3.)


def test_dmt_optimizer_maps_a_wide_gate_stream():
    state = qtn.MPS_computational_state("0101", dtype="complex128")
    mapper = OneDMap(2, 2, mode="snake")
    coordinates, _ = mapper.build()
    sites = (3, 1, 0, 2)
    gate = np.roll(np.eye(16), 1, axis=0)
    opt = DmtOptimizer(state, 4, mapper=mapper, n_steps=0, solver="dmrg", contraction_opt="greedy")
    assert opt.set_gates([(gate, tuple(coordinates[i] for i in sites))]) is opt
    assert opt.gate_stream[0][1] == sites
    assert opt.set_mode("gate-exact") is opt
    out = opt.run(adjoint=True).to_dense().ravel()
    exact = _evolve_dense_qubits(state.to_dense(), [(gate.T, sites)], state.L)
    assert abs(np.vdot(exact, out)) ** 2 == pytest.approx(1., abs=2e-12)


def test_dmt_optimizer_mpo_step_and_failed_stream_preserve_live_state():
    state = qtn.MPS_computational_state("00", dtype="complex128")
    opt = DmtOptimizer(state, 2, n_steps=0, solver="dmrg", contraction_opt="greedy")
    assert opt.run() is opt.p
    opt.set_gates([("X", 0)])
    queue = opt.gate_stream
    with pytest.raises(ValueError, match="unitary gate entries"):
        opt.add_gates([("measure", "Z", 0)])
    assert opt.gate_stream is queue

    step = qtn.MPO_product_operator([np.eye(2), np.array([[0., 1.], [1., 0.]])])
    p, info = opt.run(mpo=step, return_info=True)
    np.testing.assert_allclose(p.to_dense().ravel(), [0., 1., 0., 0.], atol=2e-12)
    assert info["global_target_source"] == "evolution_mpo"
    assert opt.gate_stream is queue

    opt.add_gates([(np.eye(2) * .5, (0,))])
    with pytest.raises(ValueError, match="unitary gates"):
        opt.run(mode="gate-exact", gate_batch_size=1)
    assert opt.p is p
    assert opt.info is info
    assert opt.mode == "gate-compressed"


@pytest.mark.parametrize("reference_cap", [None, 4])
def test_dmt_optimizer_mpo_replay_switches_on_cumulative_fidelity(reference_cap, monkeypatch):
    state = qtn.MPS_computational_state("000", dtype="complex128")
    x = np.array([[0., 1.], [1., 0.]])
    loss = 2e-4
    entangler = np.sqrt(1. - loss) * np.eye(4) + 1j * np.sqrt(loss) * np.kron(x, x)
    unitary = np.kron(x, entangler)
    mpo = qtn.MatrixProductOperator.from_dense(unitary, dims=(2,) * state.L, cutoff=0.)
    patches = ((0,), (1, 2))
    settings = dict(chi=1, patches=patches, solver="dmrg", n_steps=0, contraction_opt="greedy")
    opt = DmtOptimizer(state, **settings)
    fit_options = dict(mpo=mpo, adjoint=True, reference_max_bond=reference_cap, return_info=True)
    reference = opt._evolution_reference
    built_caps = []

    def record_reference(state, gates, mpo, cap, **kwargs):
        built_caps.append(cap)
        return reference(state, gates, mpo, cap, **kwargs)

    monkeypatch.setattr(opt, "_evolution_reference", record_reference)
    for count in (1, 2):
        _, info = opt.run(**fit_options)
        replay = info["mps_replay"]
        assert replay["accepted"]
        assert (replay["mode"], replay["fit_init_strategy"], replay["max_bond"]) == ("dmrg", "guess-src", 1)
        assert opt.mps_cumulative_fidelity == pytest.approx((1. - loss) ** count, abs=2e-12)
        assert built_caps == []

    before = opt.p
    result, info = opt.run(**fit_options)
    assert not info["mps_replay"]["accepted"]
    assert info["mps_replay"]["retained_fidelity"] == pytest.approx((1. - loss) ** 3, abs=2e-12)
    assert opt.mps_cumulative_fidelity is None
    assert built_caps == ([] if reference_cap is None else [reference_cap])
    assert info["local_target_source"] == "evolution_mpo"
    assert info["global_target_source"] == ("evolution_mpo" if reference_cap is None else "compressed_reference")
    expected, _ = DmtOptimizer(before, mps_cumulative_fidelity=None, **settings).run(**fit_options)
    assert abs(np.vdot(result.to_dense(), expected.to_dense())) ** 2 == pytest.approx(1., abs=2e-12)
    target = (unitary.conj().T @ before.to_dense()).ravel()
    error = np.mean([np.linalg.norm(_dense_qubit_rdm(result.to_dense(), p, state.L)
                                    - _dense_qubit_rdm(target, p, state.L)) ** 2 for p in patches])
    assert info["density_error"] == pytest.approx(error, abs=2e-12)

    opt.set_gates([("X", 0)]).run()
    assert opt.info["mps_replay"] is None
    assert opt.info["batches"][0]["gate_indices"] == (0,)


@pytest.mark.parametrize("loss, accepted", [(4.9998e-4, True), (5.0002e-4, False)])
def test_dmt_optimizer_mpo_rechecks_single_precision_near_the_cutoff(loss, accepted):
    state = qtn.MPS_computational_state("00", dtype="complex64")
    x = np.array([[0., 1.], [1., 0.]])
    unitary = (np.sqrt(1. - loss) * np.eye(4) + 1j * np.sqrt(loss) * np.kron(x, x)).astype("complex64")
    mpo = qtn.MatrixProductOperator.from_dense(unitary, dims=(2, 2), cutoff=0.)
    promoted = mpo.copy()
    promoted.apply_to_arrays(lambda array: array.astype("complex128"))
    target = promoted.to_dense()[:, 0]
    fidelity = (abs(target[0]) ** 2 / np.vdot(target, target)).real

    opt = DmtOptimizer(state, chi=1, solver="dmrg", n_steps=0, contraction_opt="greedy")
    _, info = opt.run(mpo=mpo, return_info=True)
    assert info["mps_replay"]["fidelity"] == pytest.approx(fidelity, abs=2e-11, rel=0.)
    assert info["mps_replay"]["accepted"] is accepted


@pytest.mark.parametrize("evolution", ["gate-exact", "gate-compressed", "mpo"])
def test_dmt_optimizer_explicit_dmrg_keeps_fixed_bonds_and_a_canonical_center(evolution, monkeypatch):
    from pepsy.fitting import _density_dmrg, _density_warmup

    state = qtn.MPS_computational_state("000000", dtype="complex128")
    mode = "gate-compressed" if evolution == "mpo" else evolution
    warmup_sweeps = int(evolution == "gate-exact")
    opt = DmtOptimizer(state, [("X", 5)], chi=3, mode=mode, n_steps=2, patches=((0, 3), (1, 2)),
                       solver="dmrg", contraction_opt="greedy", warmup_sweeps=warmup_sweeps)
    opt.run()
    assert opt.p.bond_sizes() == [1] * 5
    assert opt.info["mps_replay"]["mode"] == "dmrg"

    update = _density_dmrg._step_mps
    warmup_update = _density_warmup._PatchEnvironments.update
    bonds = [2, 3, 3, 3, 2]
    visited = []
    warmed = []

    def check(candidate, site):
        assert candidate.bond_sizes() == bonds
        _assert_canonical_center(candidate, site)

    def check_center(candidate, site, *args):
        check(candidate, site)
        result = update(candidate, site, *args)
        check(candidate, site)
        visited.append(site)
        return result

    def check_warmup(environment, site):
        check(environment.state, site)
        warmup_update(environment, site)
        check(environment.state, site)
        warmed.append(site)

    monkeypatch.setattr(_density_dmrg, "_step_mps", check_center)
    monkeypatch.setattr(_density_warmup._PatchEnvironments, "update", check_warmup)
    rng = np.random.default_rng(54)
    gate, _ = np.linalg.qr(rng.normal(size=(16, 16)) + 1j * rng.normal(size=(16, 16)))
    if evolution == "mpo":
        step = qtn.MatrixProductOperator.from_dense(np.kron(gate, np.eye(4)), dims=(2,) * state.L, cutoff=0.)
        run_options = {"mpo": step}
    else:
        opt.set_gates([(gate, (0, 1, 2, 3))])
        run_options = {}

    for requested in (None, 1):
        visited.clear()
        warmed.clear()
        fitted, info = opt.run(center_site=requested, return_info=True, **run_options)
        assert opt.mps_cumulative_fidelity is None
        assert visited[:state.L] == list(range(state.L))
        assert warmed == list(range(state.L)) * warmup_sweeps
        assert fitted.bond_sizes() == bonds
        center = state.L // 2 if requested is None else requested
        assert info["center_site"] == center
        _assert_canonical_center(fitted, center)
        fit_info = info if evolution == "mpo" else info["batches"][0]["fit"]
        assert fit_info["reused_loss_layout"] is (requested is not None)


def test_dmt_optimizer_default_solver_supports_gate_window_fits():
    pytest.importorskip("jax")
    state = qtn.MPS_computational_state("000", dtype="complex128")
    opt = DmtOptimizer(state, [("X", 1)], chi=2, patches=((1,),), n_steps=0, contraction_opt="greedy")
    assert opt.solver == "scipy"
    result, info = opt.run(gate_window="touching", return_info=True)
    assert info["gate_window"] == (1, 2)
    assert info["center_site"] == 1
    assert result.bond_sizes() == [2, 2]
    _assert_canonical_center(result, 1)
    exact = qtn.MPS_computational_state("010", dtype="complex128")
    assert abs(np.vdot(result.to_dense(), exact.to_dense())) ** 2 == pytest.approx(1., abs=2e-12)


def _mixed_density_mpo():
    return qtn.MPO_product_operator([
        np.array([[.8, -.08j], [.08j, .2]]),
        np.diag([.7, .3]),
        np.array([[.6, .1], [.1, .4]]),
    ])


def _dense_unitary(gates, length):
    identity = np.eye(2**length)
    return np.stack([_evolve_dense_qubits(column, gates, length) for column in identity], axis=1)


@pytest.mark.parametrize("mode", DmtOptimizer.supported_modes())
@pytest.mark.parametrize("adjoint", [False, True])
def test_dmt_density_mpo_queue_replays_conjugation_and_restores_center(mode, adjoint):
    rho = _mixed_density_mpo()
    initial = rho.to_dense()
    rng = np.random.default_rng(3)
    unitary, _ = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))
    x = np.array([[0., 1.], [1., 0.]])
    gates = [(unitary, (2, 0)), (x, (2,))]
    w = _dense_unitary(gates, rho.L)
    if adjoint:
        w = w.conj().T
    optimizer = DmtOptimizer(
        rho, gates, chi=4, mode=mode, center_site=0, fixed_bond_layout=True, mps_cumulative_fidelity=None,
        patches=((2, 0), (1,)), solver="dmrg", n_steps=0, contraction_opt="greedy",
    )
    options = {"gate_batch_size": 1} if mode == "gate-exact" else {"reference_mode": "direct"}
    expected = initial
    for _ in range(2):
        fitted, info = optimizer.run(adjoint=adjoint, return_info=True, **options)
        assert fitted is optimizer.p and isinstance(fitted, qtn.MatrixProductOperator)
        assert info["gate_indices"] == ((1, 0) if adjoint else (0, 1))
        assert info["center_site"] == 0
        for site in (1, 2):
            core = fitted[site]
            bond = next(iter(qtn.bonds(fitted[site - 1], core)))
            array = core.transpose(bond, *(ix for ix in core.inds if ix != bond)).data
            matrix = array.reshape(array.shape[0], -1)
            np.testing.assert_allclose(matrix @ matrix.conj().T, np.eye(matrix.shape[0]), atol=2e-12)
        expected = w @ expected @ w.conj().T
        np.testing.assert_allclose(fitted.to_dense(), expected, atol=2e-12)
    np.testing.assert_array_equal(rho.to_dense(), initial)


@pytest.mark.parametrize("mode", DmtOptimizer.supported_modes())
def test_dmt_density_mpo_handoff_shares_gate_and_operator_fidelities(mode):
    zero = np.diag([1., 0.])
    rho = qtn.MPO_product_operator([zero, zero])
    x = np.array([[0., 1.], [1., 0.]])
    loss = .0002
    u = np.sqrt(1. - loss) * np.eye(4) + 1j * np.sqrt(loss) * np.kron(x, x)
    step = qtn.MatrixProductOperator.from_dense(u, dims=[2, 2])
    options = dict(chi=1, mode=mode, patches=((0,), (1,)), n_steps=1, solver="dmrg", contraction_opt="greedy")
    opt = DmtOptimizer(rho, [(u, (0, 1))], **options)
    batch_options = {"gate_batch_size": 1} if mode == "gate-exact" else {"reference_mode": "direct"}
    result, info = opt.run(return_info=True, **batch_options)
    target = u @ rho.to_dense() @ u.conj().T
    dense = result.to_dense()
    fidelity = abs(np.vdot(target, dense))**2 / (np.linalg.norm(target) * np.linalg.norm(dense))**2
    assert info["mps_replay"]["metric"] == "hilbert_schmidt"
    assert opt.mps_cumulative_fidelity == pytest.approx(fidelity, abs=2e-12)
    source = opt.p

    expected = DmtOptimizer(source, mps_cumulative_fidelity=None, **options).run(mpo=step)
    actual, info = opt.run(mpo=step, return_info=True)
    assert not info["mps_replay"]["accepted"]
    assert info["mps_replay"]["retained_fidelity"] == pytest.approx(fidelity * info["mps_replay"]["fidelity"], abs=2e-12)
    assert info["mps_replay"]["fidelity"] > .9995
    assert opt.mps_cumulative_fidelity is None
    np.testing.assert_allclose(actual.to_dense(), expected.to_dense(), atol=2e-10)

    _, next_info = opt.set_gates([("X", 0)]).run(return_info=True, **batch_options)
    assert next_info["mps_replay"] is None
    assert next_info["batches"][0]["gate_indices"] == (0,)


@pytest.mark.parametrize("solver", ["dmrg", "scipy", "torch-lbfgs"])
def test_dmt_density_mpo_scalar_matches_dense_rdm_fit(solver):
    if solver == "scipy":
        pytest.importorskip("jax")
    rho = _mixed_density_mpo()
    if solver == "torch-lbfgs":
        torch = pytest.importorskip("torch")
        rho.apply_to_arrays(torch.as_tensor)
    x = np.array([[0., 1.], [1., 0.]])
    u = np.cos(.38) * np.eye(4) + 1j * np.sin(.38) * np.kron(x, x)
    outputs = []
    for readout in ("scalar", "dense"):
        opt = DmtOptimizer(
            rho, [(u, (2, 0))], chi=1, mode="gate-exact", patches=((2, 0), (1,), (1, 0)),
            mps_cumulative_fidelity=None, initial_guess="previous", solver=solver, n_steps=2,
            contraction_opt="greedy", rdm_loss=readout,
        )
        outputs.append(opt.run(return_info=True))
    (scalar, scalar_info), (dense, dense_info) = outputs
    assert scalar_info["local_target_source"] == "layered_circuit"
    assert scalar_info["loss"] < scalar_info["initial_loss"]
    assert scalar_info["density_error"] == pytest.approx(dense_info["density_error"], abs=2e-12)
    np.testing.assert_allclose(scalar.to_dense(), dense.to_dense(), atol=2e-10)


def test_dmt_density_mpo_gate_window_preserves_the_exterior_and_trace():
    pytest.importorskip("jax")
    exterior = np.array([[.8, -.08j], [.08j, .2]])
    rho = qtn.MPO_product_operator([exterior, np.diag([.8, .2]), np.diag([.7, .3]), np.diag([.6, .4])])
    x = np.array([[0., 1.], [1., 0.]])
    u = np.cos(.31) * np.eye(4) + 1j * np.sin(.31) * np.kron(x, x)
    gates = [(u, (3, 1)), (x, (2,))]
    w = _dense_unitary(gates, rho.L)
    opt = DmtOptimizer(rho, gates, chi=4, mode="gate-exact", patches=((1, 3), (2,), (0,)),
                       n_steps=2, contraction_opt="greedy")
    result, info = opt.run(gate_window="all", center_site=3, return_info=True)
    assert info["gate_window"] == (1, 4)
    assert info["center_site"] == 3
    assert info["window_patch_count"] == 3
    dense = result.to_dense()
    np.testing.assert_allclose(dense, w @ rho.to_dense() @ w.conj().T, atol=2e-12)
    np.testing.assert_allclose(np.trace(dense), 1., atol=2e-12)


@pytest.mark.parametrize("carry", [None, 1.])
def test_dmt_density_mpo_single_site_replay(carry):
    rho = qtn.MPO_product_operator([np.diag([.7, .3]).astype(np.complex64)])
    opt = DmtOptimizer(rho, [("X", 0)], chi=1, center_site=0, dtype=None, mps_cumulative_fidelity=carry,
                       solver="dmrg", n_steps=0, contraction_opt="greedy")
    result, info = opt.run(reference_mode="direct", return_info=True)
    assert result[0].data.dtype == np.complex64
    assert info["center_site"] == 0
    assert opt.mps_cumulative_fidelity == carry
    np.testing.assert_allclose(result.to_dense(), np.diag([.3, .7]), atol=3e-7)


@pytest.mark.parametrize("constrained", [False, True])
def test_dmt_mpo_expectation_target_uses_evolved_state_with_separate_global_reference(constrained):
    rho = qtn.MPO_product_operator([np.diag([1., 0.])])
    step = qtn.MPO_product_operator([np.array([[0., 1.], [1., 0.]])])
    observable = qtn.MPO_product_operator([np.diag([1., -1.])])
    if constrained:
        pytest.importorskip("jax")
        settings = {"expectation_constraints": ((observable, None, 1e-8),)}
    else:
        settings = {"solver": "dmrg", "observables": ((observable, 1.),)}
    opt = DmtOptimizer(rho, chi=1, initial_guess="dmt", n_steps=0, contraction_opt="greedy", **settings)
    fitted, info = opt.run(mpo=step, global_target=rho, return_info=True)

    np.testing.assert_allclose(fitted.to_dense(), np.diag([0., 1.]), atol=2e-12)
    assert info["hilbert_schmidt_error"] == pytest.approx(2.)
    if constrained:
        assert info["constraints_met"]
        assert info["expectation_errors"] == pytest.approx((0.,), abs=2e-12)
    else:
        assert info["initial_observable_error"] == pytest.approx(0., abs=2e-12)


@pytest.mark.parametrize("evolution", ["gate", "mpo"])
def test_protected_dmt_seed_preserves_evolved_plaquettes_at_a_lossy_cap(evolution):
    mapper = OneDMap(3, 2, mode="snake-row-major")
    coordinates, _ = mapper.build()
    regions = fixed_square_regions(3, 2, mapper=mapper)
    assert regions == ((0, 1, 4, 5), (1, 2, 3, 4))
    rng = np.random.default_rng(7)
    factor = rng.normal(size=(64, 5)) + 1j * rng.normal(size=(64, 5))
    rho = factor @ factor.conj().T
    rho /= np.trace(rho)
    state = qtn.MatrixProductOperator.from_dense(rho, dims=[2] * 6)
    x, z = np.array([[0., 1.], [1., 0.]]), np.diag([1., -1.])
    gate = np.cos(.19) * np.eye(4) + 1j * np.sin(.19) * np.kron(x, z)
    w = _dense_unitary([(gate, (0, 5))], state.L)
    evolved = w @ rho @ w.conj().T
    gates = [(gate, (coordinates[0], coordinates[5]))] if evolution == "gate" else None
    patches = tuple(tuple(coordinates[i] for i in region) for region in regions)
    options = dict(
        mode="gate-exact", mapper=mapper, patches=patches, initial_guess="dmt",
        dmt_seed_options={"region_selection": "min_cover"},
        solver="dmrg", n_steps=0, mps_cumulative_fidelity=None, contraction_opt="greedy",
    )
    fit = DmtOptimizer(state, gates, chi=32, **options)
    run_options = {}
    if evolution == "mpo":
        run_options = dict(mpo=qtn.MatrixProductOperator.from_dense(w, dims=[2] * 6), global_target=state)
    result, info = fit.run(return_info=True, **run_options)
    dense = result.to_dense()
    report = info["dmt_seed"]
    assert report.check_regions
    assert max(report.original_bond_dimensions) > 32
    assert result.bond_sizes() == [4, 16, 32, 16, 4]
    assert not report.preservation_errors
    assert np.linalg.norm(dense - evolved) > .1
    assert info["initial_density_error"] <= 2e-14
    np.testing.assert_allclose(dense, dense.conj().T, atol=2e-12)
    np.testing.assert_allclose(np.trace(dense), 1., atol=2e-12)
    for region in regions:
        np.testing.assert_allclose(_dense_operator_rdm(dense, region, 6), _dense_operator_rdm(evolved, region, 6),
                                   atol=2e-12)
    if evolution == "mpo":
        assert info["global_target_source"] == "supplied_reference"
        assert info["hilbert_schmidt_error"] == pytest.approx(np.linalg.norm(dense - rho)**2, abs=2e-12)
        capped = DmtOptimizer(state, chi=24, **options)
        previous = capped.p
        with pytest.raises(ValueError, match="protected budget"):
            capped.run(**run_options)
        assert capped.p is previous
        assert capped.info is None
