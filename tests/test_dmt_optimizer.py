"""Stateful DMT replay on the shared unitary gate stream."""

import json
from contextlib import ExitStack
from math import log10

import numpy as np
import pytest
import quimb.tensor as qtn

from _mps_test_helpers import _assert_canonical_center, _dense_operator_rdm, _dense_qubit_rdm, _evolve_dense_qubits
from _dmt_test_helpers import fixed_square_regions
from pepsy.operators import PauliMPO, square_lattice_dmt_regions
from pepsy.optimizers import BudgetedDmtOptimizer, DmtOptimizer, MpsOptimizer
from pepsy.tensors import OneDMap


pytestmark = pytest.mark.mps


def test_trust_krylov_iteration_terms_follow_the_retained_iterate(monkeypatch):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from scipy.optimize import OptimizeResult

    def minimize(objective, seed, *, callback, **_options):
        seed_loss, grad = objective(seed)
        trial = seed - 0.05 * grad
        trial_loss, _ = objective(trial)
        assert trial_loss != pytest.approx(seed_loss)
        callback(OptimizeResult(x=seed, fun=seed_loss))
        callback(OptimizeResult(x=trial, fun=trial_loss))
        return OptimizeResult(x=trial, fun=trial_loss, message="iteration cap")

    monkeypatch.setattr("scipy.optimize.minimize", minimize)
    with ExitStack() as stack:
        stack.callback(jax.config.update, "jax_enable_x64", jax.config.x64_enabled)
        jax.config.update("jax_enable_x64", True)
        state = qtn.MPS_computational_state("0000", dtype="complex128")
        state.apply_to_arrays(jnp.asarray)
        z = PauliMPO.from_terms(4, [(1., (0,), "Z")]).to_mpo()
        opt = BudgetedDmtOptimizer(
            state, [("rx", .8, 0), ("rzz", .3, 0, 3)], chi=2, patches=((0, 1),),
            solver="scipy-trust-krylov", n_steps=2, dtype="complex128", rdm_loss="scalar",
            contraction_opt="greedy", global_weight=0., density_weight=.7, observables=((z, 0.),),
            initial_guess="previous", record_iteration_terms=True,
        )
        plan = opt.plan_gate_batches(cost_scope="fit", batch_search="whole", include_contraction_terms=True)
        assert plan["batch_sizes"] == (2,)
        terms_plan = plan["batches"][0]["contraction_cost"]["terms"]
        assert any(term["term"] == "candidate_observable" for term in terms_plan)
        _, info = opt.run_plan(plan, return_info=True)
    batch = info["batches"][0]["fit"]
    seed, rejected, accepted = batch["iteration_terms"]
    assert [seed["iteration"], rejected["iteration"], accepted["iteration"]] == [0, 1, 2]
    assert seed["E_global"] == pytest.approx(np.sin(.4)**2)
    assert seed["E_mpo"] == pytest.approx(((1 - np.cos(.8))**2,))
    assert rejected["E_mpo"] == pytest.approx(seed["E_mpo"])
    for key in ("E_global", "E_RDM", "loss"):
        assert rejected[key] == pytest.approx(seed[key])
    assert seed["weighted_global"] == seed["weighted_mpo"] == 0.
    assert [rejected["loss"], accepted["loss"]] == pytest.approx(batch["history"])
    assert accepted["weighted_RDM"] == pytest.approx(.7 * accepted["E_RDM"])


@pytest.mark.parametrize("contraction_opt", ["greedy", "auto-hq"])
def test_plan_gate_batches_estimates_without_changing_the_replay(contraction_opt):
    state = qtn.MPS_computational_state("0010", dtype="complex128")
    queued = [("H", 0)]
    gates = [("H", 1), ("rzz", .24, 0, 3), ("H", 3)]
    opt = DmtOptimizer(state, queued, chi=4, mode="gate-exact", contraction_opt=contraction_opt)
    owned_state, owned_queue = opt.p, opt.gate_stream
    plan = opt.plan_gate_batches(gates, gate_batch_size=2, adjoint=True)
    assert [batch["gate_indices"] for batch in plan["batches"]] == [(2, 1), (0,)]
    assert plan["max_flops"] == max(batch["contraction_cost"]["flops"] for batch in plan["batches"])
    assert plan["peak_memory_bytes"] == max(batch["contraction_cost"]["peak_memory_bytes"]
                                           for batch in plan["batches"])
    assert plan["max_log10_flops"] == pytest.approx(np.log10(plan["max_flops"]))
    assert plan["log2_peak_memory_bytes"] == pytest.approx(np.log2(plan["peak_memory_bytes"]))
    for batch in plan["batches"]:
        cost = batch["contraction_cost"]
        assert cost["log10_flops"] == pytest.approx(np.log10(cost["flops"]))
        assert cost["log2_peak_memory_bytes"] == pytest.approx(np.log2(cost["peak_memory_bytes"]))
    assert opt.plan_gate_batches(gates, gate_batch_size=2, adjoint=True)["gate_batch_plan_reused"]
    assert opt.plan_gate_batches()["batches"][0]["gate_indices"] == (0,)
    empty = opt.plan_gate_batches([])
    assert empty["max_flops"] == empty["peak_memory_bytes"] == 0
    assert empty["max_log10_flops"] == empty["log2_peak_memory_bytes"] == -np.inf
    with pytest.raises(ValueError, match="exceeds the exact DMT contraction budget"):
        opt.plan_gate_batches(gate_batch_max_peak_bytes=1)
    assert opt.p is owned_state
    assert opt.gate_stream is owned_queue
    assert opt.mps_cumulative_fidelity == 1.
    assert opt.info is None


def test_budgeted_dmt_reorders_only_commuting_blocks_and_checks_the_budget():
    state = qtn.MPS_computational_state("0010", dtype="complex128")
    gates = [("rzz", .31, 0, 3), ("rzz", .2, 2, 3), ("rzz", .17, 0, 1),
             ("H", 0), ("rzz", .3, 1, 3), ("rzz", .15, 0, 1)]
    opt = BudgetedDmtOptimizer(state, gates, chi=4, center_site=1, contraction_opt="greedy")
    singles = opt.plan_gate_batches(gate_batch_size=1, gate_order="chain")
    limit = max(batch["contraction_cost"]["log10_flops"] for batch in singles["batches"]) + 1e-12
    plan = opt.plan_gate_batches(gate_batch_size=4, gate_batch_max_log10_flops=limit, gate_order="chain")
    assert plan["ordered_gate_indices"] == (2, 1, 0, 3, 5, 4)
    assert plan["center_site"] == 1 and plan["chi"] == 4
    assert 1 < len(plan["batches"]) <= len(gates)
    assert all(batch["contraction_cost"]["log10_flops"] <= limit for batch in plan["batches"])
    stream = opt.gate_stream
    initial = state.to_dense().ravel()
    ordered = tuple(stream[i] for i in plan["ordered_gate_indices"])
    np.testing.assert_allclose(_evolve_dense_qubits(initial, ordered, state.L),
                               _evolve_dense_qubits(initial, stream, state.L), atol=1e-14)

    step_plan = BudgetedDmtOptimizer.plan_step(
        state, 4, gates, max_log10_flops=limit, max_log2_peak_bytes=25, contraction_opt="greedy",
        gate_order="chain",
    )
    assert step_plan["max_log10_flops"] < limit
    assert step_plan["log2_peak_memory_bytes"] <= 25
    assert step_plan["ordered_gate_indices"] == plan["ordered_gate_indices"]
    assert step_plan["batch_sizes"] == tuple(map(len, step_plan["gate_batches"]))
    returned = tuple(gate for batch in step_plan["gate_batches"] for gate in batch)
    assert len(returned) == len(gates)
    np.testing.assert_allclose(_evolve_dense_qubits(initial, returned, state.L),
                               _evolve_dense_qubits(initial, stream, state.L), atol=1e-14)


def test_budgeted_dmt_checks_candidate_only_cost_before_layering_gates(monkeypatch):
    from pepsy.optimizers.dmt import _fit

    def unexpected_target(*_args, **_options):
        pytest.fail("An infeasible candidate-only cost should prevent gate target construction.")

    state = qtn.MPS_computational_state("000000", dtype="complex128")
    monkeypatch.setattr(_fit, "_layered_gate_target", unexpected_target)
    with pytest.raises(ValueError, match=r"Candidate-only work exceeds .*log10 .*log2"):
        BudgetedDmtOptimizer.plan_step(state, 4, [("rzz", .2, 0, 5)], max_log10_flops=0,
                                       max_log2_peak_bytes=25, contraction_opt="greedy")


def test_budgeted_dmt_grows_affordable_batches_past_the_initial_guess():
    state = qtn.MPS_computational_state("0010", dtype="complex128")
    gates = [("rzz", .17, i % 3, i % 3 + 1) for i in range(12)]
    plan = BudgetedDmtOptimizer.plan_step(state, 2, gates, contraction_opt="greedy")
    assert plan["batch_sizes"] == (12,)
    assert plan["max_log10_flops_limit"] == 8.5
    assert plan["max_log2_peak_bytes_limit"] == 25


def test_gate_scope_budget_replays_with_rdm_targets():
    state = qtn.MPS_rand_state(4, 2, seed=55, dtype="complex128")
    gates = [(np.diag(np.exp(-.15j * np.array([1, -1, -1, 1]))), (0, 3))]
    options = dict(patches=((0, 1), (2, 3)), rdm_loss="dense", n_steps=0,
                   contraction_opt="greedy", mps_cumulative_fidelity=None)
    fitter = BudgetedDmtOptimizer(state, gates, chi=2, **options)
    plan = fitter.plan_gate_batches(cost_scope="gates")
    assert plan["max_log10_flops_limit"] == 8.5
    assert plan["max_log2_peak_bytes_limit"] == 25
    _, planned = fitter.run_plan(plan, return_info=True)
    replay = BudgetedDmtOptimizer(state, gates, chi=2, **options)
    _, fitted = replay.run(gate_batch_max_log10_flops=8.5, gate_batch_cost_scope="gates", return_info=True)
    planned_batch, fitted_batch = planned["batches"][0], fitted["batches"][0]
    assert fitted_batch["contraction_cost"]["rdm_target_flops"] == 0
    assert fitted_batch["fit"]["rdm_cone_gate_counts"] == planned_batch["fit"]["rdm_cone_gate_counts"]
    np.testing.assert_allclose(replay.to_dense(), fitter.to_dense(), atol=1e-13)


def test_exact_mps_gate_plan_and_fit_use_scalar_rdms_by_default(monkeypatch):
    from pepsy.operators import CircuitLightCone

    state = qtn.MPS_rand_state(4, 2, seed=31, dtype="complex128")
    gates = [("rzz", .21, 0, 3), ("H", 1)]
    options = dict(chi=2, patches=((3, 0), (1, 2)), initial_guess="previous",
                   contraction_opt="greedy", solver="dmrg", n_steps=0)
    dense = BudgetedDmtOptimizer(state, gates, rdm_loss="dense", **options)
    _, dense_info = dense.run_plan(dense.plan_gate_batches(gate_order="input"), return_info=True)

    def unexpected_dense_target(*args, **kwargs):
        pytest.fail("The default exact fit should use closed replica networks.")

    monkeypatch.setattr(CircuitLightCone, "_from_prepared_gates", unexpected_dense_target)
    scalar = BudgetedDmtOptimizer(state, gates, **options)
    plan = scalar.plan_gate_batches(gate_order="input")
    assert plan["layout"]["scalar_rdms"]
    assert plan["batch_sizes"] == (2,)
    assert plan["batches"][0]["contraction_cost"]["rdm_forward_flops"] > 0
    _, info = scalar.run_plan(plan, return_info=True)
    fit = info["batches"][0]["fit"]
    assert fit["local_target_source"] == "layered_circuit"
    assert fit["density_error"] == pytest.approx(dense_info["batches"][0]["fit"]["density_error"], abs=2e-12)


@pytest.mark.parametrize("local_suffix", [False, True])
def test_commuting_diagonal_purity_uses_only_crossing_gates_and_matches_dense(local_suffix, monkeypatch):
    from collections import Counter

    from pepsy.fitting._density_objective import _simplify_gate_indices
    from pepsy.optimizers.dmt import _fit

    _simplify_gate_indices.cache_clear()

    def unexpected_simplification(*args, **kwargs):
        pytest.fail("The gate plan should merge known diagonal axes directly.")

    state = qtn.MPS_rand_state(4, 2, dtype="complex128", seed=72)
    phase = np.diag(np.exp(1j * np.array([0.24, 0.11, -0.32, 0.45])))
    gates = [("rzz", .29, 2, 0), (phase, (1, 0)), ("rzz", -.31, 2, 3), ("rzz", .45, 1, 3)]
    if local_suffix:
        gates += [("rx", .27, 0), ("rx", -.13, 1)]
    settings = dict(patches=((2, 0), (1, 3)), initial_guess="previous", n_steps=0, contraction_opt="greedy")
    scalar = BudgetedDmtOptimizer(state, gates, chi=2, rdm_loss="scalar", **settings)
    with monkeypatch.context() as planning:
        planning.setattr(qtn.TensorNetwork, "full_simplify_", unexpected_simplification)
        plan = scalar.plan_gate_batches(gate_order="input", include_contraction_terms=True)
    cost = plan["batches"][0]["contraction_cost"]
    assert cost["rdm_cone_gate_counts"] == ((4, 4) if local_suffix else (3, 3))
    assert cost["rdm_purity_cone_gate_counts"] == (2, 2)
    for term in cost["terms"]:
        if term["term"] in ("target_purity", "cross_trace", "global_overlap"):
            degrees = Counter(ix for tensor in term["inputs"] for ix in tensor)
            assert max(degrees.values()) > 2
    cold = _simplify_gate_indices.cache_info()
    assert cold.misses > 0
    other_state = qtn.MPS_rand_state(4, 2, dtype="complex128", seed=73)
    warm = BudgetedDmtOptimizer(other_state, gates, chi=2, rdm_loss="scalar", **settings)
    warm_plan = warm.plan_gate_batches(gate_order="input", include_contraction_terms=True)
    assert warm_plan["batches"] == plan["batches"]
    cached = _simplify_gate_indices.cache_info()
    assert cached.misses == cold.misses and cached.hits > cold.hits

    factored = []
    factor_gate = _fit._two_site_diagonal_factors

    def count_factors(gate):
        factored.append(gate)
        return factor_gate(gate)

    with monkeypatch.context() as replay:
        replay.setattr(_fit, "_two_site_diagonal_factors", count_factors)
        _, replayed = scalar.run_plan(json.loads(json.dumps(plan)), return_info=True)
    assert len(factored) == 4
    fit = replayed["batches"][0]["fit"]
    assert fit["rdm_purity_cone_gate_counts"] == (2, 2)
    assert fit["reused_planned_overlap_path"]
    dense = BudgetedDmtOptimizer(state, gates, chi=2, rdm_loss="dense", **settings)
    _, reference = dense.fit_step(state, gates=dense.gate_stream, gate_mode="gate-exact",
                                  gate_batching="whole", return_info=True)
    assert fit["density_error"] == pytest.approx(reference["density_error"], abs=2e-12)
    assert fit["fidelity"] == pytest.approx(reference["fidelity"], abs=2e-12)


def test_budgeted_dmt_saves_each_scalar_tree_without_contracting(monkeypatch, tmp_path):
    import cotengra as ctg

    state = qtn.MPS_computational_state("0010", dtype="complex128")
    gates = [("rzz", .21, 0, 3), ("H", 1)]
    options = dict(patches=((3, 0), (1, 2)), rdm_loss="scalar", contraction_opt="greedy")
    fitter = DmtOptimizer(state, gates, chi=2, **options)
    single_gate_limit = fitter.plan_gate_batches(gate_batch_size=1)["max_log10_flops"]
    assert fitter.plan_gate_batches(gate_batch_size=2)["max_log10_flops"] > single_gate_limit
    limits = dict(gate_batch_size=2, gate_batch_max_log10_flops=single_gate_limit, gate_batch_max_log2_peak_bytes=25)
    baseline = fitter.plan_gate_batches(**limits)

    def unexpected_contraction(*args, **kwargs):
        pytest.fail("Planning should inspect the tree without evaluating the network.")

    monkeypatch.setattr(qtn.TensorNetwork, "contract", unexpected_contraction)
    detailed = fitter.plan_gate_batches(**limits, include_contraction_terms=True)
    repeated = fitter.plan_gate_batches(**limits, include_contraction_terms=True)
    assert repeated["gate_batch_plan_reused"]
    assert detailed["ordered_gate_indices"] == baseline["ordered_gate_indices"]
    assert detailed["batch_sizes"] == baseline["batch_sizes"] == (1, 1)
    for batch, ordinary in zip(detailed["batches"], baseline["batches"], strict=True):
        cost = batch["contraction_cost"].copy()
        terms = cost.pop("terms")
        assert cost == ordinary["contraction_cost"]
        assert len(terms) == 9
        assert {term["patch"] for term in terms if "patch" in term} == {(3, 0), (1, 2)}
        assert sum(term["flops"] for term in terms) == cost["flops"]
        assert max(term["peak_memory_bytes"] for term in terms) == cost["peak_memory_bytes"]
        for term in terms:
            tree = ctg.ContractionTree.from_path(term["inputs"], (), term["size_dict"], path=term["path"])
            assert term["log10_flops"] == pytest.approx(log10(tree.total_flops(dtype="complex")))
            assert term["log2_peak_memory_bytes"] == pytest.approx(np.log2(tree.peak_size() * 16))

    path = tmp_path / "dmt-plan.json"
    BudgetedDmtOptimizer.plan_step(state, 2, gates, gate_batch_size=2, gate_order="input", cost_scope="fit",
                                   max_log10_flops=single_gate_limit, include_contraction_terms=True,
                                   plan_path=path, **options)
    stored = json.loads(path.read_text())
    assert len(stored["batches"][0]["contraction_cost"]["terms"]) == 9
    assert stored["batches"][0]["contraction_cost"]["terms"] == json.loads(json.dumps(
        detailed["batches"][0]["contraction_cost"]["terms"],
    ))


def test_budgeted_dmt_fills_the_gap_between_affordable_and_rejected_widths():
    from pepsy.optimizers.dmt._gate_budget import _budgeted_prefix

    def estimate(start, end):
        return dict(log10_flops=2, peak_memory_bytes=8 * (end - start))

    for hint in (4, 8):
        (end, cost), _ = _budgeted_prefix(estimate, 2, 12, hint, limits=(3, 56))
        assert end == 9 and cost["peak_memory_bytes"] == 56
    (end, cost), _ = _budgeted_prefix(estimate, 2, 12, 4, limits=(3, 56), grow=False)
    assert end == 6 and cost["peak_memory_bytes"] == 32


def test_exact_batch_search_checks_nonmonotone_costs_and_inclusive_limits():
    from pepsy.optimizers.dmt._gate_budget import _contraction_cost, _optimal_batch_schedule

    costs = {(0, 1): 128, (0, 2): 64, (1, 2): 64, (1, 3): 64, (2, 3): 64, (2, 4): 100, (3, 4): 64}

    def estimate(start, end):
        return _contraction_cost((0, 0), (costs[start, end], 32))

    plan = _optimal_batch_schedule(estimate, 4, 2, limits=(2., 32))
    assert [(start, end) for start, end, _ in plan] == [(0, 2), (2, 4)]
    assert plan[-1][2]["log10_flops"] == 2.


@pytest.mark.parametrize("batch_search", ["fast", "exact"])
def test_no_feasible_dmt_batch_reports_both_limits_and_the_blocking_cost(batch_search):
    state = qtn.MPS_computational_state("000000", dtype="complex128")
    with pytest.raises(ValueError) as problem:
        BudgetedDmtOptimizer.plan_step(
            state, 4, [("rzz", .2, 0, 5)], max_log10_flops=8, max_log2_peak_bytes=0,
            contraction_opt="greedy", batch_search=batch_search,
        )
    message = str(problem.value)
    assert f"The {batch_search} search found no feasible DMT gate batching at chi=4" in message
    assert "log10 FLOPs <= 8 and log2 peak tensor bytes <= 0" in message
    assert "Candidate-only work" in message and "log2 peak tensor bytes" in message


@pytest.mark.parametrize("batch_search", ["fast", "exact"])
def test_no_feasible_dmt_partition_identifies_the_single_gate_estimate(batch_search):
    state = qtn.MPS_rand_state(6, 4, seed=5, dtype="complex128")
    gates = [("rzz", .2, 0, 5)]
    options = dict(contraction_opt="greedy", gate_order="input", batch_search=batch_search)
    plan = BudgetedDmtOptimizer.plan_step(state, 4, gates, max_log10_flops=10, **options)
    cost = plan["batches"][0]["contraction_cost"]
    limit = np.log10((cost["candidate_norm_flops"] + cost["flops"]) / 2)
    with pytest.raises(ValueError, match=r"[Ss]ingle-gate estimate") as problem:
        BudgetedDmtOptimizer.plan_step(state, 4, gates, max_log10_flops=limit, max_log2_peak_bytes=30, **options)
    assert "ordered offset 0" in str(problem.value)
    assert "log2 peak tensor bytes <= 30" in str(problem.value)


def test_exact_step_reports_lower_flops_for_a_fixed_batch_count():
    rng = np.random.default_rng(9221)
    gates = []
    for i in range(7):
        support = tuple(map(int, rng.choice(6, size=2, replace=False)))
        angle = rng.uniform(.02, .9)
        if i == 3:
            random = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
            gate = np.linalg.qr(random)[0]
        else:
            gate = np.diag(np.exp(-.5j * angle * np.array([1, -1, -1, 1])))
        gates.append((gate, support))
    state = qtn.MPS_rand_state(6, 2, seed=21, dtype="complex128")
    fitter = BudgetedDmtOptimizer(state, gates, chi=2, contraction_opt="greedy")
    improvements = []
    for limit in (3.5, 3.55, 3.6, 3.65, 3.7, 3.75):
        options = dict(gate_order="input", gate_batch_max_log10_flops=limit, gate_batch_max_peak_bytes=5888,
                       cost_scope="gates")
        fast = fitter.plan_gate_batches(**options)
        exact = fitter.plan_gate_batches(batch_search="exact", **options)
        assert (len(exact["batches"]), exact["total_flops"]) <= (len(fast["batches"]), fast["total_flops"])
        if len(exact["batches"]) == len(fast["batches"]):
            improvements.append(exact["total_flops"] < fast["total_flops"])
    assert any(improvements)


def test_automatic_order_search_reuses_all_screened_and_configured_plans():
    import cotengra as ctg

    state = qtn.MPS_computational_state("0" * 9, dtype="complex128")
    gates = [("rzz", .2, a, b) for a, b in [(2, 8), (4, 5), (0, 8), (0, 1), (3, 4)]]
    fitter = BudgetedDmtOptimizer(state, gates, chi=2, mapper=OneDMap(3, 3, mode="row-major"),
                                  ell=2, periodic=True, contraction_opt=ctg.GreedyOptimizer())
    options = dict(order_search="fast", cost_scope="gates", gate_batch_max_log10_flops=12)
    plan = fitter.plan_gate_batches(**options)
    assert sum(entry["stage"] == "screening" for entry in plan["order_estimates"]) == 4
    warm = fitter.plan_gate_batches(**options)
    assert warm["gate_batch_plan_reused"]
    assert warm["batches"] == plan["batches"]


def test_dmt_step_compares_orders_using_gate_costs_and_can_include_the_rdm_fit():
    state = qtn.MPS_computational_state("000000", dtype="complex128")
    gates = [("rzz", .2, 1, 5), ("rzz", .2, 3, 4), ("rzz", .2, 0, 5), ("H", 1)]
    options = dict(max_log10_flops=12, max_log2_peak_bytes=25, contraction_opt="greedy", gate_batch_size=2)
    plan = BudgetedDmtOptimizer.plan_step(state, 4, gates, **options)
    assert plan["cost_scope"] == "gates"
    assert {entry["gate_order"] for entry in plan["order_estimates"]} == {"input", "chain", "sweep"}
    assert (len(plan["batches"]), plan["total_flops"]) == min(
        (len(entry["batch_sizes"]), entry["total_flops"]) for entry in plan["order_estimates"]
    )
    assert plan["ordered_gate_indices"][-1] == 3
    assert all(batch["contraction_cost"]["rdm_target_flops"] == 0 for batch in plan["batches"])
    fit_report = BudgetedDmtOptimizer.plan_step(state, 4, gates, cost_scope="fit", **options)
    assert all(batch["contraction_cost"]["rdm_target_flops"] > 0 for batch in fit_report["batches"])

    screened = BudgetedDmtOptimizer.plan_step(state, 4, gates, order_search="fast", **options)
    order_reports = screened["order_estimates"]
    assert any(entry["stage"] == "screening" for entry in order_reports)
    checked = [entry for entry in order_reports if entry["stage"] == "configured" and entry["feasible"]]
    assert len(checked) == 1 and checked[0]["total_flops"] == screened["total_flops"]
    assert screened["max_log10_flops"] < 12 and screened["log2_peak_memory_bytes"] <= 25


def test_budgeted_dmt_prefers_fewer_feasible_batches_to_lower_total_flops(monkeypatch):
    from pepsy.optimizers.dmt import _gate_budget

    def estimate(_fitter, _state, ordered, *_args, **_kwargs):
        if ordered[0][1] == (0, 4):
            return tuple((i, i + 1, _gate_budget._contraction_cost((0, 0), (64, 16))) for i in range(3)), False
        return ((0, 2, _gate_budget._contraction_cost((0, 0), (512, 16))),
                (2, 3, _gate_budget._contraction_cost((0, 0), (64, 16)))), False

    monkeypatch.setattr(_gate_budget, "plan_exact_gate_batches", estimate)
    state = qtn.MPS_computational_state("00000", dtype="complex128")
    gates = [("rzz", .19, 0, 4), ("rzz", .2, 1, 2), ("rzz", .2, 2, 4)]
    plan = BudgetedDmtOptimizer.plan_step(state, 2, gates, max_log10_flops=3, contraction_opt="greedy")
    assert plan["gate_order"] == "chain"
    assert plan["batch_sizes"] == (2, 1)
    assert plan["total_flops"] > min(entry["total_flops"] for entry in plan["order_estimates"])


def test_saved_step_paths_and_jax_evaluators_are_reused_for_the_schedule(tmp_path, monkeypatch):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    from pepsy.solvers import gradient

    builds = []
    get_evaluators = gradient._jax_host_evaluators

    def count_evaluators(*args):
        builds.append(args[0])
        return get_evaluators(*args)

    def unexpected_global_cache(*_args):
        pytest.fail("DMT's compiled evaluations should be retained by the layout cache.")

    monkeypatch.setattr(gradient, "_jax_host_evaluators", count_evaluators)
    monkeypatch.setattr(gradient, "_cached_jax_host_evaluators", unexpected_global_cache)
    state = qtn.MPS_rand_state(6, 2, seed=12, dtype="complex64")
    gates = [("rzz", .2, a, b) for a, b in [(0, 1), (0, 2), (0, 3), (0, 4), (1, 2)]]
    options = dict(patching=dict(lattice_shape=(2, 3), region_size=2, patch_shape=(2, 2)), rdm_loss="scalar",
                   solver="scipy-L-BFGS-B", n_steps=1, initial_guess="previous", contraction_opt="greedy",
                   dtype="complex64")
    plan_path = tmp_path / "plan.json"
    plan = BudgetedDmtOptimizer.plan_step(
        state, 2, gates, gate_batch_size=1, max_log10_flops=8, max_log2_peak_bytes=25,
        gate_order="input", cost_scope="fit", plan_path=plan_path, **options,
    )
    stored = json.loads(plan_path.read_text())
    assert stored["batch_sizes"] == [1] * len(gates)
    assert stored["max_log10_flops"] == plan["max_log10_flops"]
    assert stored["log2_peak_memory_bytes"] == plan["log2_peak_memory_bytes"]

    device = jax.devices("cpu")[0]
    state.apply_to_arrays(lambda array: jax.device_put(jnp.asarray(array), device))
    fitter = BudgetedDmtOptimizer(state, tuple(g for batch in plan["gate_batches"] for g in batch), chi=2, **options)
    first_losses = []
    for period in range(2):
        _, fitted = fitter.run_plan(stored, return_info=True)
        for i, batch in enumerate(fitted["batches"]):
            info, cost = batch["fit"], batch["contraction_cost"]
            assert info["reused_planned_overlap_path"]
            assert info["local_target_source"] == "layered_circuit"
            assert info["rdm_cone_gate_counts"] == tuple(cost["rdm_cone_gate_counts"])
            assert info["reused_loss_layout"] is bool(period)
            assert info["reused_target_layout"] is bool(period)
            if period == 0:
                first_losses.append(info["initial_loss"])
            else:
                assert info["initial_loss"] != pytest.approx(first_losses[i], abs=1e-7)
    assert len(builds) == len(gates)


@pytest.mark.parametrize("optlib", ["cmaes", "optuna"])
def test_budgeted_dmt_persists_the_best_scalar_paths(optlib, tmp_path, monkeypatch):
    import cotengra as ctg

    pytest.importorskip(optlib)
    trials = 16
    optimizer_options = dict(directory=str(tmp_path / "contractions"), optlib=optlib, parallel=False,
                             minimize="combo-64", max_time=None, max_repeats=trials, hash_method="b", progbar=False)
    optimizer = ctg.ReusableHyperOptimizer(**optimizer_options)
    search = optimizer.search
    searched_paths = []

    def check_search(inputs, output, size_dict):
        previous = optimizer.last_opt
        tree = search(inputs, output, size_dict)
        if optimizer.last_opt is not previous:
            scores = optimizer.last_opt.scores
            assert len(scores) == trials
            assert tree.get_score("combo-64") == pytest.approx(min(scores))
            searched_paths.append(tree.get_path())
        return tree

    def unexpected_contraction(*args, **kwargs):
        pytest.fail("The budget search should use closed-network trees without evaluating them.")

    monkeypatch.setattr(optimizer, "search", check_search)
    state = qtn.MPS_rand_state(4, 2, seed=12, dtype="complex128")
    gates = [("rzz", .17, 0, 2), ("rzz", .2, 1, 3)]
    options = dict(gate_order="input", max_log10_flops=8, max_log2_peak_bytes=25, cost_scope="fit",
                   rdm_loss="scalar", patches=((2, 0),), include_contraction_terms=True)
    with monkeypatch.context() as planning:
        planning.setattr(qtn.TensorNetwork, "contract", unexpected_contraction)
        plan = BudgetedDmtOptimizer.plan_step(state, 2, gates, contraction_opt=optimizer, **options)
        cached = ctg.ReusableHyperOptimizer(cache_only=True, **optimizer_options)
        cached_plan = BudgetedDmtOptimizer.plan_step(state, 2, gates, contraction_opt=cached, **options)
    assert plan["batch_sizes"] == cached_plan["batch_sizes"] == (2,)
    cost = plan["batches"][0]["contraction_cost"]
    assert cost["overlap_path"] == "configured"
    assert cost == cached_plan["batches"][0]["contraction_cost"]
    terms = {term["term"]: term for term in cost["terms"]}
    assert set(terms) == {"candidate_norm", "target_norm", "global_overlap", "candidate_purity",
                          "target_purity", "cross_trace"}
    for term in (terms["global_overlap"], terms["target_purity"], terms["cross_trace"]):
        assert term["path"] in searched_paths
        assert term["log10_flops"] > 0
        assert term["log2_peak_memory_bytes"] > 0

    fitter = BudgetedDmtOptimizer(state, chi=2, n_steps=0, contraction_opt="greedy")
    _, info = fitter.fit_step(state, gates=plan["gate_batches"][0], gate_mode="gate-exact",
                              gate_batching="whole", return_info=True,
                              overlap_contraction=cost["overlap_contraction"])
    assert info["reused_planned_overlap_path"]
    _, info = fitter.fit_step(state, gates=plan["gate_batches"][0][:1], gate_mode="gate-exact",
                              gate_batching="whole", return_info=True,
                              overlap_contraction=cost["overlap_contraction"])
    assert not info["reused_planned_overlap_path"]


def test_mapped_budgeted_plan_replays_from_json_and_rejects_a_changed_queue(tmp_path):
    mapper = OneDMap(2, 3, mode="snake")
    state = qtn.MPS_rand_state(6, 2, seed=4, dtype="complex128")
    zz = np.array([1, -1, -1, 1])
    gates = [(np.diag(np.exp(-.15j * zz)), ((0, 0), (0, 2))),
             (np.diag(np.exp(-.1j * zz)), ((0, 1), (1, 1))),
             (np.array([[1, 1], [1, -1]]) / np.sqrt(2), ((0, 1),))]
    options = dict(mapper=mapper, ell=2, periodic=True, patching=dict(patch_shape=(2, 2)), center_site=2,
                   contraction_opt="greedy", n_steps=0, initial_guess="previous")
    path = tmp_path / "plan.json"
    plan = BudgetedDmtOptimizer.plan_step(state, 2, gates, max_log10_flops=12, max_log2_peak_bytes=27,
                                          gate_batch_size=2, cost_scope="fit", plan_path=path, **options)
    stored = json.loads(path.read_text())
    assert stored["center_site"] == 2
    layout = stored["layout"]
    assert layout["periodic"] and layout["region_size"] == 2
    assert layout["rdm_patch_count"] == 3 and layout["lattice_shape"] == [2, 3]
    assert stored["max_log10_flops_limit"] == 12 and stored["max_log2_peak_bytes_limit"] == 27
    for batch in stored["batches"]:
        cost = batch["contraction_cost"]
        assert all(set(cone) <= set(batch["gate_indices"]) for cone in cost["rdm_cone_gate_indices"])
        assert list(map(len, cost["rdm_cone_gate_indices"])) == cost["rdm_cone_gate_counts"]

    fitter = BudgetedDmtOptimizer(state, gates, chi=2, **options)
    result, info = fitter.run_plan(stored, return_info=True)
    assert info["gate_indices"] == plan["ordered_gate_indices"]
    assert result is fitter.p
    assert all(batch["fit"]["reused_planned_overlap_path"] for batch in info["batches"])
    _assert_canonical_center(result, center=2)

    fitter.set_gates(gates[::-1])
    with pytest.raises(ValueError, match="same queued gate stream"):
        fitter.run_plan(stored)
    assert fitter.p is result


def test_replay_rejects_a_plan_estimated_at_lower_inferred_precision():
    low = qtn.MPS_computational_state("0010", dtype="complex64")
    high = qtn.MPS_computational_state("0010", dtype="complex128")
    gate = np.diag(np.exp(-.1j * np.array([1, -1, -1, 1])))
    gates = [(gate, (0, 3))]
    options = dict(contraction_opt="greedy", dtype=None, n_steps=0)
    plan = BudgetedDmtOptimizer.plan_step(low, 2, gates, max_log10_flops=8, **options)
    fitter = BudgetedDmtOptimizer(high, gates, chi=2, **options)
    with pytest.raises(ValueError, match="precision"):
        fitter.run_plan(plan)


def test_gate_only_plan_accounts_for_overlap_precision_from_an_observable():
    state = qtn.MPS_rand_state(6, 2, seed=83, dtype="complex64")
    gates = [("rzz", .19, 0, 5)]
    options = dict(contraction_opt="greedy", dtype=None, solver="dmrg", n_steps=0,
                   initial_guess="previous", patches=())
    fitter = BudgetedDmtOptimizer(
        state, gates, chi=2, observables=((qtn.MPO_identity(6, dtype="complex128"), .5, 1.),), **options,
    )
    lower = BudgetedDmtOptimizer(state, gates, chi=2, **options).plan_gate_batches(cost_scope="gates")
    plan = fitter.plan_gate_batches(cost_scope="gates")
    assert lower["layout"]["working_dtype"] == "complex64"
    assert plan["layout"]["working_dtype"] == "complex128"
    assert plan["log2_peak_memory_bytes"] == lower["log2_peak_memory_bytes"] + 1
    with pytest.raises(ValueError, match="log2 peak tensor bytes"):
        fitter.plan_gate_batches(cost_scope="gates", gate_batch_max_log2_peak_bytes=10.5)
    with pytest.raises(ValueError, match="precision"):
        fitter.run_plan(lower)
    for _ in range(2):
        result, info = fitter.run_plan(plan, return_info=True)
        assert result[0].data.dtype == np.complex128
        assert info["batches"][0]["fit"]["reused_planned_overlap_path"]


def test_density_mpo_replay_uses_the_planned_chain_norm(monkeypatch):
    from pepsy.fitting import _density_objective
    from pepsy.optimizers.dmt._gate_budget import _scalar_tree_cost

    state = qtn.MPO_identity(6, dtype="complex128") / 64
    opt = BudgetedDmtOptimizer(state, [("X", 0)], chi=3, solver="dmrg", n_steps=0,
                              initial_guess="previous", patches=(), contraction_opt="greedy")
    plan = opt.plan_gate_batches(cost_scope="gates", gate_batch_max_log10_flops=4.2,
                                 gate_batch_max_log2_peak_bytes=13)
    estimate = plan["batches"][0]["contraction_cost"]
    norms = []
    chain_norm = _density_objective._chain_norm_network

    def checked_norm(candidate, *, scale=None):
        network, path = chain_norm(candidate, scale=scale)
        if scale is not None:
            norms.append(_scalar_tree_cost(network, path)[0])
        return network, path

    monkeypatch.setattr(_density_objective, "_chain_norm_network", checked_norm)
    opt.run_plan(plan)
    assert norms
    assert all(work == estimate["candidate_norm_flops"] and peak <= estimate["peak_memory_bytes"]
               for work, peak in norms)


def test_gate_planner_costs_the_open_chain_norm_without_hyper_search():
    import cotengra as ctg

    from pepsy.fitting._density_objective import _chain_norm_network
    from pepsy.optimizers.dmt._fit import _set_fixed_bonds

    class CheckLayeredSearch(ctg.GreedyOptimizer):
        def search(self, inputs, output, size_dict, **kwargs):
            assert len(inputs) != 2 * state.L
            return super().search(inputs, output, size_dict, **kwargs)

    state = qtn.MPS_rand_state(6, 4, seed=4, dtype="complex128")
    fixed, _ = _set_fixed_bonds(state.copy(), 4)
    network, path = _chain_norm_network(fixed)
    dense = state.to_dense().ravel()
    assert network.contract(all, optimize=path) == pytest.approx(np.vdot(dense, dense))
    norm_flops = 4 * network.contraction_tree(optimize=path).total_flops()

    plan = BudgetedDmtOptimizer.plan_step(
        state, 4, [("rzz", .19, 0, 5)], max_log10_flops=8, contraction_opt=CheckLayeredSearch(),
    )
    cost = plan["batches"][0]["contraction_cost"]
    assert cost["candidate_norm_flops"] == norm_flops


def test_overlap_budget_scores_feasible_trees_before_the_combo_score():
    from pepsy.optimizers.dmt._overlap_budget import _OverlapObjective

    class TreeStats:
        def __init__(self, flops, write, peak):
            self.flops, self.write, self.peak = flops, write, peak

        def contract_stats(self):
            return dict(flops=self.flops, write=self.write, size=self.peak)

        def peak_size(self):
            return self.peak

    objective = _OverlapObjective(fixed_flops=50, limits=(log10(250), 96), flop_factor=4, itemsize=16)
    feasible = objective(dict(tree=TreeStats(50, 20, 6)))
    better = objective(dict(tree=TreeStats(40, 20, 6)))
    over_memory = objective(dict(tree=TreeStats(10, 1, 7)))
    over_work = objective(dict(tree=TreeStats(51, 1, 1)))
    assert better < feasible < min(over_memory, over_work)


@pytest.mark.parametrize("cost_scope", ["gates", "fit"])
@pytest.mark.parametrize("optlib", ["cmaes", "optuna"])
def test_budget_search_recovers_a_cached_overlap_and_replays_its_path(cost_scope, optlib):
    import cotengra as ctg

    from pepsy.fitting._density_objective import _chain_norm_network, _closed_scalar_network
    from pepsy.optimizers.dmt._fit import _layered_gate_target, _set_fixed_bonds
    from pepsy.optimizers.dmt._gate_budget import _scalar_tree_cost, _tree_cost

    pytest.importorskip(optlib)
    state = qtn.MPS_rand_state(12, 8, seed=81, dtype="complex128")
    gates = [("rzz", .17, 0, 7), ("rzz", .2, 6, 11), ("rzz", .17, 1, 8)]
    optimizer = ctg.ReusableHyperOptimizer(
        minimize="combo-64", max_time=None, max_repeats=8, parallel=False, optlib=optlib,
        hash_method="b", progbar=False, slicing_opts=None, reconf_opts=None, slicing_reconf_opts=None,
    )
    fit_options = dict(n_steps=0, initial_guess="previous", patches=((0, 1), (4, 6)) if cost_scope == "fit" else ())
    fitter = BudgetedDmtOptimizer(state, gates, chi=8, contraction_opt=optimizer, budget_path_optlib=optlib,
                                  budget_path_trials=32, **fit_options)
    fixed, _ = _set_fixed_bonds(fitter.p.copy(), fitter.chi)
    prepared = fitter._prepare_gate_batch_stream(fixed, fitter.gate_stream, adjoint=False)
    target = _layered_gate_target(fixed, prepared, np.asarray)
    overlap = _closed_scalar_network(target.make_overlap(fixed, layer_tags=None))
    bad_path = ((0, 1),) * (overlap.num_tensors - 1)
    bad_tree = overlap.contraction_tree(optimize=bad_path, output_inds=())
    optimizer.update_from_tree(bad_tree)
    bad_cost = _tree_cost(overlap, bad_tree)
    reference, _ = _scalar_tree_cost(overlap, "greedy")
    norm, norm_path = _chain_norm_network(fixed)
    base, _ = _scalar_tree_cost(norm, norm_path)
    fixed_work, fixed_peak = base
    if cost_scope == "fit":
        baseline = fitter.plan_gate_batches(gate_batch_size=3, gate_order="input", cost_scope="fit",
                                            gate_batch_max_log10_flops=None, gate_batch_max_log2_peak_bytes=None,
                                            include_contraction_terms=True)
        baseline = baseline["batches"][0]["contraction_cost"]
        assert baseline["rdm_target_flops"] > 0
        fixed_work = baseline["flops"] - bad_cost[0]
        fixed_peak = max(term["peak_memory_bytes"] for term in baseline["terms"] if term["term"] != "global_overlap")
    assert bad_cost[0] > reference[0]
    overlap_allowance = min(2 * reference[0], (bad_cost[0] + reference[0]) / 2)
    limits = dict(cost_scope=cost_scope, gate_order="input", include_contraction_terms=True,
                  gate_batch_max_log10_flops=log10(fixed_work + overlap_allowance),
                  gate_batch_max_peak_bytes=max(fixed_peak, 2 * reference[1]))
    plan = fitter.plan_gate_batches(**limits)
    assert plan["batch_sizes"] == (3,)
    cost = plan["batches"][0]["contraction_cost"]
    assert cost["overlap_path"] == "budget-search"
    search, = cost["overlap_path_search"]
    assert search["feasible"] and 0 < search["valid_trials"] <= search["trials"] <= 32
    assert search["optimizer"] == optlib and search["trials"] == 32
    assert tuple((trial["objective"], trial["trials"]) for trial in search["objectives"]) == (
        ("flops", 16), ("peak", 16),
    )
    assert cost["log10_flops"] <= limits["gate_batch_max_log10_flops"]
    assert cost["peak_memory_bytes"] <= limits["gate_batch_max_peak_bytes"]
    replay_cost, _ = _scalar_tree_cost(overlap, cost["overlap_contraction"]["path"])
    assert replay_cost[0] == cost["overlap_flops"]
    assert replay_cost[1] <= cost["peak_memory_bytes"]
    global_term, = (term for term in cost["terms"] if term["term"] == "global_overlap")
    assert global_term["path"] == cost["overlap_contraction"]["path"]
    assert global_term["log10_flops"] == pytest.approx(log10(replay_cost[0]))
    assert global_term["log2_peak_memory_bytes"] == pytest.approx(np.log2(replay_cost[1]))
    assert _scalar_tree_cost(overlap, optimizer)[0] == bad_cost

    # Change the schedule cache key while keeping the same overlap and budgets.
    warm = fitter.plan_gate_batches(gate_batch_size=3, **limits)
    repeated = warm["batches"][0]["contraction_cost"]
    assert repeated["overlap_path_search"][0]["cached"]
    assert repeated["overlap_contraction"] == cost["overlap_contraction"]

    saved = json.loads(json.dumps(plan))
    fresh = BudgetedDmtOptimizer(state, gates, chi=8, contraction_opt="greedy", **fit_options)
    _, info = fresh.run_plan(saved, return_info=True)
    assert info["batches"][0]["fit"]["reused_planned_overlap_path"]


def test_budgeted_cmaes_failure_reports_the_number_of_trials():
    import cotengra as ctg

    pytest.importorskip("cmaes")
    state = qtn.MPS_rand_state(6, 4, seed=5, dtype="complex128")
    gates = [("rzz", .2, 0, 5)]
    optimizer = ctg.ReusableHyperOptimizer(
        optlib="cmaes", max_repeats=1, parallel=False, reconf_opts=None,
    )
    options = dict(contraction_opt=optimizer, gate_order="input", budget_path_trials=4)
    plan = BudgetedDmtOptimizer.plan_step(state, 4, gates, max_log10_flops=10, **options)
    cost = plan["batches"][0]["contraction_cost"]
    limit = log10(cost["candidate_norm_flops"] + 1)
    with pytest.raises(ValueError, match=r"evaluated [1-4] trials \([1-4] valid\).*found no feasible path"):
        BudgetedDmtOptimizer.plan_step(state, 4, gates, max_log10_flops=limit, **options)


def test_lattice_gate_order_reuses_topology_at_different_bond_caps():
    from pepsy.optimizers.dmt._gate_budget import _compiled_gate_order

    mapper = OneDMap(4, 4, mode="row-major")
    _, sites = mapper.build()
    first = sites[0, 0]
    along, across = sorted((sites[1, 0], sites[0, 1]), key=lambda site: abs(site - first))
    gates = [("rzz", .2, first, sites[3, 0]), ("rzz", .2, first, across), ("rzz", .2, first, along),
             ("H", first), ("rzz", .2, first, sites[0, 3])]
    state = qtn.MPS_computational_state("0" * 16, dtype="complex128")
    options = dict(gate_order="lattice", gate_batch_size=2, max_log10_flops=12, max_log2_peak_bytes=25,
                   mapper=mapper, patching=dict(region_size=3, patch_shape=(3, 3), periodic=True),
                   contraction_opt="greedy")
    first_plan = BudgetedDmtOptimizer.plan_step(state, 2, gates, **options)
    before = _compiled_gate_order.cache_info().hits
    second_plan = BudgetedDmtOptimizer.plan_step(state, 4, gates, **options)
    assert _compiled_gate_order.cache_info().hits > before
    assert first_plan["ordered_gate_indices"] == second_plan["ordered_gate_indices"] == (2, 1, 0, 3, 4)
    assert first_plan["total_flops"] != second_plan["total_flops"]
    assert first_plan["patching"]["patch_count"] == 16
    for batch in second_plan["batches"]:
        counts = batch["contraction_cost"]["rdm_cone_gate_counts"]
        assert len(counts) == 16
        assert 1 <= batch["contraction_cost"]["distinct_rdm_cones"] <= 16
        assert max(counts) <= len(batch["gate_indices"])


@pytest.mark.parametrize("rdm_loss", ["dense", "scalar"])
@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_budgeted_dmt_plans_density_mpo_batches(rdm_loss, backend):
    density = qtn.MPO_identity(4, dtype="complex128") / 16
    dense = density.to_dense()
    if backend == "torch":
        torch = pytest.importorskip("torch")
        density.apply_to_arrays(torch.as_tensor)
    opt = BudgetedDmtOptimizer(density, [("rzz", .31, 0, 3), ("H", 1)], chi=3,
                               rdm_loss=rdm_loss, contraction_opt="greedy", n_steps=0,
                               initial_guess="previous", mps_cumulative_fidelity=None)
    plan = opt.plan_gate_batches()
    assert plan["ordered_gate_indices"] == (0, 1)
    assert plan["batches"][0]["contraction_cost"]["rdm_target_flops"] > 0
    assert plan["peak_memory_bytes"] > 0
    _, info = opt.fit_step(density, gates=opt.gate_stream, gate_mode="gate-exact", gate_batching="whole",
                           overlap_contraction=plan["batches"][0]["contraction_cost"]["overlap_contraction"],
                           return_info=True)
    assert info["reused_planned_overlap_path"]
    np.testing.assert_allclose(opt.to_dense(), dense)
    result, info = opt.run(gate_batch_size=2, gate_batch_max_peak_bytes=plan["peak_memory_bytes"],
                           return_info=True)
    assert len(info["batches"]) == 1
    np.testing.assert_allclose(result.to_dense(), dense, atol=1e-13)


@pytest.mark.parametrize("adjoint, limit_key, cost_key", [
    (False, "gate_batch_max_log10_flops", "log10_flops"),
    (True, "gate_batch_max_peak_bytes", "peak_memory_bytes"),
    (True, "gate_batch_max_log2_peak_bytes", "log2_peak_memory_bytes"),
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
            cost = batch["contraction_cost"]
            assert cost[cost_key] <= limit
            assert cost["log2_peak_memory_bytes"] == pytest.approx(np.log2(cost["peak_memory_bytes"]))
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
    for readout in ("auto", "dense"):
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
