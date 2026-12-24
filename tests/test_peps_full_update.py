"""Reduced ALS updates against explicit small-state and positive-metric references."""

import numpy as np
import pytest
import quimb.tensor as qtn

from pepsy.optimizers.peps import PepsOptimizer
from pepsy.optimizers.peps._full_update import ReducedPair
from pepsy.tensors.contractions import build_optimizer


def fixture(dtype='complex128', shape=(2, 2), bond=2):
    torch = pytest.importorskip('torch')
    state = qtn.PEPS.rand(*shape, bond_dim=bond, dtype=dtype, seed=24)
    state.apply_to_arrays(lambda x: torch.tensor(x))
    state /= state.norm()
    gate = torch.diag(torch.exp(torch.tensor([-.21j, .21j, .21j, -.21j], dtype=getattr(torch, dtype))))
    policy = build_optimizer(max_repeats=1, parallel=False)
    return state, gate, policy


@pytest.mark.parametrize('controls,expected', [({}, 20), ({'max_iterations': 7}, 7)])
def test_full_update_pair_iteration_default_and_override(controls, expected):
    state, gate, _ = fixture()
    opt = PepsOptimizer(state, [(gate, ((0, 0), (0, 1)))], chi=2,
                        mode='full-update', full_update_kwargs=controls)
    assert opt.full_update_kwargs['max_iterations'] == expected


@pytest.mark.parametrize('constructor_order,run_order,expected', [
    (None, None, 'smart'), ('input', None, 'input'), (None, 'column', 'column'),
])
def test_full_update_smart_default_and_explicit_gate_order(constructor_order, run_order, expected):
    state, gate, _ = fixture()
    opt = PepsOptimizer(state, [(gate, ((0, 0), (0, 1)))], chi=2,
                        mode='full-update', gate_order=constructor_order,
                        fit_mode='direct', boundary_chi=8, normalize_initial=False,
                        contraction_opt='greedy', full_update_kwargs={'max_iterations': 2})
    opt.run(gate_order=run_order, normalize_final=False)
    assert opt.last_gate_order['policy'] == expected


@pytest.mark.parametrize('fit_mode', ['direct', 'zipup', 'dmrg', 'dmrg2'])
def test_boundary_default_preserves_separate_layers_or_joint_fit(monkeypatch, fit_mode):
    from pepsy.boundary import CompBdy
    state, gate, _ = fixture(shape=(3, 3))
    seen = []
    direct = fit_mode in ('direct', 'zipup')
    fit_contraction_opt = 'auto-hq' if fit_mode == 'dmrg' else None
    method = '_compress_direct_target' if direct else '_run_fit_solver'
    original = getattr(CompBdy, method)
    expected_arrays = []
    prepare = CompBdy._build_fit_initial_guess

    def track_target(comp, tn, *args, **kwargs):
        assert 'BRA' in tn.tags and 'KET' in tn.tags
        assert not any('BRA' in t.tags and 'KET' in t.tags for t in tn)
        expected_arrays[:] = [id(t.data) for t in tn]
        return prepare(comp, tn, *args, **kwargs)

    def tracked(comp, target, *args, **kwargs):
        if direct:
            layers = tuple(tag for tag in ('BRA', 'KET') if tag in target.tags)
            seen.append(layers)
            assert layers in (('BRA',), ('KET',))
        else:
            # FIT retags and reindexes the graph, preserving its layer arrays.
            assert [id(t.data) for t in target.tn] == expected_arrays
            assert target.tn.num_tensors >= 2 * target.L
            assert comp.contraction_opt == 'greedy'
            assert target.contraction_opt == (fit_contraction_opt or 'greedy')
            seen.append(('BRA', 'KET'))
        return original(comp, target, *args, **kwargs)

    monkeypatch.setattr(CompBdy, method, tracked)
    if not direct:
        monkeypatch.setattr(CompBdy, '_build_fit_initial_guess', track_target)
    opt = PepsOptimizer(state, [(gate, ((1, 0), (1, 1)))], chi=2,
                        mode='full-update', fit_mode=fit_mode, boundary_chi=16,
                        contraction_opt='greedy', normalize_initial=False,
                        boundary_kwargs={'cutoff': 0., 'n_iter': 2, 'fit_contraction_opt': fit_contraction_opt},
                        full_update_kwargs={'max_iterations': 2})
    out = opt.run(normalize_final=False, measure_infidelity=False,
                  measure_final_infidelity=False, accept_if_improved=False)
    assert seen
    if direct:
        assert seen == [('BRA',), ('KET',)] * (len(seen) // 2)
    assert out.max_bond() <= 2
    assert opt.get_step_records()[0]['optimizer_attempted']


@pytest.mark.parametrize('where', [((0, 0), (0, 1)), ((0, 1), (0, 0)), ((0, 1), (1, 1))])
@pytest.mark.parametrize('dtype', ['complex64', 'complex128'])
def test_reduction_preserves_exact_gate_and_als_preserves_outside_pair(where, dtype):
    state, gate, policy = fixture(dtype)
    pair = ReducedPair(state, gate, where, chi=2)
    guess, target = pair.initial_states()
    reference = state.gate(gate, where, contract='split', cutoff=0.)
    tol = 2e-5 if dtype == 'complex64' else 2e-11
    np.testing.assert_allclose(target.to_dense().numpy(), reference.to_dense().numpy(), rtol=tol, atol=tol)
    norm, _ = pair.environment(guess, chi=32, contraction_opt=policy,
                              boundary_kwargs={'fit_mode': 'direct', 'cutoff': 0., 'n_iter': 2})
    final, result = pair.optimize(norm, {'max_iterations': 20, 'rtol': 1e-8})
    assert result['success'] and np.isfinite(result['fidelity'])
    assert not result['environment_gauge_applied']
    assert all(b <= a for a, b in zip(result['loss_history'], result['loss_history'][1:]))
    assert final.max_bond() <= 2
    for site in state.gen_site_coos():
        if site not in where:
            assert final[site].data is state[site].data
    def fidelity(candidate):
        x, y = candidate.to_dense().numpy().ravel(), target.to_dense().numpy().ravel()
        return abs(np.vdot(x, y)) ** 2 / (np.vdot(x, x).real * np.vdot(y, y).real)
    assert fidelity(final) >= fidelity(guess) - tol
    assert result['fidelity'] == pytest.approx(fidelity(final), abs=tol)


def test_positive_projection_handles_indefinite_environment_and_singular_gauge():
    torch = pytest.importorskip('torch')
    state, gate, _ = fixture()
    pair = ReducedPair(state, gate, ((0, 0), (0, 1)), chi=2)
    n = pair.na * pair.nb
    norm = torch.eye(n, dtype=torch.complex128)
    norm[0, 0] = -.01
    norm[-1, -1] = 0
    norm[0, 1] = .01j
    out, result = pair.optimize(norm, {'max_iterations': 4, 'psd_project': True})
    assert result['psd_project']
    assert result['norm_negative_weight'] > 0
    assert result['norm_antihermitian_relative'] > 0
    assert bool(torch.isfinite(out.to_dense()).all())


def test_full_update_driver_checks_chi_and_normalizes_output():
    state, gate, policy = fixture(bond=1)
    opt = PepsOptimizer(state, [(gate, ((0, 0), (0, 1))), (gate, ((0, 1), (1, 1)))],
                        chi=2, mode='full-update', contraction_opt=policy,
                        boundary_kwargs={'fit_mode': 'direct', 'cutoff': 0., 'n_iter': 2},
                        boundary_convergence={'max_chi': 16},
                        full_update_kwargs={'max_iterations': 8, 'skip_exact': False})
    out = opt.run(measure_infidelity=False, measure_final_infidelity=False,
                  accept_if_improved=False, timing=True)
    assert out.max_bond() <= 2
    assert float(out.norm().real) == pytest.approx(1., abs=1e-10)
    records = opt.get_step_records()
    assert len(records) == 2
    assert all(r['boundary_convergence']['converged'] for r in records)
    assert all(r['optimizer_result']['backend'] == 'full-update' for r in records)
    assert all(r['k_2q_batch'] == 1 for r in records)


@pytest.mark.parametrize('selection', ['alias', 'style', 'run-style'])
def test_full_update_defaults_use_one_fixed_chi_and_cached_direct(monkeypatch, selection):
    state, gate, policy = fixture(shape=(3, 3))
    gates = [(gate, ((1, 0), (1, 1))), (gate, ((1, 1), (1, 2)))]
    constructor = {'mode': 'full-update'} if selection == 'alias' else (
        {'update_style': 'two-site'} if selection == 'style' else {})
    opt = PepsOptimizer(state, gates, chi=2, contraction_opt=policy,
                        full_update_kwargs={'max_iterations': 4}, **constructor)
    if selection == 'run-style':
        assert opt.boundary_chi == (8, 16)
        assert opt.boundary_convergence is None
        assert opt.evaluation_max_retries == 2
    def unexpected_probe(*args, **kwargs):
        pytest.fail('default full update must not probe boundary chi convergence')
    monkeypatch.setattr(opt, '_calibrate_sweep_boundaries', unexpected_probe)
    monkeypatch.setattr(opt, 'estimate_infidelity', unexpected_probe)
    run_options = {'update_style': 'two-site'} if selection == 'run-style' else {}
    out = opt.run(**run_options)
    assert opt.last_gate_order['policy'] == 'smart'
    assert opt.boundary_chi == 8
    assert opt._boundary_chi_for_norm() == 8
    assert opt._boundary_chi_for_infidelity() == 8
    assert opt.boundary_convergence is None
    assert opt.evaluation_max_retries == 0
    assert not opt.accept_if_improved
    assert opt.evaluation_records == []
    assert opt.boundary_kwargs['fit_mode'] == 'direct'
    assert opt._metric_boundary_options()['fit_layer_mode'] == 'sequential'
    assert opt._metric_boundary_options()['layer_tags'] == ('BRA', 'KET')
    assert opt.boundary_kwargs['fit_init_strategy'] == 'reuse-direct'
    assert opt.boundary_kwargs['n_iter'] == 4
    assert opt.full_update_kwargs['tensor_mode'] == 'reduced'
    assert opt.full_update_kwargs['psd_project'] is True
    assert not opt.full_update_kwargs['gauge']
    records = opt.get_step_records()
    assert len(records) == len(gates)
    assert all(r['warmstart_method'] == 'simple-update' for r in records)
    assert all(r['optimizer_result']['psd_project'] is True for r in records)
    assert all(not r['optimizer_result']['environment_gauge_applied'] for r in records)
    assert records[-1]['optimizer_result']['su_gauge_reuse']['reuses'] == 1
    assert all(r['pre_infidelity'] is None and r['post_infidelity'] is None for r in records)
    assert records[-1]['accumulated_local_fidelity'] == pytest.approx(
        np.prod([r['local_fidelity'] for r in records]))
    assert all(r['norm_environment_chi'] == 8 for r in records)
    assert all(r['boundary_convergence'] is None for r in records)
    assert all(r['optimizer_result']['solver'] == 'quimb' for r in records)
    assert records[-1]['optimizer_result']['environment_reuse']['hits'] > 0
    assert float(out.norm().real) == pytest.approx(1., abs=1e-9)


def test_full_update_explicit_compress_still_uses_the_reduced_svd():
    state, gate, _ = fixture()
    where = ((0, 0), (0, 1))
    guess, target = ReducedPair(state, gate, where, chi=2).initial_states()
    a, b = guess.to_dense().reshape(-1), target.to_dense().reshape(-1)
    fidelity = abs(a.conj() @ b)**2 / ((a.conj() @ a).real * (b.conj() @ b).real)
    opt = PepsOptimizer(state, [(gate, where)], chi=2, mode='full-update',
                        normalize_initial=False, contraction_opt='greedy')
    opt.run(warmstart_method='compress', normalize_final=False)
    record = opt.get_step_records()[0]
    assert record['warmstart_method'] == 'compress'
    assert 'su_gauge_reuse' not in record['optimizer_result']
    assert record['optimizer_result']['warmstart_fidelity'] == pytest.approx(float(fidelity), abs=1e-10)


def test_full_update_metric_defaults_follow_explicit_boundary_chi():
    state, _, policy = fixture()
    opt = PepsOptimizer(state, chi=2, mode='full-update', boundary_chi=13,
                        contraction_opt=policy)
    assert opt._boundary_chi_for_norm() == 13
    assert opt._boundary_chi_for_infidelity() == 13


def test_full_update_keeps_explicit_boundary_initializer_and_iterations():
    state, gate, policy = fixture()
    opt = PepsOptimizer(state, [(gate, ((0, 0), (0, 1)))], chi=2,
                        mode='full-update', contraction_opt=policy,
                        fit_init_strategy='guess-src', boundary_kwargs={'n_iter': 3},
                        full_update_kwargs={'max_iterations': 2})
    opt.run(normalize_final=False)
    assert opt.boundary_kwargs['fit_init_strategy'] == 'guess-src'
    assert opt.boundary_kwargs['n_iter'] == 3
    opt.set_boundary_chi(17)
    assert opt._boundary_chi_for_norm() == 17
    assert opt._boundary_chi_for_infidelity() == 17


@pytest.mark.parametrize('tensor_mode', ['reduced', 'full'])
def test_full_update_owns_complete_gate_stream_without_outer_metrics(monkeypatch, tensor_mode):
    torch = pytest.importorskip('torch')
    state, gate, _ = fixture(shape=(3, 3))
    x = torch.tensor([[0., 1.], [1., 0.]], dtype=gate.dtype)
    gates = [(gate, ((1, 0), (1, 1))), (gate, ((1, 1), (1, 2))), (x, (0, 0))]
    opt = PepsOptimizer(state, gates, chi=2, mode='full-update', normalize_initial=False,
                        contraction_opt='greedy', boundary_chi=16,
                        full_update_kwargs={'tensor_mode': tensor_mode, 'max_iterations': 2})
    results = []
    solve = opt._full_update_optimize

    def forbidden(*args, **kwargs):
        pytest.fail('default FU called an independent fidelity or convergence check')

    def tracked(*args, **kwargs):
        result = solve(*args, **kwargs)
        results.append(result)
        return result

    monkeypatch.setattr(opt, 'estimate_infidelity', forbidden)
    monkeypatch.setattr(opt, '_calibrate_sweep_boundaries', forbidden)
    monkeypatch.setattr(opt, '_full_update_optimize', tracked)
    out = opt.run(normalize_final=False)
    assert len(results) == 2 and opt.evaluation_records == []
    expected = results[-1][0].gate(x, (0, 0), contract=True)
    torch.testing.assert_close(out.to_dense(), expected.to_dense())
    records = opt.get_step_records()
    assert len(records) == 2 and all(r['optimized'] for r in records)
    product = np.prod([r['local_fidelity'] for r in records])
    assert records[-1]['accumulated_local_fidelity'] == pytest.approx(product)
    assert records[-1]['accumulated_local_infidelity'] == pytest.approx(1. - product)


@pytest.mark.parametrize('bond', [1, 3, 4])
def test_full_update_default_chi_is_twice_squared_peps_cap(bond):
    state, _, policy = fixture(bond=1)
    opt = PepsOptimizer(state, chi=bond, mode='full-update', contraction_opt=policy)
    assert opt.boundary_chi == 2 * bond**2
    assert opt._boundary_chi_for_norm() == 2 * bond**2
    assert opt._boundary_chi_for_infidelity() == 2 * bond**2


def test_full_update_rejects_nonadjacent_pairs():
    state, gate, _ = fixture()
    with pytest.raises(ValueError, match='nearest-neighbor'):
        ReducedPair(state, gate, ((0, 0), (1, 1)), chi=2)


@pytest.mark.parametrize('normalize_target', [None, True, False])
def test_single_site_full_update_honors_target_normalization(normalize_target):
    torch = pytest.importorskip('torch')
    state, _, _ = fixture(bond=1)
    identity = torch.eye(2, dtype=torch.complex128)
    opt = PepsOptimizer(
        state, [(2 * identity, (0, 0)), (3 * identity, (1, 1))],
        chi=2, mode='full-update', contraction_opt='greedy', fit_mode='direct',
        normalize_initial=False, normalize_chi=16, boundary_convergence=False,
    )
    out = opt.run(non_unitary=True, normalize_target=normalize_target, normalize_final=False,
                  measure_infidelity=False, measure_final_infidelity=False,
                  accept_if_improved=False)
    scale = 6. if normalize_target is False else 1.
    torch.testing.assert_close(out.to_dense(), scale * state.to_dense(), atol=1e-11, rtol=1e-11)


def test_custom_output_normalization_uses_selected_cap(monkeypatch):
    state, _, policy = fixture()
    opt = PepsOptimizer(state, chi=2, mode='full-update', contraction_opt=policy,
                        normalize_kwargs={'balance_bonds': False})
    calls = []
    monkeypatch.setattr(opt, '_normalize_state', lambda state, **kw: calls.append(kw))
    opt._normalize_cached_pair(state, None, chi=12, normalize_kwargs={'chi': 4},
                               phase_site=(0, 0))
    assert calls == [{'normalize_chi': 12,
                      'normalize_kwargs': {'balance_bonds': False, 'chi': 12}}]


def test_fixed_chi_full_update_reuses_norm_only_environment(monkeypatch):
    from pepsy.optimizers.peps import optimizer as module
    state, gate, policy = fixture(shape=(3, 3))
    opt = PepsOptimizer(state, [(gate, ((1, 0), (1, 1))), (gate, ((1, 1), (1, 2)))],
                        chi=2, update_style='two-site', contraction_opt=policy,
                        boundary_chi=16, normalize_chi=16, evaluation_chi=3,
                        boundary_convergence=False, fit_mode='direct',
                        full_update_kwargs={'max_iterations': 4})
    def forbidden(*args, **kwargs):
        pytest.fail('fixed-chi norm-only update contracted a global overlap')
    monkeypatch.setattr(module, 'boundary_infidelity', forbidden)
    handles = []
    environment = opt._full_update_environment
    def tracked(pair, guess, boundary, chi):
        assert chi == 16
        result = environment(pair, guess, boundary, chi)
        handles.append(result[1])
        return result
    monkeypatch.setattr(opt, '_full_update_environment', tracked)
    out = opt.run(k_2q_batch=1, measure_infidelity=False, measure_final_infidelity=False,
                  accept_if_improved=False)
    assert handles[0] is handles[1]
    assert handles[-1].mps_b.environment_cache.hits > 0
    assert float(out.norm().real) == pytest.approx(1., abs=1e-10)
    assert all(r['norm_environment_chi'] == 16 for r in opt.get_step_records())


@pytest.mark.parametrize('solver', ['qr', 'quimb'])
def test_shared_solver_routes_preserve_fidelity_and_report_solver(solver):
    state, gate, policy = fixture()
    pair = ReducedPair(state, gate, ((0, 0), (0, 1)), chi=2)
    guess, target = pair.initial_states()
    norm, _ = pair.environment(guess, chi=32, contraction_opt=policy,
                              boundary_kwargs={'fit_mode': 'direct', 'cutoff': 0.})
    out, result = pair.optimize(norm, {'solver': solver, 'max_iterations': 10})
    assert result['solver'] == solver
    x, y = out.to_dense().numpy().ravel(), target.to_dense().numpy().ravel()
    exact = abs(np.vdot(x, y)) ** 2 / (np.vdot(x, x).real * np.vdot(y, y).real)
    assert result['fidelity'] == pytest.approx(exact, abs=1e-10)


@pytest.mark.parametrize('solver', ['qr', 'quimb'])
@pytest.mark.parametrize('dtype,rtol', [('complex64', 1e-5), ('complex128', 1e-9)])
def test_full_update_native_torch_and_automatic_stopping(monkeypatch, solver, dtype, rtol):
    torch = pytest.importorskip('torch')
    state, gate, policy = fixture(dtype, bond=1)
    # Guard the whole update, including boundary construction and normalization.
    # Scalar diagnostics may synchronize; PEPS tensors and ALS matrices may not.
    for name in ('numpy', 'cpu'):
        original = getattr(torch.Tensor, name)
        def guarded(self, *args, _original=original, **kwargs):
            assert self.numel() == 1, 'bulk Torch tensor transferred to the host'
            return _original(self, *args, **kwargs)
        monkeypatch.setattr(torch.Tensor, name, guarded)
    opt = PepsOptimizer(state, [(gate, ((0, 0), (0, 1)))], chi=2,
                        mode='full-update', contraction_opt=policy, fit_mode='direct',
                        boundary_convergence=False,
                        full_update_kwargs={'solver': solver, 'max_iterations': 8, 'skip_exact': False})
    out = opt.run(measure_infidelity=False, measure_final_infidelity=False,
                  accept_if_improved=False)
    report = opt.get_step_records()[0]['optimizer_result']
    assert report['rtol'] == rtol
    assert report['converged']
    assert report['termination_reason'] == 'residual_tolerance'
    assert 1 <= report['iterations'] < 8
    assert all(isinstance(t.data, torch.Tensor) and t.data.dtype == getattr(torch, dtype)
               and t.data.device == state[(0, 0)].data.device for t in out)
    reference = state.gate(gate, ((0, 0), (0, 1)), contract='split', cutoff=0.)
    x, y = out.to_dense().ravel(), reference.to_dense().ravel()
    fidelity = float(abs(torch.vdot(x, y)) ** 2 / (torch.vdot(x, x).real * torch.vdot(y, y).real))
    assert fidelity == pytest.approx(1., abs=rtol)


@pytest.mark.parametrize('solver', ['qr', 'quimb'])
@pytest.mark.parametrize('rtol', [None, 0.])
def test_full_update_can_disable_automatic_stopping(solver, rtol):
    state, gate, policy = fixture(bond=1)
    pair = ReducedPair(state, gate, ((0, 0), (0, 1)), chi=2)
    guess, _ = pair.initial_states()
    norm, _ = pair.environment(guess, chi=16, contraction_opt=policy,
                              boundary_kwargs={'fit_mode': 'direct', 'cutoff': 0.})
    _, result = pair.optimize(norm, {'solver': solver, 'max_iterations': 3, 'rtol': rtol})
    assert result['iterations'] == 3
    assert result['rtol'] == 0.
    assert result['solver_termination_reason'] == 'max_iterations'
    assert not result['solver_converged']
    assert not result['converged']


def test_two_site_style_alias_and_single_site_barrier_preserve_exact_evolution():
    torch = pytest.importorskip('torch')
    state, gate, policy = fixture(bond=1)
    x = torch.tensor([[0., 1.], [1., 0.]], dtype=torch.complex128)
    gates = [(gate, ((0, 0), (1, 0))), (x, (0, 0)),
             (gate, ((1, 0), (1, 1)))]
    opt = PepsOptimizer(state, gates, chi=4, mode='sweep', update_style='two-site',
                        gate_order='column', contraction_opt=policy,
                        boundary_kwargs={'fit_mode': 'direct', 'cutoff': 0.},
                        boundary_convergence={'max_chi': 48},
                        full_update_kwargs={'max_iterations': 4})
    out = opt.run(k_2q_batch=1, measure_infidelity=False, measure_final_infidelity=False,
                  accept_if_improved=False)
    reference = state
    for g, where in gates:
        reference = reference.gate(g, where, contract='split', cutoff=0.)
    a, b = out.to_dense().ravel(), reference.to_dense().ravel()
    assert float(abs(torch.vdot(a, b)) ** 2 / (torch.vdot(a, a).real * torch.vdot(b, b).real)) == pytest.approx(1.)
    assert float(out.norm().real) == pytest.approx(1.)
    assert opt.last_gate_order['original_steps'] == [1, 2, 3]
    assert all(r['optimizer_result']['solver'] == 'svd' for r in opt.get_step_records())
    assert all(r['reason'] == 'exact_svd' for r in opt.get_step_records())


@pytest.mark.parametrize('where', [((0, 0), (0, 1)), ((0, 1), (0, 0)), ((1, 1), (0, 1))])
def test_asymmetric_gate_matches_exact_reference_in_both_site_orders(where):
    torch = pytest.importorskip('torch')
    state, _, policy = fixture()
    rng = np.random.default_rng(514)
    matrix = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    gate = torch.tensor(np.linalg.qr(matrix)[0], dtype=torch.complex128)
    pair = ReducedPair(state, gate, where, chi=2)
    guess, target = pair.initial_states()
    reference = state.gate(gate, where, contract='split', cutoff=0.)
    np.testing.assert_allclose(target.to_dense().numpy(), reference.to_dense().numpy(), atol=1e-11)
    norm, _ = pair.environment(guess, chi=32, contraction_opt=policy,
                              boundary_kwargs={'fit_mode': 'direct', 'cutoff': 0.})
    out, result = pair.optimize(norm, {'max_iterations': 12})
    x, y = out.to_dense().ravel(), target.to_dense().ravel()
    fidelity = float(abs(torch.vdot(x, y)) ** 2 / (torch.vdot(x, x).real * torch.vdot(y, y).real))
    assert result['fidelity'] == pytest.approx(fidelity, abs=1e-10)


@pytest.mark.parametrize('fit_mode', ['direct', 'eff'])
def test_cached_and_fresh_two_site_updates_agree_after_turning_a_corner(fit_mode):
    torch = pytest.importorskip('torch')
    state, gate, policy = fixture(shape=(3, 3))
    gates = [(gate, ((1, 0), (1, 1))), (gate, ((0, 1), (1, 1))),
             (gate, ((1, 1), (1, 2)))]
    outputs = []
    for reuse in (False, True):
        opt = PepsOptimizer(state, gates, chi=2, update_style='two-site',
                            contraction_opt=policy, fit_mode=fit_mode,
                            boundary_kwargs={'n_iter': 4},
                            boundary_convergence={'max_chi': 32, 'reuse_environments': reuse},
                            full_update_kwargs={'max_iterations': 8})
        out = opt.run(k_2q_batch=1, measure_infidelity=False,
                      measure_final_infidelity=False, accept_if_improved=False)
        assert all(r['boundary_convergence']['converged'] for r in opt.get_step_records())
        assert float(out.norm().real) == pytest.approx(1., abs=1e-9)
        outputs.append(out.to_dense().ravel())
    a, b = outputs
    fidelity = float(abs(torch.vdot(a, b)) ** 2 / (torch.vdot(a, a).real * torch.vdot(b, b).real))
    assert fidelity == pytest.approx(1., abs=1e-9)


@pytest.mark.parametrize('normalize_chi', [None, (12, 16)])
def test_fixed_cap_normalization_accepts_default_and_paired_caps(normalize_chi):
    state, gate, policy = fixture()
    opt = PepsOptimizer(state, [(gate, ((0, 0), (0, 1)))], chi=2,
                        mode='full-update', contraction_opt=policy, fit_mode='direct',
                        boundary_convergence=False, normalize_chi=normalize_chi,
                        full_update_kwargs={'max_iterations': 4})
    out = opt.run(measure_infidelity=False, measure_final_infidelity=False,
                  accept_if_improved=False)
    assert float(out.norm().real) == pytest.approx(1., abs=1e-10)


@pytest.mark.parametrize('scores,accepted', [
    ((-5e-4, .01), True),   # A clipped precheck is not a perfect warm start.
    ((.01, 1.0005), True),  # A clipped postcheck cannot reject the ALS result.
    ((.01, .02), False),   # A valid worse candidate still gets rejected.
])
def test_full_update_acceptance_uses_raw_metric_validity(monkeypatch, scores, accepted):
    from pepsy.optimizers.peps import optimizer as module
    state, gate, policy = fixture()
    opt = PepsOptimizer(state, [(gate, ((0, 0), (0, 1)))], chi=2,
                        mode='full-update', contraction_opt=policy, fit_mode='direct',
                        boundary_convergence=False, full_update_kwargs={'max_iterations': 4})
    values = iter(scores)
    monkeypatch.setattr(module, 'boundary_infidelity', lambda *a, **k: {
        'infidelity': next(values), 'norm_target': 1.,
    })
    if accepted:
        with pytest.warns(RuntimeWarning, match='approximate PEPS infidelity'):
            opt.run(measure_infidelity=True, measure_final_infidelity=True, accept_if_improved=True)
    else:
        opt.run(measure_infidelity=True, measure_final_infidelity=True, accept_if_improved=True)
    record = opt.get_step_records()[0]
    assert record['optimized'] is accepted
    assert record['raw_pre_infidelity'] == scores[0]
    assert record['raw_post_infidelity'] == scores[1]
    assert len(record['evaluation_records']) == 2


def test_full_update_postcheck_keeps_successful_retry_cap(monkeypatch):
    from pepsy.optimizers.peps import optimizer as module
    state, gate, policy = fixture()
    opt = PepsOptimizer(state, [(gate, ((0, 0), (0, 1)))], chi=2,
                        mode='full-update', contraction_opt=policy, fit_mode='direct',
                        boundary_convergence=False, evaluation_max_retries=2,
                        full_update_kwargs={'max_iterations': 4})
    caps, values = [], iter([-.1, .02, .01])
    def metric(*args, **kwargs):
        caps.append(kwargs['chi'])
        return {'infidelity': next(values), 'norm_target': 1.}
    monkeypatch.setattr(module, 'boundary_infidelity', metric)
    with pytest.warns(RuntimeWarning, match='retrying'):
        opt.run(infidelity_kwargs={'norm_target': None}, measure_infidelity=True,
                measure_final_infidelity=True, accept_if_improved=True)
    assert caps == [8, 16, 16]
    record = opt.get_step_records()[0]
    assert record['optimized']
    assert record['evaluation_chi'] == 8
    assert record['effective_evaluation_chi'] == 16
    assert all(r['effective_chi'] == 16 for r in record['evaluation_records'])


@pytest.mark.parametrize('dtype,adaptive,normalize_target,exponent', [
    ('complex64', False, True, 0.),
    ('complex128', False, None, 80.),
    ('complex128', True, True, 0.),
    ('complex128', False, False, 0.),
])
def test_nonunitary_target_normalization_controls_output_scale(
    dtype, adaptive, normalize_target, exponent,
):
    torch = pytest.importorskip('torch')
    state, _, policy = fixture(dtype=dtype, bond=1)
    state.exponent = exponent
    gate = 2 * torch.eye(4, dtype=getattr(torch, dtype))
    gates = [(gate, ((0, 0), (0, 1))), (gate, ((0, 1), (1, 1)))]
    original = {site: state[site].data for site in state.gen_site_coos()}
    opt = PepsOptimizer(state, gates, chi=2, mode='full-update',
                        contraction_opt=policy, fit_mode='direct',
                        normalize_initial=False, boundary_convergence=adaptive,
                        full_update_kwargs={'max_iterations': 4})
    out = opt.run(non_unitary=True, normalize_target=normalize_target,
                  normalize_final=False, measure_infidelity=False,
                  measure_final_infidelity=False, accept_if_improved=False)
    expected_norm = 4. if normalize_target is False else 1.
    tol = 2e-5 if dtype == 'complex64' else 1e-10
    assert float(out.norm().real) == pytest.approx(expected_norm, abs=tol)
    assert out[(1, 0)].data is original[(1, 0)]
    assert state.exponent == exponent
    assert all(state[site].data is data for site, data in original.items())
    expected = state.copy()
    expected.exponent = 0.
    expected /= expected.norm()
    np.testing.assert_allclose(out.to_dense().numpy(),
                               expected_norm * expected.to_dense().numpy(), atol=tol)


@pytest.mark.parametrize('solver', ['auto', 'quimb'])
def test_peps_als_uses_indefinite_hermitian_part_without_projection(monkeypatch, solver):
    torch = pytest.importorskip('torch')
    from pepsy.optimizers.peps import _full_update as module

    state, gate, _ = fixture()
    pair = ReducedPair(state, gate, ((0, 0), (0, 1)), chi=1)
    # The discarded component has negative weight. The retained component
    # has positive norm but its normalized overlap would exceed one.
    pair.theta = torch.zeros_like(pair.theta)
    pair.theta[0, 0, 0, 0] = 1.
    pair.theta[1, 1, 1, 1] = .5
    pair.initial_states()
    size = pair.na * pair.nb
    norm = torch.eye(size, dtype=gate.dtype)
    norm[pair.nb + 1, pair.nb + 1] = -.5
    norm[0, 0] += .1j
    hermitian = (norm + norm.mH) / 2
    solve = pair.solve

    def checked(n, *args):
        torch.testing.assert_close(n.reshape(size, size), hermitian / hermitian.norm())
        return solve(n, *args)

    def forbidden(*args, **kwargs):
        pytest.fail('psd_project=False must skip the spectral projection')

    monkeypatch.setattr(pair, 'solve', checked)
    monkeypatch.setattr(module, '_psd_project_metric', forbidden)
    out, report = pair.optimize(norm, {'max_iterations': 3, 'solver': solver, 'psd_project': False})
    assert torch.isfinite(out.to_dense()).all()
    assert not report['psd_project']
    assert report['norm_antihermitian_relative'] > 0
    assert all(report[k] is None for k in (
        'norm_min_eigenvalue', 'norm_negative_weight', 'norm_clipped_eigenvalues'))
    assert report['loss_history'][-1] == pytest.approx(-1 / 7)
    assert report['termination_reason'] != 'residual_tolerance'
    assert report['fidelity_status'] == 'unphysical_metric'
    assert report['fidelity'] is report['infidelity'] is report['warmstart_fidelity'] is None
    opt = PepsOptimizer(state, chi=1, mode='full-update', contraction_opt='greedy')
    opt._record_local_gate_fidelity(.9)
    missing = opt._record_local_gate_fidelity(report['fidelity'])
    assert missing['local_fidelity'] is missing['accumulated_local_fidelity'] is None
    assert opt._record_local_gate_fidelity(.95)['accumulated_local_fidelity'] is None


def test_hermitian_environment_validation():
    from pepsy.optimizers.peps._full_update import options
    with pytest.raises(TypeError, match='psd_project'):
        options({'psd_project': 'false'})
    with pytest.raises(ValueError, match='psd_project'):
        options({'psd_project': False, 'gauge': True})


def test_zero_hermitian_part_is_rejected_without_projection():
    torch = pytest.importorskip('torch')
    state, gate, _ = fixture()
    pair = ReducedPair(state, gate, ((0, 0), (0, 1)), chi=2)
    with pytest.raises(ValueError, match='zero Hermitian part'):
        pair.optimize(1j * torch.eye(pair.na * pair.nb, dtype=gate.dtype), {'psd_project': False})


@pytest.mark.parametrize('controls', [
    {}, {'psd_project': None}, {'psd_project': True}, {'gauge': True},
])
def test_als_receives_hermitian_positive_environment(monkeypatch, controls):
    torch = pytest.importorskip('torch')
    from pepsy.optimizers.peps import _full_update as module
    state, gate, _ = fixture()
    pair = ReducedPair(state, gate, ((0, 0), (0, 1)), chi=2)
    n = pair.na * pair.nb
    norm = torch.eye(n, dtype=torch.complex128)
    norm[0, 0] = -.02
    norm[0, 1] = .1j
    received = []
    solve = module.solve_reduced_als
    def checked(problem, **kwargs):
        metric = problem.environment.data.permute(2, 3, 0, 1).reshape(n, n)
        torch.testing.assert_close(metric, metric.mH, atol=1e-12, rtol=1e-12)
        assert float(torch.linalg.eigvalsh(metric).min()) >= -1e-12
        if not controls.get('gauge'):
            values, vectors = torch.linalg.eigh((norm + norm.mH) / 2)
            expected = (vectors * values.clamp_min(0)) @ vectors.mH
            expected /= torch.linalg.vector_norm(expected)
            torch.testing.assert_close(metric, expected)
        received.append(metric)
        return solve(problem, **kwargs)
    monkeypatch.setattr(module, 'solve_reduced_als', checked)
    _, report = pair.optimize(norm, {**controls, 'max_iterations': 4})
    assert report['psd_project']
    assert len(received) == 1
    assert report['norm_negative_weight'] > 0
    assert report['norm_antihermitian_relative'] > 0


def test_independent_environment_gauges_whiten_a_separable_metric(monkeypatch):
    torch = pytest.importorskip('torch')
    from pepsy.optimizers.peps import _full_update as module
    state, gate, _ = fixture()
    pair = ReducedPair(state, gate, ((0, 0), (0, 1)), chi=2)
    rng = np.random.default_rng(42)
    def positive(size):
        matrix = torch.tensor(rng.normal(size=(size, size)) +
                              1j * rng.normal(size=(size, size)))
        return matrix.mH @ matrix + .01 * torch.eye(size)
    norm = torch.kron(positive(pair.na), positive(pair.nb))
    solve = module.solve_reduced_als
    def checked(problem, **kwargs):
        n = pair.na * pair.nb
        metric = problem.environment.data.permute(2, 3, 0, 1).reshape(n, n)
        expected = torch.eye(n, dtype=norm.dtype) / n**.5
        torch.testing.assert_close(metric, expected, atol=1e-10, rtol=1e-10)
        return solve(problem, **kwargs)
    monkeypatch.setattr(module, 'solve_reduced_als', checked)
    _, report = pair.optimize(norm, {'max_iterations': 4, 'gauge': True})
    assert report['environment_gauge_applied']


@pytest.mark.parametrize('axis', ['row', 'column'])
@pytest.mark.parametrize('dtype', ['complex64', 'complex128'])
def test_strip_cache_matches_fresh_norms_and_invalidates_local_changes(axis, dtype):
    from pepsy.boundary._reuse import StripEnvironmentCache
    state, gate, policy = fixture(dtype=dtype, shape=(4, 4))
    tol = 2e-5 if dtype == 'complex64' else 1e-11
    cache, boundary = StripEnvironmentCache(), None
    def sites(i):
        return ((i, 1), (i + 1, 1)) if axis == 'column' else ((1, i), (1, i + 1))
    def environment(state, where, boundary=None, cache=None):
        pair = ReducedPair(state, gate, where, chi=2)
        guess, _ = pair.initial_states()
        norm, handle = pair.environment(guess, boundary=boundary, chi=16,
                                        contraction_opt=policy,
                                        boundary_kwargs={'fit_mode': 'direct', 'cutoff': 0.},
                                        strip_cache=cache)
        return norm / norm.norm(), handle
    # Revisit an unchanged strip, move along it, then change a spectator in place.
    for i in (0, 0, 1, 2):
        actual, boundary = environment(state, sites(i), boundary, cache)
        expected, _ = environment(state, sites(i))
        np.testing.assert_allclose(actual.numpy(), expected.numpy(), atol=tol)
    assert cache.hits > 0
    before = cache.rebuilds
    spectator = (0, 1) if axis == 'column' else (1, 0)
    state[spectator].data[..., 0].mul_(1.3 + .2j)
    actual, boundary = environment(state, sites(2), boundary, cache)
    expected, _ = environment(state, sites(2))
    assert cache.rebuilds > before
    np.testing.assert_allclose(actual.numpy(), expected.numpy(), atol=tol)
    # Changes outside the strip alter the boundary MPS feeding each slice.
    state[(0, 0)].data[..., 1].mul_(.7 + .3j)
    actual, _ = environment(state, sites(2), boundary, cache)
    expected, _ = environment(state, sites(2))
    np.testing.assert_allclose(actual.numpy(), expected.numpy(), atol=tol)


def test_column_full_updates_reuse_strip_contractions_without_changing_state(monkeypatch):
    from pepsy.boundary._reuse import StripEnvironmentCache
    state, gate, policy = fixture(shape=(4, 3))
    gates = [(gate, ((i, 1), (i + 1, 1))) for i in range(3)]
    outputs = []
    for reuse in (True, False):
        opt = PepsOptimizer(state, gates, chi=2, mode='full-update',
                            contraction_opt=policy, fit_mode='direct',
                            boundary_kwargs={'cutoff': 0.}, boundary_chi=16,
                            normalize_chi=16, boundary_convergence=False,
                            full_update_kwargs={'max_iterations': 4})
        cache = opt._full_update_strip_cache = StripEnvironmentCache()
        if not reuse:
            monkeypatch.setattr(cache, 'reduce', lambda strip, **kw: strip)
        out = opt.run(measure_infidelity=False, measure_final_infidelity=False,
                      accept_if_improved=False)
        if reuse:
            assert opt.get_step_records()[-1]['optimizer_result']['strip_environment_reuse']['hits'] > 0
        outputs.append(out.to_dense().numpy())
    np.testing.assert_allclose(outputs[0], outputs[1], atol=1e-10)
