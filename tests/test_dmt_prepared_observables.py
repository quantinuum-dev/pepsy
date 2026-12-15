"""Fixed observable snapshots reuse weights without reusing state directions."""

import numpy as np
import pytest

from pepsy.operators import PauliMPO, compress_mpo_dmt, prepare_dmt_observables
from pepsy.operators import _dmt_observables as module
from pepsy.optimizers import DmtOptimizer, MpoOptimizer, PauliDMT
from test_dmt_observable_protection import collective_z2, dense, expectation
from test_mpo_dmt_replay import embed, gate
from test_pauli_dmt_large import product_mixture


def options(observables):
    return dict(max_bond=8, regions=(), protected_observables=observables,
                cutoff=0., truncation="protected-svd", max_refinement_sweeps=0, return_report=True)


def test_prepared_snapshot_ignores_source_edits_but_raw_inputs_refresh(monkeypatch):
    original = collective_z2(6).to_mpo()
    reference = original.copy()
    reference.apply_to_arrays(np.copy)
    prepared = prepare_dmt_observables(original)
    assert prepare_dmt_observables(prepared)[0] is prepared[0]
    builds = []
    balance = module._balance_channels

    def counted(*args):
        builds.append(1)
        return balance(*args)

    monkeypatch.setattr(module, "_balance_channels", counted)
    for seed in (321, 322):
        initial, _, _ = product_mixture(6, rank=24, strength=.7, seed=seed)
        if seed == 322:
            original[2].data[..., 0, 1] += .27
            original.exponent = .6
        result, report = compress_mpo_dmt(initial.to_mpo(), **options(prepared))
        assert np.linalg.norm(dense(result) - dense(initial)) > 1e-5
        np.testing.assert_allclose(expectation(reference, result), expectation(reference, initial), atol=2e-11)
        assert report.protected_observable_errors[0] < 2e-11
    assert len(builds) == 1
    result, _ = compress_mpo_dmt(initial.to_mpo(), **options([original]))
    assert len(builds) == 2
    np.testing.assert_allclose(expectation(original, result), expectation(original, initial), atol=2e-11)


@pytest.mark.parametrize("backend", ["numpy", "torch", "jax"])
@pytest.mark.parametrize("ordinary", [False, True])
def test_prepared_weights_match_both_coordinate_systems_and_refresh_states(backend, ordinary, request):
    library = pytest.importorskip(backend)
    convert = np.asarray
    if backend == "torch":
        convert = library.as_tensor
    elif backend == "jax":
        previous = library.config.x64_enabled
        request.addfinalizer(lambda: library.config.update("jax_enable_x64", previous))
        library.config.update("jax_enable_x64", True)
        convert = pytest.importorskip("jax.numpy").asarray
    observable = collective_z2(6).to_mpo()
    observable.exponent = -.6
    prepared = prepare_dmt_observables([observable])
    for seed in (3, 4):
        initial, _, _ = product_mixture(6, rank=24, strength=.7, seed=seed)
        if ordinary:
            state = initial.to_mpo()
            state.apply_to_arrays(convert)
            result, report = compress_mpo_dmt(state, **options(prepared))
            assert result.max_bond() <= 8
        else:
            state = PauliMPO.from_pauli_cores([convert(a) for a in initial.to_pauli_cores()])
            result, report = state.compress_dmt(**options(prepared))
            assert max(result.pauli_bond_dimensions) <= 8
        np.testing.assert_allclose(expectation(observable, result), expectation(observable, initial), atol=2e-11)
        assert report.protected_observable_errors[0] < 2e-11
    assert len(prepared[0]._variants) == 1


def test_prepared_replay_keeps_new_targets_and_does_not_reprepare(monkeypatch):
    state, _, _ = product_mixture(6, rank=24, strength=.7)
    observables = (collective_z2(6),
                   PauliMPO.from_terms(6, [(1. + .2j, (0, 3, 5), "XYZ"), (.3j, (1, 4), "YX")]))
    prepared = prepare_dmt_observables(observables)
    opt = MpoOptimizer(state.to_mpo(), chi=8, mode="dmt", contraction_opt="greedy")
    opt.compress_dmt(**{k: v for k, v in options(prepared).items() if k != "max_bond"}, check_regions=False)
    info = opt.info_c

    def forbidden(*args):
        pytest.fail("A prepared observable repeated numerical preparation")

    monkeypatch.setattr(module, "_balance_channels", forbidden)
    for support in ((1, 2), (2, 3), (0, 5)):
        before = dense(opt.p)
        unitary = gate(sum(support))
        full = embed(unitary, support, 6)
        expected = [np.trace(dense(o) @ full @ before @ full.conj().T) for o in observables]
        with monkeypatch.context() as context:
            if abs(support[0] - support[1]) == 1:
                # Copies retain this state's correctly invalidated maps.
                # A full nonlocal target must still initialize fresh maps.
                context.setattr(module._ObservableEnvironments, "__init__", forbidden)
            opt.set_gates([(unitary, support)]).run(
                cutoff=0., dmt_regions=(), dmt_protected_observables=prepared,
                dmt_truncation="protected-svd", dmt_diagnostics=True, fidelity_samples=0)
        for observable, target in zip(observables, expected):
            np.testing.assert_allclose(expectation(observable, opt.p), target, atol=2e-11)
        assert opt.info_c is info and opt.p.max_bond() <= 8


@pytest.mark.parametrize("atomic", [False, True])
def test_prepared_environment_reuse_survives_failed_replay_and_retry(atomic):
    state, _, _ = product_mixture(6, rank=24, strength=.7)
    observable = collective_z2(6)
    prepared = prepare_dmt_observables(observable)
    opt = MpoOptimizer(state.to_mpo(), chi=8, mode="dmt", contraction_opt="greedy")
    opt.compress_dmt(**{k: v for k, v in options(prepared).items() if k != "max_bond"}, check_regions=False)
    before, info = dense(opt.p), opt.info_c
    valid, invalid = gate(), np.full((2, 2), np.nan + 0j)
    opt.set_gates([(valid, (1, 2)), (invalid, (0,))])
    replay_options = dict(cutoff=0., dmt_regions=(), dmt_protected_observables=prepared,
                          dmt_truncation="protected-svd", dmt_diagnostics=True, fidelity_samples=0)
    with pytest.raises(FloatingPointError):
        opt.run(atomic=atomic, **replay_options)
    if atomic:
        np.testing.assert_array_equal(dense(opt.p), before)
    else:
        full = embed(valid, (1, 2), 6)
        np.testing.assert_allclose(expectation(observable, opt.p),
                                   np.trace(dense(observable) @ full @ before @ full.conj().T), atol=2e-11)
    before = dense(opt.p)
    full = embed(valid, (2, 3), 6)
    opt.set_gates([(valid, (2, 3))]).run(**replay_options)
    np.testing.assert_allclose(expectation(observable, opt.p),
                               np.trace(dense(observable) @ full @ before @ full.conj().T), atol=2e-11)
    assert opt.info_c is info


def test_prepared_variants_separate_coordinates_precision_and_bound_memory():
    torch = pytest.importorskip("torch")
    initial, _, _ = product_mixture(6, rank=24, strength=.5)
    observable = collective_z2(6)
    prepared = prepare_dmt_observables(observable)
    for dtype in ("float32", "float64", "complex64", "complex128"):
        state = PauliMPO.from_pauli_cores([a.astype(dtype) for a in initial.to_pauli_cores()])
        result, _ = state.compress_dmt(**options(prepared))
        np.testing.assert_allclose(expectation(observable, result), expectation(observable, state), atol=5e-5)
    # Same backend/dtype/physical width as the preceding Pauli state, but
    # matrix-unit coordinates need a different observable representation.
    state = initial.to_mpo()
    result, _ = compress_mpo_dmt(state, **options(prepared))
    np.testing.assert_allclose(expectation(observable, result), expectation(observable, initial), atol=2e-11)
    state = initial.to_mpo()
    state.apply_to_arrays(torch.as_tensor)
    result, _ = compress_mpo_dmt(state, **options(prepared))
    np.testing.assert_allclose(expectation(observable, result), expectation(observable, initial), atol=2e-11)
    assert len(prepared[0]._variants) == 4
    with pytest.raises(ValueError, match="same open chain"):
        PauliMPO.identity(5).compress_dmt(**options(prepared))
    assert len(prepared[0]._variants) == 4


@pytest.mark.parametrize("ordinary", [False, True])
def test_prepared_constants_support_separate_state_backward_passes(ordinary):
    torch = pytest.importorskip("torch")
    from pepsy.backends import TorchLinalgConfig

    initial, _, _ = product_mixture(6, rank=24, strength=.5)
    observable = collective_z2(6)
    prepared = prepare_dmt_observables(observable)
    for theta in (.17, .31):
        parameter = torch.tensor(theta, dtype=torch.float64, requires_grad=True)
        cores = [torch.as_tensor(a) for a in initial.to_pauli_cores()]
        perturbation = torch.zeros_like(cores[0])
        perturbation[..., 3] = .1 * cores[0][..., 0]
        cores[0] = cores[0] + parameter * perturbation
        state = PauliMPO.from_pauli_cores(cores)
        target = state.to_mpo().to_dense(to_qarray=False)
        matrix = torch.as_tensor(dense(observable), dtype=target.dtype)
        expected = torch.trace(matrix @ target).real
        expected_gradient, = torch.autograd.grad(expected, parameter, retain_graph=True)
        with TorchLinalgConfig(stabilized=True, quimb_split_drivers=True, svd_gap_rtol=1e-9).activated():
            result = (compress_mpo_dmt(state.to_mpo(), **options(prepared))[0] if ordinary
                      else state.compress_dmt(**options(prepared))[0].to_mpo())
            actual = torch.trace(matrix @ result.to_dense(to_qarray=False)).real
            actual_gradient, = torch.autograd.grad(actual, parameter)
        torch.testing.assert_close(actual, expected, atol=2e-11, rtol=2e-12)
        torch.testing.assert_close(actual_gradient, expected_gradient, atol=2e-9, rtol=2e-7)


def test_prepared_rejects_trainable_observables_without_detaching_them():
    torch = pytest.importorskip("torch")
    observable = collective_z2(6).to_mpo()
    observable.apply_to_arrays(lambda a: torch.tensor(a, requires_grad=True))
    with pytest.raises(ValueError, match="trainable observables directly"):
        prepare_dmt_observables(observable)
    assert all(t.data.requires_grad for t in observable)


def test_prepared_inference_weights_do_not_poison_later_autograd():
    torch = pytest.importorskip("torch")
    initial, _, _ = product_mixture(6, rank=24, strength=.5)
    state = initial.to_mpo()
    state.apply_to_arrays(torch.as_tensor)
    observable = collective_z2(6).to_mpo()
    observable.apply_to_arrays(torch.as_tensor)
    with torch.inference_mode():
        prepared = prepare_dmt_observables(observable)
        compress_mpo_dmt(state, **options(prepared))
    parameter = torch.tensor(.2, dtype=torch.float64, requires_grad=True)
    source = state.copy()
    source[0].modify(data=source[0].data * parameter)
    from pepsy.backends import TorchLinalgConfig
    with TorchLinalgConfig(stabilized=True, quimb_split_drivers=True).activated():
        result, _ = compress_mpo_dmt(source, **options(prepared))
        gradient, = torch.autograd.grad(result.to_dense(to_qarray=False).real.trace(), parameter)
    torch.testing.assert_close(gradient, torch.tensor(1., dtype=gradient.dtype))
    assert len(prepared[0]._variants) == 2


def test_prepared_observables_work_with_custom_hermitian_seed_basis():
    initial, _, _ = product_mixture(6, rank=24, strength=.5)
    observable = collective_z2(6)
    prepared = prepare_dmt_observables(observable)
    fit = DmtOptimizer(
        initial.to_mpo(), chi=8, patches=((0,),), initial_guess="dmt", solver="dmrg", n_steps=0,
        rdm_loss="dense", mps_cumulative_fidelity=None, contraction_opt="greedy",
        dmt_seed_options={"protected_observables": prepared, "max_refinement_sweeps": 0})
    result, info = fit.fit_step(initial.to_mpo(), return_info=True)
    np.testing.assert_allclose(expectation(observable, result), expectation(observable, initial), atol=2e-11)
    assert info["dmt_seed"].protected_observable_errors[0] < 2e-11


def test_prepared_list_replacement_in_persistent_pauli_driver_is_transactional():
    state, _, _ = product_mixture(6, rank=24, strength=.5)
    prepared = prepare_dmt_observables(collective_z2(6))
    run = PauliDMT(state, max_bond=8, regions=(), protected_observables=prepared)
    before = dense(run.state)
    invalid = prepare_dmt_observables(collective_z2(5))
    with pytest.raises(ValueError, match="same open chain"):
        run.set_protected_observables(invalid)
    np.testing.assert_array_equal(dense(run.state), before)
    expected = embed(gate(), (1, 2), 6) @ before @ embed(gate(), (1, 2), 6).conj().T
    run.apply_gate(gate(), (1, 2))
    np.testing.assert_allclose(expectation(collective_z2(6), run.state),
                               np.trace(dense(collective_z2(6)) @ expected), atol=2e-11)
