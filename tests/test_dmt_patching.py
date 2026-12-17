"""Local DMT patch covers and normalized MPS/MPO fits against dense oracles."""

from itertools import combinations, product
from types import SimpleNamespace

import autoray as ar
import numpy as np
import pytest
import quimb.tensor as qtn

from _mps_test_helpers import _dense_operator_rdm, _dense_qubit_rdm, _evolve_dense_qubits
from pepsy.optimizers import DmtOptimizer
from pepsy.optimizers.dmt._patching import _make_patch_plan
from pepsy.tensors import OneDMap


pytestmark = pytest.mark.mps


def _required(shape, size, periodic, mapper):
    """Independent subset/reachability oracle, including physical seams."""
    coordinates = tuple(product(*(range(n) for n in shape)))
    _, mapping = mapper.build()

    def neighbors(a, b):
        delta = tuple(abs(x - y) for x, y in zip(a, b))
        return sum(delta) == 1 or periodic and any(
            shape[axis] > 1 and delta[axis] == shape[axis] - 1 and delta[1 - axis] == 0
            for axis in range(2)
        )

    supports = set()
    for subset in combinations(coordinates, size):
        reached = {subset[0]}
        for _ in subset:
            reached |= {b for a in reached for b in subset if neighbors(a, b)}
        if len(reached) == size:
            supports.add(tuple(sorted(mapping[site] for site in subset)))
    return supports


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("mode", ["snake-row-major", "row-major"])
@pytest.mark.parametrize("selection", ["all", "greedy"])
def test_patch_coverage_matches_independent_physical_graph(periodic, mode, selection):
    mapper = OneDMap(3, 4, mode=mode)
    _, plan = _make_patch_plan(dict(region_size=3, patch_shape=(3, 3),
                                    periodic=periodic, selection=selection), mapper)
    required = _required((3, 4), 3, periodic, mapper)
    assert set(plan.required) == required
    assert all(any(set(support) <= set(patch) for patch in plan.patches) for support in required)
    assert all(len(patch) == 9 for patch in plan.patches)
    report = plan.report()
    report["patch_count"] = -1
    assert plan.report()["patch_count"] == len(plan.patches)


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("size", [1, 2, 3, 4])
def test_mixed_rectangle_cover_beyond_triples(size, periodic):
    mapper = OneDMap(3, 4, mode="row-major")
    _, plan = _make_patch_plan(dict(region_size=size, patch_shapes=((2, 4), (3, 3)),
                                    periodic=periodic, selection="greedy"), mapper)
    required = _required((3, 4), size, periodic, mapper)
    assert set(plan.required) == required
    assert all(any(set(region) <= set(patch) for patch in plan.patches) for region in required)


@pytest.mark.parametrize("options,required,candidates", [
    ({"region_size": 3, "patch_shape": (3, 3)}, 292, 36),
    ({"region_size": 4, "patch_shape": (4, 4)}, 801, 25),
    ({"region_size": 4, "patch_shapes": ((3, 4), (4, 3))}, 801, 60),
    ({"region_size": 3, "patch_shape": (4, 4), "stride": (2, 2)}, 292, 9),
])
def test_eight_square_counts_and_stride(options, required, candidates):
    _, plan = _make_patch_plan(dict(lattice_shape=(8, 8), **options), None)
    assert len(plan.required) == required
    assert len(plan.patches) == plan.candidate_count == candidates


def test_greedy_budget_reduces_terms_without_dropping_supports():
    options = dict(lattice_shape=(8, 8), region_size=4, patch_shape=(4, 4))
    _, full = _make_patch_plan(options, None)
    _, selected = _make_patch_plan(dict(options, selection="greedy"), None)
    assert len(selected.patches) < len(full.patches)
    _, bounded = _make_patch_plan(dict(options, selection="greedy", max_patches=len(selected.patches)), None)
    assert bounded.patches == selected.patches
    with pytest.raises(ValueError, match="max_patches"):
        _make_patch_plan(dict(options, selection="greedy", max_patches=1), None)


@pytest.mark.parametrize("options,match", [
    ({"patch_shape": (2, 2)}, "No candidate"),
    ({"patch_shape": (3, 3), "stride": (3, 3)}, "No candidate"),
    ({"patch_shape": (8, 8)}, "proper local"),
    ({"patch_shape": (9, 3)}, "exceed"),
    ({"patch_shape": (0, 3)}, "positive"),
    ({"stride": (1, 0)}, "positive"),
    ({"selection": "random"}, "selection"),
    ({"patch_shape": (3, 3), "patch_shapes": ((3, 3),)}, "not both"),
    ({"max_patches": 0}, "max_patches"),
    ({"periodic": "yes"}, "periodic"),
    ({"max_clusters": 1}, "max_clusters"),
    ({"unknown": 1}, "Unknown"),
])
def test_invalid_plans_fail_before_fitting(options, match):
    with pytest.raises(ValueError, match=match):
        _make_patch_plan(dict(lattice_shape=(8, 8), region_size=3, **options), None)


def test_constructor_rejects_ambiguous_geometry_and_exposes_configuration():
    state = qtn.MPS_computational_state("0" * 6)
    options = dict(lattice_shape=(2, 3), region_size=2, patch_shape=(2, 2))
    opt = DmtOptimizer(state, chi=2, patching=options, contraction_opt="greedy")
    assert opt.patching_info["patch_count"] == 2
    assert opt.rdm_loss == "auto"
    for extra in ({"patches": ((0,),)}, {"patch_size": 2}, {"lattice": object()}):
        with pytest.raises(ValueError, match="patching replaces"):
            DmtOptimizer(state, chi=2, patching=options, **extra)
    with pytest.raises(ValueError, match="same number"):
        DmtOptimizer(state, chi=2, patching=dict(options, lattice_shape=(3, 3)))
    with pytest.raises(ValueError, match="match the mapper"):
        DmtOptimizer(state, chi=2, mapper=OneDMap(3, 2), patching=options)
    assert DmtOptimizer(state, chi=2, contraction_opt="greedy").patching_info is None


@pytest.mark.parametrize("density_mpo", [False, True], ids=["mps", "mpo"])
@pytest.mark.parametrize("evolution", ["gates", "mpo"])
@pytest.mark.parametrize("solver", ["dmrg", "torch-lbfgs", "jax-lbfgs"])
def test_patched_gate_and_mpo_fits_match_normalized_dense_loss(density_mpo, evolution, solver, monkeypatch):
    from pepsy.operators.circuit_lightcone import CircuitLightCone

    def no_dense_cones(*args, **kwargs):
        raise AssertionError("Patching materialized a circuit RDM target")

    monkeypatch.setattr(CircuitLightCone, "_from_prepared_gates", no_dense_cones)
    if density_mpo:
        local = np.array([[.6, .12j], [-.12j, .4]])
        state = qtn.MPO_product_operator([local] * 6)
        state[0].modify(data=state[0].data * 5.)
    else:
        state = qtn.MPS_rand_state(6, 2, dtype="complex128", seed=71)
        state[0].modify(data=state[0].data * 3.)
    before = state.to_dense().copy()
    if solver == "torch-lbfgs":
        torch = pytest.importorskip("torch")
        state.apply_to_arrays(torch.as_tensor)
    elif solver == "jax-lbfgs":
        jax = pytest.importorskip("jax")
        pytest.importorskip("optax")
        with jax.enable_x64():
            state.apply_to_arrays(jax.numpy.asarray)
    x, z = np.array([[0., 1.], [1., 0.]]), np.diag([1., -1.])
    gate = np.cos(.29) * np.eye(4) + 1j * np.sin(.29) * np.kron(x, z)
    gates = [(gate, (0, 5))]
    unitary = np.column_stack([_evolve_dense_qubits(v, gates, 6) for v in np.eye(64)])
    if density_mpo:
        target = unitary @ before @ unitary.conj().T
        target /= np.trace(target)
    else:
        target = unitary @ before.ravel()
        target /= np.linalg.norm(target)
    opt = DmtOptimizer(
        state, gates if evolution == "gates" else None, chi=2, mode="gate-exact",
        patching=dict(lattice_shape=(2, 3), region_size=2, patch_shape=(2, 2)),
        solver=solver, n_steps=1, initial_guess="previous", density_weight=2.5,
        solver_options={"max_iter": 2} if solver == "torch-lbfgs" else None,
        mps_cumulative_fidelity=None, contraction_opt="greedy",
    )
    kwargs = ({"gate_batch_size": 1} if evolution == "gates" else
              {"mpo": qtn.MatrixProductOperator.from_dense(unitary, dims=[2] * 6)})
    result, info = opt.run(return_info=True, **kwargs)
    readout = result.copy()
    readout.apply_to_arrays(ar.to_numpy)
    fitted = readout.to_dense()
    if density_mpo:
        np.testing.assert_allclose(np.trace(fitted), 1., atol=2e-12)
        np.testing.assert_allclose(fitted, fitted.conj().T, atol=2e-12)
        errors = [np.linalg.norm(_dense_operator_rdm(fitted - target, patch, 6))**2 for patch in opt.patches]
        global_error = np.linalg.norm(fitted - target)**2
        assert info["hilbert_schmidt_error"] == pytest.approx(global_error, abs=2e-12)
    else:
        fitted = fitted.ravel()
        assert np.linalg.norm(fitted) == pytest.approx(1.)
        errors = [np.linalg.norm(_dense_qubit_rdm(fitted, patch, 6) - _dense_qubit_rdm(target, patch, 6))**2
                  for patch in opt.patches]
        global_error = 1 - abs(np.vdot(target, fitted))**2
    assert result.max_bond() <= 2
    assert info["patching"]["patch_count"] == 2
    assert info["density_error"] == pytest.approx(np.mean(errors), abs=2e-12)
    assert info["loss"] == pytest.approx(global_error + 2.5 * np.mean(errors), abs=2e-12)
    assert info["loss"] <= info["initial_loss"] + 2e-12
    source = state.copy()
    source.apply_to_arrays(ar.to_numpy)
    np.testing.assert_allclose(source.to_dense(), before, atol=2e-14)


@pytest.mark.parametrize("density_mpo", [False, True], ids=["mps", "mpo"])
def test_four_by_four_patches_on_eight_square_never_materialize_rdms(density_mpo, monkeypatch):
    import pepsy.optimizers.dmt._fit as fit_module

    def norm_only(read):
        def guard(state, patches, optimize):
            assert patches == (), "A large patch RDM was materialized"
            return read(state, patches, optimize)
        return guard

    monkeypatch.setattr(fit_module, "_trace_and_densities", norm_only(fit_module._trace_and_densities))
    monkeypatch.setattr(fit_module._DmtFit, "_read_mps_densities",
                        staticmethod(norm_only(fit_module._norm_and_densities)))
    state = (qtn.MPO_identity(64, dtype="complex128") / 2**64 if density_mpo else
             qtn.MPS_computational_state("0" * 64, dtype="complex128"))
    opt = DmtOptimizer(
        state, chi=1, patching=dict(lattice_shape=(8, 8), region_size=4, patch_shape=(4, 4)),
        solver="dmrg", n_steps=0, initial_guess="previous", mps_cumulative_fidelity=None,
        contraction_opt="greedy",
    )
    _, info = opt.run(mpo=qtn.MPO_identity(64), return_info=True)
    assert info["patching"]["required_region_count"] == 801
    assert info["patching"]["patch_count"] == 25
    assert info["density_error"] == pytest.approx(0., abs=2e-12)


def test_patched_initializer_uses_small_required_regions(monkeypatch):
    import pepsy.optimizers.dmt._fit as fit_module

    captured = []
    original = fit_module._dmt_density_guess

    def record(target, max_bond, regions, optimize, options):
        captured.append(regions)
        return original(target, max_bond, regions, optimize, options)

    monkeypatch.setattr(fit_module, "_dmt_density_guess", record)
    state = qtn.MPO_identity(6) / 64
    opt = DmtOptimizer(
        state, chi=8, patching=dict(lattice_shape=(2, 3), region_size=2, patch_shape=(2, 2)),
        initial_guess="dmt", n_steps=0, solver="dmrg", contraction_opt="greedy",
        mps_cumulative_fidelity=None,
    )
    opt.run(mpo=qtn.MPO_identity(6))
    assert captured == [opt._patch_plan.required]
    assert all(len(region) == 2 for region in captured[0])
    assert all(len(patch) == 4 for patch in opt.patches)


@pytest.mark.parametrize("density_mpo", [False, True], ids=["mps", "mpo"])
def test_patch_gradient_and_candidate_scale_invariance(density_mpo, monkeypatch):
    import pepsy.optimizers.dmt._fit as fit_module

    torch = pytest.importorskip("torch")
    checked = []

    class GradientProbe:
        def __init__(self, **kwargs):
            pass

        def run(self, *, params_init, loss_fn):
            params = {key: value.detach().clone().requires_grad_() for key, value in params_init.items()}
            value = loss_fn(params)
            gradients = torch.autograd.grad(value, tuple(params.values()))
            rng = np.random.default_rng(119)
            directions = {}
            for key, tensor in params.items():
                raw = rng.normal(size=tuple(tensor.shape))
                if tensor.is_complex():
                    raw = raw + 1j * rng.normal(size=tuple(tensor.shape))
                directions[key] = torch.as_tensor(raw, dtype=tensor.dtype)
            analytic = sum((gradient.conj() * directions[key]).sum().real
                           for key, gradient in zip(params, gradients))
            eps = 1e-5
            plus = {key: tensor + eps * directions[key] for key, tensor in params.items()}
            minus = {key: tensor - eps * directions[key] for key, tensor in params.items()}
            numeric = (loss_fn(plus) - loss_fn(minus)) / (2 * eps)
            assert abs(float(analytic)) > 1e-5
            assert float(analytic) == pytest.approx(float(numeric.detach()), rel=2e-6, abs=2e-8)
            scaled = dict(params)
            key = next(iter(params))
            scaled[key] = 1.7 * params[key]
            assert float(loss_fn(scaled).detach()) == pytest.approx(float(value.detach()), abs=2e-12)
            checked.append(True)
            return SimpleNamespace(params=params_init, history=[], convergence_reason="gradient probe")

    monkeypatch.setattr(fit_module, "GradientOptimizer", GradientProbe)
    if density_mpo:
        state = qtn.MPO_product_operator([np.array([[.6, .12j], [-.12j, .4]])] * 6)
    else:
        state = qtn.MPS_rand_state(6, 2, dtype="complex128", seed=37)
    state.apply_to_arrays(torch.as_tensor)
    x = np.array([[0., 1.], [1., 0.]])
    gate = np.cos(.31) * np.eye(4) + 1j * np.sin(.31) * np.kron(x, x)
    opt = DmtOptimizer(
        state, [(gate, (0, 5))], chi=2, mode="gate-exact", solver="torch-lbfgs", n_steps=1,
        patching=dict(lattice_shape=(2, 3), region_size=2, patch_shape=(2, 2)),
        initial_guess="previous", mps_cumulative_fidelity=None, contraction_opt="greedy",
    )
    opt.run(gate_batch_size=1)
    assert checked == [True]


@pytest.mark.parametrize("density_mpo", [False, True], ids=["mps", "mpo"])
def test_direct_state_patch_compression_without_evolution(density_mpo):
    if density_mpo:
        local = np.array([[.6, .12j], [-.12j, .4]])
        state = .7 * qtn.MPO_product_operator([local] * 6) + .3 * qtn.MPO_product_operator([np.diag([0., 1.])] * 6)
    else:
        state = qtn.MPS_rand_state(6, 2, dtype="complex128", seed=73)
    source = state.to_dense().copy()
    opt = DmtOptimizer(
        state, chi=1, patching=dict(lattice_shape=(2, 3), region_size=2, patch_shape=(2, 2)),
        initial_guess="previous", solver="dmrg", n_steps=1, contraction_opt="greedy",
    )
    result, info = opt.fit_step(state, return_info=True)
    fitted = result.to_dense()
    if density_mpo:
        target = source / np.trace(source)
        assert np.trace(fitted) == pytest.approx(1.)
        errors = [np.linalg.norm(_dense_operator_rdm(fitted - target, patch, 6))**2 for patch in opt.patches]
        global_error = np.linalg.norm(fitted - target)**2
    else:
        fitted = fitted.ravel()
        target = source.ravel() / np.linalg.norm(source)
        assert np.linalg.norm(fitted) == pytest.approx(1.)
        errors = [np.linalg.norm(_dense_qubit_rdm(fitted, patch, 6) - _dense_qubit_rdm(target, patch, 6))**2
                  for patch in opt.patches]
        global_error = 1 - abs(np.vdot(target, fitted))**2
    assert result.max_bond() == 1
    assert info["density_error"] == pytest.approx(np.mean(errors), abs=2e-12)
    assert info["loss"] == pytest.approx(global_error + np.mean(errors), abs=2e-12)
    np.testing.assert_array_equal(state.to_dense(), source)


@pytest.mark.parametrize("density_mpo", [False, True], ids=["mps", "mpo"])
def test_patched_optimizer_accepts_explicit_rdm_targets(density_mpo):
    local = np.diag([1., 0.])
    state = (qtn.MPO_product_operator([local] * 6) if density_mpo else
             qtn.MPS_computational_state("000000", dtype="complex128"))
    opt = DmtOptimizer(
        state, chi=2, solver="dmrg", n_steps=0,
        patching=dict(lattice_shape=(2, 3), region_size=2, patch_shape=(2, 2)),
        initial_guess="previous", contraction_opt="greedy",
    )
    target = np.diag([0.] * 15 + [1.])
    result, info = opt.run(rdm_targets={patch: target for patch in opt.patches}, return_info=True)
    assert result is opt.p
    assert info["local_target_source"] == "supplied_rdms"
    assert info["initial_density_error"] == pytest.approx(2.)


def test_patched_mps_uses_dense_targets_for_gate_window():
    pytest.importorskip("jax")
    state = qtn.MPS_computational_state("000000", dtype="complex128")
    opt = DmtOptimizer(
        state, [("X", 0)], chi=2, n_steps=0, contraction_opt="greedy",
        patching=dict(lattice_shape=(2, 3), region_size=2, patch_shape=(2, 2)),
    )
    result, info = opt.run(gate_window="touching", return_info=True)
    assert info["gate_window"] == (0, 1)
    np.testing.assert_allclose(result.to_dense(), qtn.MPS_computational_state("100000").to_dense(), atol=1e-12)


def test_patched_mps_uses_dense_targets_for_warmup_sweeps():
    state = qtn.MPS_computational_state("000000", dtype="complex128")
    opt = DmtOptimizer(
        state, [("X", 0)], chi=2, mode="gate-exact", solver="dmrg", n_steps=0,
        warmup_sweeps=1, contraction_opt="greedy",
        patching=dict(lattice_shape=(2, 3), region_size=2, patch_shape=(2, 2)),
    )
    _, info = opt.run(gate_batching="whole", return_info=True)
    assert info["local_target_source"] == "circuit_lightcone"
    assert info["warmup_density_errors"] == pytest.approx([0., 0.])
    assert info["fidelity"] == pytest.approx(1.)


@pytest.mark.parametrize("density_mpo", [False, True], ids=["mps", "mpo"])
@pytest.mark.parametrize("rdm_loss", ["auto", "dense"])
def test_patched_fit_keeps_exact_gate_targets_with_a_separate_global_reference(density_mpo, rdm_loss):
    state = (qtn.MPO_product_operator([np.diag([1., 0.])] * 6) if density_mpo else
             qtn.MPS_computational_state("000000", dtype="complex128"))
    gates = [(np.array([[0., 1.], [1., 0.]]), (0,))]
    observable = qtn.MPO_product_operator([np.diag([1., -1.])] + [np.eye(2)] * 5)
    opt = DmtOptimizer(
        state, gates, chi=2, solver="dmrg", n_steps=0,
        patching=dict(lattice_shape=(2, 3), region_size=2, patch_shape=(2, 2)),
        initial_guess="previous", mps_cumulative_fidelity=None, contraction_opt="greedy",
        rdm_loss=rdm_loss, observables=((observable, .7), (observable, .3, 0.)),
    )
    _, info = opt.run(gate_batching="whole", reference_rdms=False, global_target=state, return_info=True)

    source = qtn.MPS_computational_state("000000").to_dense().ravel()
    target = _evolve_dense_qubits(source, gates, state.L)
    errors = [np.linalg.norm(_dense_qubit_rdm(source, patch, 6) - _dense_qubit_rdm(target, patch, 6)) ** 2
              for patch in opt.patches]
    assert info["local_target_source"] == ("layered_circuit" if rdm_loss == "auto" else "circuit_lightcone")
    assert set(info["rdm_cone_gate_counts"]) == {0, 1}
    assert info["global_target_source"] == "supplied_reference"
    if density_mpo:
        assert info["initial_hilbert_schmidt_error"] == pytest.approx(0.)
    else:
        assert info["initial_fidelity"] == pytest.approx(1.)
    assert info["initial_density_error"] == pytest.approx(np.mean(errors), abs=2e-12)
    op = observable.to_dense()
    before = np.vdot(source, op @ source)
    after = np.vdot(target, op @ target)
    assert info["initial_observable_error"] == pytest.approx(.7 * abs(before - after)**2 + .3 * abs(before)**2)


@pytest.mark.parametrize("density_mpo", [False, True], ids=["mps", "mpo"])
@pytest.mark.parametrize("fixed_reference", [False, True])
def test_repeated_coordinate_gate_fits_with_operator_penalty(density_mpo, fixed_reference):
    torch = pytest.importorskip("torch")
    if density_mpo:
        state = qtn.MPO_product_operator([np.array([[.6, .12j], [-.12j, .4]])] * 6)
    else:
        state = qtn.MPS_rand_state(6, 2, dtype="complex128", seed=81)
    state.apply_to_arrays(torch.as_tensor)
    mapper = OneDMap(2, 3, mode="row-major")
    _, mapping = mapper.build()
    sites = (mapping[1, 2], mapping[0, 0])
    x, y = np.array([[0., 1.], [1., 0.]]), np.array([[0., -1j], [1j, 0.]])
    gate = np.cos(.27) * np.eye(4) + 1j * np.sin(.27) * np.kron(x, y)
    observable = qtn.MPO_product_operator([y if i in sites else np.eye(2) for i in range(6)])
    dense_observable = observable.to_dense()
    terms = [(observable, 2., -.13)] if fixed_reference else [(observable, 2.)]
    opt = DmtOptimizer(
        state, [(gate, ((1, 2), (0, 0)))], chi=2, mapper=mapper, mode="gate-exact",
        patching=dict(region_size=2, patch_shape=(2, 2)), observables=terms,
        solver="torch-lbfgs", n_steps=1, solver_options={"max_iter": 2},
        initial_guess="previous", mps_cumulative_fidelity=None, contraction_opt="greedy",
    )
    losses = []
    # A density-MPO seed may grow its real-coordinate ranks on the first fit.
    # Check cache reuse after that legitimate layout change has stabilized.
    for adjoint in (False, True, False):
        incoming = opt.p.copy()
        incoming.apply_to_arrays(ar.to_numpy)
        source = incoming.to_dense()
        active_gate = gate.conj().T if adjoint else gate
        unitary = np.column_stack([_evolve_dense_qubits(v, [(active_gate, sites)], 6) for v in np.eye(64)])
        if density_mpo:
            target = unitary @ source @ unitary.conj().T
            target /= np.trace(target)
        else:
            vector = unitary @ source.ravel()
            target = np.outer(vector, vector.conj()) / np.vdot(vector, vector).real
        result, info = opt.run(gate_batch_size=1, adjoint=adjoint, return_info=True)
        readout = result.copy()
        readout.apply_to_arrays(ar.to_numpy)
        output = readout.to_dense()
        if not density_mpo:
            output = np.outer(output.ravel(), output.ravel().conj())
        reference = -.13 if fixed_reference else np.trace(dense_observable @ target)
        error = 2. * abs(np.trace(dense_observable @ output) - reference)**2
        patch_error = np.mean([np.linalg.norm(_dense_operator_rdm(output - target, patch, 6))**2
                               for patch in opt.patches])
        global_error = (np.linalg.norm(output - target)**2 if density_mpo else
                        1 - np.trace(output @ target).real)
        assert info["observable_error"] == pytest.approx(error, abs=2e-12)
        assert info["density_error"] == pytest.approx(patch_error, abs=2e-12)
        assert info["loss"] == pytest.approx(global_error + patch_error + error, abs=2e-12)
        losses.append(info["loss"])
    assert losses[0] != pytest.approx(losses[1], abs=1e-8)
    assert info["reused_loss_layout"]
