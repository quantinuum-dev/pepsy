"""Dense references for pure MPS and density MPO fits."""

from contextlib import nullcontext
from unittest.mock import Mock

import numpy as np
import pytest
import quimb.tensor as qtn

from pepsy.fitting import DensityFit
from pepsy.operators import ClusterLattice, FirstDegreeMPO, MPOProductTerm

pytestmark = [pytest.mark.optional, pytest.mark.integration, pytest.mark.mps]


@pytest.mark.parametrize("options,optlib,profile", [
    ({}, "cmaes", "parallel-256"),
    ({"contraction_opt": "optuna"}, "optuna", "optuna-parallel-256"),
])
def test_density_fit_contraction_planner_uses_parallel_disk_cache(
    tmp_path, monkeypatch, options, optlib, profile
):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    build = Mock()
    monkeypatch.setattr("pepsy.fitting.density.build_optimizer", build)

    assert DensityFit(2, **options).contraction_opt is build.return_value
    assert DensityFit(2, contraction_opt="greedy").contraction_opt == "greedy"
    build.assert_called_once_with(
        directory=str(tmp_path / "pepsy" / "cotengra" / "density-fit" / profile),
        optlib=optlib,
        parallel=True,
        max_repeats=256,
        max_time=None,
    )


@pytest.mark.parametrize("solver", ["dmrg", "scipy-L-BFGS-B"])
@pytest.mark.parametrize("density_mpo", [False, True], ids=["mps", "density-mpo"])
def test_density_fit_fixed_mpo_expectation_with_rdms_only(solver, density_mpo):
    if solver != "dmrg":
        pytest.importorskip("jax")
    psi = np.array([1, .6j, -.4, .3j, .2j, .1, .4j, -.1], dtype=complex)
    psi /= np.linalg.norm(psi)
    rho = np.outer(psi, psi.conj())
    state = (qtn.MatrixProductOperator.from_dense(rho, dims=[2] * 3) if density_mpo else
             qtn.MatrixProductState.from_dense(psi, dims=[2] * 3))
    observable = qtn.MPO_rand(3, 2, dtype="complex128", seed=42)
    matrix = observable.to_dense()
    reference = np.trace(matrix @ rho) + .08 - .04j
    rdm = np.trace(rho.reshape(2, 4, 2, 4), axis1=1, axis2=3)
    fit = DensityFit(4, patches=((0,),), n_steps=8, ftol=0.,
                     observables=((observable, 3., reference),), solver=solver, contraction_opt="greedy")
    got, info = fit.run(state, rdm_targets={(0,): rdm}, return_info=True)
    dense = got.to_dense()
    if not density_mpo:
        dense = np.outer(dense.ravel(), dense.ravel().conj())
    measurement = np.trace(matrix @ dense) / np.trace(dense)
    assert info["observable_error"] == pytest.approx(3. * abs(measurement - reference)**2, abs=1e-12)
    assert abs(measurement - reference) < abs(np.trace(matrix @ rho) - reference)
    assert info["loss"] < info["initial_loss"]
    assert "fidelity" not in info and "hilbert_schmidt_error" not in info


@pytest.mark.parametrize(
    "solver, options, local_slack",
    [
        ("scipy", {}, None),
        ("scipy", {"method": "trust-krylov"}, None),
        ("scipy-L-BFGS-B", {}, None),
        ("scipy", {}, 0.0),
        ("torch-lbfgs", {}, None),
        ("jax-lbfgs", {}, None),
        ("nlopt", {}, None),
    ],
)
def test_density_fit_solvers_receive_the_same_tolerance_defaults(solver, options, local_slack):
    fit = DensityFit(2, solver=solver, solver_options=options, local_slack=local_slack,
                     contraction_opt="greedy")
    assert fit.solver_options["ftol"] == 1e-12
    assert fit.solver_options["gtol"] == 1e-9
    if local_slack is not None:
        assert "method" not in fit.solver_options


def test_density_fit_tolerance_defaults_preserve_overrides_and_aliases():
    options = {"ftol_rel": 0.0, "xtol_rel": 1e-5}
    fit = DensityFit(2, solver="nlopt", solver_options=options, contraction_opt="greedy")
    assert fit.solver_options == options

    override = DensityFit(2, solver="nlopt", solver_options=options,
                          ftol=1e-8, gtol=0.0, contraction_opt="greedy")
    assert override.solver_options == {"ftol": 1e-8, "gtol": 0.0}
    assert options == {"ftol_rel": 0.0, "xtol_rel": 1e-5}


def test_density_fit_top_level_gtol_overrides_torch_native_option():
    fit = DensityFit(2, solver="torch-lbfgs", solver_options={"tolerance_grad": .1},
                     gtol=1e-6, contraction_opt="greedy")
    assert fit.solver_options["gtol"] == 1e-6
    assert "tolerance_grad" not in fit.solver_options


@pytest.mark.parametrize("solver, options, steps", [
    ("torch-lbfgs", {}, 500),
    ("jax-lbfgs", {}, 500),
    ("scipy-L-BFGS-B", {}, 500),
    ("scipy", {"method": "L-BFGS-B"}, 500),
    ("scipy", {}, 100),
    ("dmrg", {}, 100),
])
def test_density_fit_lbfgs_default_budget(solver, options, steps):
    kwargs = dict(solver=solver, solver_options=options, contraction_opt="greedy")
    assert DensityFit(2, **kwargs).n_steps == steps
    assert DensityFit(2, n_steps=0, **kwargs).n_steps == 0
    assert DensityFit(2, n_steps=3, **kwargs).n_steps == 3


@pytest.mark.parametrize("backend", ["torch", "jax"])
@pytest.mark.parametrize("dtype", ["auto", "complex64"])
def test_native_lbfgs_uses_requested_precision_on_gate_batches(backend, dtype):
    library = pytest.importorskip(backend)
    if backend == "jax":
        pytest.importorskip("optax")
        convert = library.numpy.asarray
    else:
        convert = library.as_tensor
    state = qtn.MPS_computational_state("000", dtype="complex64")
    state.apply_to_arrays(convert)
    gate = np.array([[np.cos(.25), -1j * np.sin(.25)], [-1j * np.sin(.25), np.cos(.25)]], dtype=np.complex64)
    fit = DensityFit(2, patches=((1,),), solver=f"{backend}-lbfgs", n_steps=1,
                     initial_guess="previous", contraction_opt="greedy", dtype=dtype)
    result, info = fit.run(state, gates=[(gate, (1,))], reference_mode="direct", return_info=True)

    expected_dtype = "complex128" if dtype == "auto" else "complex64"
    assert all(str(tensor.data.dtype).split(".")[-1] == expected_dtype for tensor in result)
    assert all(str(tensor.data.dtype).split(".")[-1] == "complex64" for tensor in state)
    assert info["gate_indices"] == (0,)
    assert info["batches"][0]["fit"]["loss"] < info["batches"][0]["fit"]["initial_loss"]


@pytest.mark.parametrize("density_mpo", [False, True], ids=["mps", "density-mpo"])
def test_density_fit_applies_tolerance_defaults_after_replacing_solver_options(monkeypatch, density_mpo):
    pytest.importorskip("jax")
    opt = Mock()
    opt.return_value.run.side_effect = lambda params_init, loss_fn: Mock(
        params=params_init, history=[], convergence_reason="test",
    )
    monkeypatch.setattr("pepsy.fitting.density.GradientOptimizer", opt)
    fit = DensityFit(1, n_steps=1, patches=(), contraction_opt="greedy", initial_guess="previous")
    state = (qtn.MPO_identity(2, dtype="complex128") if density_mpo
             else qtn.MPS_computational_state("00", dtype="complex128"))

    fit.solver_options = {"method": "trust-krylov"}
    fit.run(state)
    assert opt.call_args.kwargs["options"] == {"method": "trust-krylov", "ftol": 1e-12, "gtol": 1e-9}

    fit.solver_options = {"method": "trust-krylov", "ftol_rel": 0.0, "gtol": 1e-8}
    fit.run(state)
    assert opt.call_args.kwargs["options"] == {"method": "trust-krylov", "ftol_rel": 0.0, "gtol": 1e-8}


def _normalized(array):
    vector = np.asarray(array).reshape(-1)
    return vector / np.linalg.norm(vector)


def _density(vector, patch, length):
    suffix = tuple(i for i in range(length) if i not in patch)
    block = vector.reshape((2,) * length).transpose(patch + suffix)
    block = block.reshape(2 ** len(patch), -1)
    return block @ block.conj().T


@pytest.mark.parametrize("reference_max_bond", [None, 2], ids=["layered", "capped"])
def test_density_fit_scalar_patches_match_dense_torch_lbfgs(reference_max_bond, monkeypatch):
    torch = pytest.importorskip("torch")
    state = qtn.MPS_rand_state(5, 2, dtype="complex128", seed=98)
    step = qtn.MPO_rand(5, 2, dtype="complex128", seed=99)
    observable = qtn.MPO_rand(5, 2, dtype="complex128", seed=100)
    target = _normalized(step.to_dense() @ state.to_dense())
    for net in (state, step, observable):
        net.apply_to_arrays(torch.as_tensor)
    patches = ((4, 1), (2, 3, 4), (0, 1, 2, 3, 4))
    options = dict(patches=patches, initial_guess="previous", contraction_opt="greedy",
                   density_weight=2., global_weight=.4, observables=((observable, 1.3),),
                   n_steps=4, solver="torch-lbfgs",
                   solver_options={"max_iter": 2, "line_search_fn": "strong_wolfe"})
    run_options = dict(reference_max_bond=reference_max_bond, return_info=True)
    dense, dense_info = DensityFit(2, rdm_loss="dense", **options).run(state, step, **run_options)

    read = DensityFit._read_mps_densities

    def norm_only(candidate, supports, optimize):
        assert supports == ()
        return read(candidate, supports, optimize)

    contractions = set()
    contract = qtn.TensorNetwork.contract

    def record(network, tags=..., *args, **kwargs):
        if network.num_tensors in (6 * state.L, 8 * state.L):
            assert tags is all and not network.outer_inds()
            assert kwargs["optimize"] == "greedy"
            contractions.add(network.num_tensors // state.L)
        return contract(network, tags, *args, **kwargs)

    monkeypatch.setattr(DensityFit, "_read_mps_densities", staticmethod(norm_only))
    monkeypatch.setattr(qtn.TensorNetwork, "contract", record)
    scalar, info = DensityFit(2, **options).run(state, step, **run_options)
    assert contractions == {6, 8}
    assert scalar[0].data.dtype == torch.complex128
    vector = scalar.to_dense().numpy().ravel()
    expected = np.mean([np.linalg.norm(_density(vector, patch, 5) - _density(target, patch, 5)) ** 2
                        for patch in patches])
    assert info["density_error"] == pytest.approx(expected, rel=0., abs=1e-12)
    for key in ("initial_loss", "loss", "fidelity", "density_error", "observable_error"):
        assert info[key] == pytest.approx(dense_info[key], rel=0., abs=1e-11)
    assert info["loss"] < info["initial_loss"]
    np.testing.assert_allclose(scalar.to_dense().numpy(), dense.to_dense().numpy(), rtol=0., atol=1e-11)


def test_density_fit_scalar_cached_layout_reads_fresh_targets():
    pytest.importorskip("jax")
    state = qtn.MPS_rand_state(4, 2, dtype="complex128", seed=20)
    patch = (2, 0, 3)
    fit = DensityFit(2, patches=(patch,), rdm_loss="scalar", initial_guess="previous", n_steps=0,
                     contraction_opt="greedy", global_weight=0.)
    for seed, bond in ((21, 2), (22, 3), (23, 2)):
        step = qtn.MPO_rand(4, bond, dtype="complex128", seed=seed)
        fitted, info = fit.run(state, step, return_info=True)
        target = _normalized(step.to_dense() @ state.to_dense())
        vector = _normalized(fitted.to_dense())
        expected = np.linalg.norm(_density(vector, patch, 4) - _density(target, patch, 4)) ** 2
        assert info["density_error"] == pytest.approx(expected, rel=0., abs=1e-12)
        assert info["reused_loss_layout"] == (seed == 23)


def test_density_fit_jax_lbfgs_compiles_readouts_on_first_fit(monkeypatch):
    jax = pytest.importorskip("jax")
    from pepsy.fitting import density as module

    traces = {"target": 0, "candidate": 0}
    target_readout = module._target_readout
    loss_parts = module._loss_parts

    def track(function, name):
        def read(params, *args):
            if isinstance(next(iter(params.values())), jax.core.Tracer):
                traces[name] += 1
            return function(params, *args)

        return read

    def make_readout(*args, **kwargs):
        return track(target_readout(*args, **kwargs), "target")

    def make_parts(*args, **kwargs):
        parts, *other = loss_parts(*args, **kwargs)
        return track(parts, "candidate"), *other

    optimizer = Mock()
    optimizer.return_value.run.side_effect = lambda params_init, loss_fn: Mock(
        params=params_init, history=[], convergence_reason="test",
    )
    monkeypatch.setattr(module, "_target_readout", make_readout)
    monkeypatch.setattr(module, "_loss_parts", make_parts)
    monkeypatch.setattr(module, "GradientOptimizer", optimizer)

    state = qtn.MPS_rand_state(3, 2, dtype="complex64", seed=10)
    fit = DensityFit(2, patches=((0, 1),), solver="jax-lbfgs", n_steps=1,
                     initial_guess="previous", contraction_opt="greedy")
    for seed in (11, 12):
        step = qtn.MPO_rand(3, 2, dtype="complex64", seed=seed)
        fitted, info = fit.run(state, step, return_info=True)
        assert fitted[0].data.dtype == np.dtype("complex128")
        assert info["reused_loss_layout"] == (seed == 12)
        assert traces == {"target": 1, "candidate": 1}


def test_torch_lbfgs_reuses_replica_program_with_fresh_targets_and_weights(monkeypatch):
    from pepsy.fitting import density

    torch = pytest.importorskip("torch")
    state = qtn.MPS_rand_state(8, 2, dtype="complex128", seed=61)
    observable = qtn.MPO_product_operator([np.diag([1., -1.])] * state.L)
    state.apply_to_arrays(torch.as_tensor)
    observable.apply_to_arrays(torch.as_tensor)
    options = dict(
        patches=((1, 2), (3, 4), (5, 6)), initial_guess="previous", contraction_opt="greedy",
        n_steps=2, solver="torch-lbfgs", observables=((observable, .2),),
        solver_options={"lr": .4, "max_iter": 2, "line_search_fn": "strong_wolfe"},
    )
    fit = DensityFit(2, **options)
    builds = []
    trace = density._trace_replica_loss

    def record(*args):
        builds.append(True)
        return trace(*args)

    monkeypatch.setattr(density, "_trace_replica_loss", record)
    for seed, rank, weight, expected_builds in ((62, 3, 1., 1), (63, 2, 2., 2), (64, 3, .7, 2)):
        target = qtn.MPS_rand_state(8, rank, dtype="complex128", seed=seed)
        target.apply_to_arrays(torch.as_tensor)
        fit.density_weight = weight
        fitted, info = fit.run(state, global_target=target, return_info=True)
        dense, expected = DensityFit(2, density_weight=weight, rdm_loss="dense", **options).run(
            state, global_target=target, return_info=True,
        )
        assert len(builds) == expected_builds
        assert info["loss"] < info["initial_loss"]
        for key in ("initial_loss", "loss", "density_error", "observable_error", "fidelity"):
            assert info[key] == pytest.approx(expected[key], rel=0., abs=1e-11)
        torch.testing.assert_close(fitted.to_dense(), dense.to_dense(), rtol=0., atol=1e-11)


@pytest.mark.parametrize("batching", ["whole", "adaptive"])
@pytest.mark.parametrize("solver", ["torch-lbfgs", "dmrg"])
def test_density_fit_scalar_gate_batches_use_closed_cotengra_contractions(batching, solver, monkeypatch):
    import cotengra as ctg

    from pepsy.fitting._density_patch_batch import _PatchContractions
    from pepsy.fitting.density import _read_sweep_densities
    from pepsy.operators import CircuitLightCone

    torch = pytest.importorskip("torch")
    state = qtn.MPS_computational_state("000000", dtype="complex128")
    state.apply_to_arrays(torch.as_tensor)
    x = np.array([[0., 1.], [1., 0.]])
    half_x = np.cos(.2) * np.eye(2) - 1j * np.sin(.2) * x
    gates = [(half_x, (0,))]
    gates.extend((np.cos(angle) * np.eye(4) + 1j * np.sin(angle) * np.kron(x, x), sites)
                 for angle, sites in zip((.31, .42, .25), ((5, 0), (4, 1), (3, 2))))
    planner = ctg.GreedyOptimizer()
    options = dict(patches=((5, 0), (4, 1, 3), tuple(range(state.L))), initial_guess="previous",
                   contraction_opt=planner, n_steps=2, solver=solver)
    run_options = dict(gates=gates, reference_max_bond=4, reference_mode="direct", return_info=True)
    if batching == "whole":
        run_options["gate_batching"] = "whole"
    dense, dense_info = DensityFit(1, rdm_loss="dense", **options).run(state, **run_options)

    read = DensityFit._read_mps_densities

    def guard_dense_readout(readout):
        def norm_only(candidate, supports, optimize):
            assert supports == ()
            return readout(candidate, supports, optimize)
        return norm_only

    def reject_lightcone(*args, **kwargs):
        pytest.fail("Scalar gate fits should not form dense circuit RDMs.")

    closed_contractions = []
    contract = qtn.TensorNetwork.contract

    def record(network, tags=..., *args, **kwargs):
        if network.num_tensors == 4 * state.L:
            assert tags is all and not network.outer_inds()
            assert kwargs["optimize"] is planner
            closed_contractions.append(network.num_tensors)
        return contract(network, tags, *args, **kwargs)

    monkeypatch.setattr(DensityFit, "_read_mps_densities", staticmethod(guard_dense_readout(read)))
    monkeypatch.setattr("pepsy.fitting.density._read_sweep_densities", guard_dense_readout(_read_sweep_densities))
    monkeypatch.setattr(CircuitLightCone, "_from_prepared_gates", reject_lightcone)
    monkeypatch.setattr(_PatchContractions, "residuals", reject_lightcone)
    monkeypatch.setattr(qtn.TensorNetwork, "contract", record)
    scalar, info = DensityFit(1, **options).run(state, **run_options)

    assert closed_contractions
    if batching == "adaptive":
        assert len(info["batches"]) > 1
        assert info["gate_indices"] == dense_info["gate_indices"] == tuple(range(len(gates)))
        pairs = [(batch["fit"], dense_batch["fit"])
                 for batch, dense_batch in zip(info["batches"], dense_info["batches"], strict=True)]
    else:
        pairs = [(info, dense_info)]
    for scalar_fit, dense_fit in pairs:
        for key in ("initial_loss", "loss", "density_error", "fidelity"):
            assert scalar_fit[key] == pytest.approx(dense_fit[key], rel=0., abs=1e-10)
    fidelity = abs(np.vdot(scalar.to_dense().numpy(), dense.to_dense().numpy())) ** 2
    assert fidelity == pytest.approx(1., abs=1e-11)


def test_density_fit_scalar_gate_options_require_a_shared_reference():
    state = qtn.MPS_computational_state("00", dtype="complex128")
    gates = [(np.eye(2), (0,))]
    fit = DensityFit(1, rdm_loss="scalar", contraction_opt="greedy", n_steps=0)

    with pytest.raises(ValueError, match="requires an evolution MPO or a shared MPS reference"):
        fit.run(state, gates=gates, reference_rdms=False)
    _, info = fit.run(state, gates=gates, reference_rdms=True, reference_check_max_bond=8, return_info=True)
    assert info["reference_accuracy"]["infidelity"] == pytest.approx(0., abs=2e-12)
    assert info["reference_accuracy"]["density_error"] == pytest.approx(0., abs=2e-12)
    warmup = DensityFit(1, rdm_loss="scalar", warmup_sweeps=1, contraction_opt="greedy")
    with pytest.raises(ValueError, match="requires warmup_sweeps=0"):
        warmup.run(state, gates=(), gate_batching="adaptive")


@pytest.mark.parametrize("backend, traced", [("torch", False), ("torch", True), ("jax", True)])
def test_batched_replica_traces_match_loop_value_and_gradient(backend, traced, monkeypatch):
    from pepsy.backends.config import _ensure_dense_backend_dispatch
    from pepsy.fitting import _density_objective as objective

    state = qtn.MPS_rand_state(8, 2, dtype="complex128", seed=51)
    reference = qtn.MPS_rand_state(8, 3, dtype="complex128", seed=52)
    patches = ((1, 2), (3, 4), (6, 5))
    if backend == "torch":
        library = pytest.importorskip("torch")
        convert = library.as_tensor
        precision = nullcontext()
    else:
        library = pytest.importorskip("jax")
        convert = library.numpy.asarray
        precision = library.enable_x64()

    _ensure_dense_backend_dispatch(backend)
    with precision:
        for network in (state, reference):
            network.apply_to_arrays(convert)
        candidate_cores, candidate_shell = qtn.pack(state)
        fixed = objective._ReplicaWindows.from_state(reference, patches, "greedy")
        target_cores, unpack_target = fixed.pack()
        data = candidate_cores, target_cores, fixed.norm
        map_calls = []
        vmap = library.vmap

        def record(*args, **kwargs):
            map_calls.append(True)
            return vmap(*args, **kwargs)

        monkeypatch.setattr(library, "vmap", record)

        def loss(core, candidate_cores, target_cores, norm, *, batch):
            trial = qtn.unpack(candidate_cores, candidate_shell)
            trial[3].modify(data=core)
            windows = objective._ReplicaWindows.from_state(trial, patches, "greedy")
            target_windows = tuple(map(unpack_target(target_cores, norm).window, patches))
            pairs = tuple((windows.window(patch), target) for patch, target in zip(patches, target_windows))
            if batch:
                return sum(objective._replica_traces(pairs, "greedy", {}))
            return sum(objective._replica_trace(left, right, "greedy") for left, right in pairs)

        core = state[3].data
        if backend == "torch":
            core = core.detach().clone().requires_grad_()
            unbatched = loss(core, *data, batch=False)
            if traced:
                def batched_loss(params, *args):
                    return loss(params[0], *args, batch=True)

                batched = objective._trace_replica_loss(batched_loss, (core,), data)(data)((core,))
            else:
                batched = loss(core, *data, batch=True)
            values = [unbatched, batched]
            gradients = [library.autograd.grad(value, core)[0].detach().numpy() for value in values]
            values = [float(value.detach()) for value in values]
        else:
            unbatched, batched = [library.jit(library.value_and_grad(lambda x, b=batch: loss(x, *data, batch=b)))
                                 for batch in (False, True)]
            v1, g1 = unbatched(core)
            v2, g2 = batched(core)
            values, gradients = [v1, v2], [g1, g2]
    assert map_calls
    np.testing.assert_allclose(values[0], values[1], rtol=0., atol=2e-13)
    np.testing.assert_allclose(gradients[0], gradients[1], rtol=0., atol=2e-12)


def test_density_fit_local_only_accepts_batched_rdm_readouts():
    jnp = pytest.importorskip("jax.numpy")
    state = qtn.MPS_rand_state(4, 2, dtype="complex128", seed=57)
    mpo = qtn.MPO_rand(4, 2, dtype="complex128", seed=58)
    regions = ((0, 2), (1, 3))

    def batched_read(candidate, patches, optimize):
        vector = candidate.to_dense(optimize=optimize).ravel()
        norm = jnp.vdot(vector, vector).real
        matrices = [_density(vector, patch, 4) for patch in patches]
        return norm, jnp.stack(matrices) / norm

    fit = DensityFit(1, patches=regions, global_weight=0, n_steps=3, contraction_opt="greedy", rdm_loss="dense")
    fit._read_mps_densities = batched_read
    fitted, info = fit.run(state, mpo, return_info=True)

    vector = fitted.to_dense().ravel()
    target = _normalized(mpo.to_dense() @ state.to_dense())
    reference = np.mean([np.linalg.norm(_density(vector, p, 4) - _density(target, p, 4)) ** 2 for p in regions])
    np.testing.assert_allclose(info["loss"], reference, atol=1e-12)
    assert info["loss"] < info["initial_loss"]


def test_density_fit_matches_dense_reference_on_geometry_patches():
    pytest.importorskip("jax")
    state = qtn.MPS_rand_state(5, 3, dtype="complex128", seed=10)
    state.site_tag_id = "site{}"
    state.exponent = 1.5
    mpo = qtn.MPO_rand(5, 2, dtype="complex128", seed=11)
    mpo.exponent = -0.75
    operator = qtn.MPO_product_operator([np.array([[0, -1j], [1j, 0]])] * 5)
    patches = ((0, 1, 2), (4, 0, 2), (3, 4))
    source = state.to_dense().copy()
    step = mpo.to_dense().copy()
    target = _normalized(step @ source)

    global_weight, density_weight, observable_weight = .7, 6., 1.5
    fit = DensityFit(2, patches=patches, observables=[(operator, observable_weight)],
                     global_weight=global_weight, density_weight=density_weight, n_steps=8)
    fitted, info = fit.run(state, mpo, return_info=True)
    vector = fitted.to_dense().reshape(-1)
    density_error = np.mean([
        np.linalg.norm(_density(vector, patch, 5) - _density(target, patch, 5)) ** 2
        for patch in patches
    ])
    dense_op = operator.to_dense()
    evolved = step @ source
    reference = np.vdot(evolved, dense_op @ evolved) / np.vdot(evolved, evolved)
    observable_error = observable_weight * abs(np.vdot(vector, dense_op @ vector) - reference) ** 2
    fidelity = abs(np.vdot(target, vector)) ** 2

    assert fitted.max_bond() <= 2
    assert fitted.site_tag_id == state.site_tag_id
    assert isinstance(fitted[0].data, np.ndarray)
    np.testing.assert_allclose(np.linalg.norm(vector), 1, atol=1e-12)
    np.testing.assert_allclose(info["fidelity"], fidelity, atol=1e-12)
    np.testing.assert_allclose(info["density_error"], density_error, atol=1e-12)
    np.testing.assert_allclose(info["observable_error"], observable_error, atol=1e-12)
    np.testing.assert_allclose(
        info["loss"], global_weight * (1. - fidelity) + density_weight * density_error + observable_error,
        atol=1e-12,
    )
    assert info["loss"] < info["initial_loss"] - 1e-5
    np.testing.assert_array_equal(state.to_dense(), source)
    np.testing.assert_array_equal(mpo.to_dense(), step)


def test_density_fit_complex64_self_fidelity_stays_in_bounds():
    pytest.importorskip("jax")
    fit = DensityFit(4, initial_guess="previous", n_steps=0, contraction_opt="greedy")
    for seed in (0, 1, 3):
        state = qtn.MPS_rand_state(4, 4, dtype="complex64", seed=seed)
        _, info = fit.run(state, return_info=True)
        assert 1 - 2e-6 <= info["fidelity"] <= 1
        assert info["loss"] >= 0.


@pytest.mark.parametrize("density_mpo", [False, True])
def test_density_fit_single_precision_overlap_is_independent_of_input_scale(density_mpo):
    pytest.importorskip("jax")
    fit = DensityFit(1, initial_guess="previous", n_steps=0, contraction_opt="greedy")
    if density_mpo:
        source = np.diag(np.array([.8, .2], dtype=np.float32))
        reference = np.diag(np.array([.25, .75], dtype=np.float32))
        create = qtn.MPO_product_operator
        loss_key = "hilbert_schmidt_error"
        expected = np.linalg.norm(source - reference) ** 2
        scales = (1e-22, 1e22)
    else:
        source = np.array([1., .5], dtype=np.float32)
        source /= np.linalg.norm(source)
        reference = np.array([1., 0.], dtype=np.float32)
        create = qtn.MPS_product_state
        loss_key = "fidelity"
        expected = abs(np.vdot(source, reference)) ** 2
        scales = (1e-12, 1e12)

    for scale in scales:
        state = create([source * np.float32(scale)])
        target = create([reference * np.float32(scale)])
        result, info = fit.run(state, global_target=target, return_info=True)
        assert info[loss_key] == pytest.approx(expected, abs=2e-6)
        np.testing.assert_allclose(result.to_dense().reshape(source.shape), source, atol=2e-6)


@pytest.mark.parametrize("density_mpo", [False, True])
def test_evolution_mpo_bonds_can_share_source_physical_names(density_mpo):
    pytest.importorskip("jax")
    state = (qtn.MPO_product_operator([np.diag([1., 0.]), np.eye(2) / 2, np.diag([0., 1.])])
             if density_mpo else qtn.MPS_computational_state("001", dtype="complex128"))
    step = qtn.MPO_rand(3, 2, dtype="complex128", seed=21)
    step.upper_ind_id = "out{}"
    step.lower_ind_id = "in{}"
    physical = state.upper_ind(0) if density_mpo else state.site_ind(0)
    step.reindex_({step.bond(0, 1): physical})
    source = state.to_dense()
    operator = step.to_dense()
    target = operator @ source
    fit = DensityFit(4, patches=((2, 0), (1,)), n_steps=0, contraction_opt="greedy")

    result, info = fit.run(state, step, return_info=True)

    fitted = result.to_dense()
    if density_mpo:
        target = target @ operator.conj().T
        np.testing.assert_allclose(fitted, target / np.trace(target), atol=1e-12)
    else:
        assert abs(np.vdot(fitted, target / np.linalg.norm(target))) ** 2 == pytest.approx(1., abs=1e-12)
    assert info["density_error"] == pytest.approx(0., abs=1e-12)
    assert step.bond(0, 1) == physical


@pytest.mark.parametrize("method", ["L-BFGS-B", "trust-krylov"])
def test_density_fit_runs_multiple_higher_order_mpo_steps(method):
    pytest.importorskip("jax")
    x = np.array([[0., 1.], [1., 0.]])
    z = np.diag([1., -1.])
    h = FirstDegreeMPO.from_local_terms(4, [
        MPOProductTerm((0, 1), (x, x)),
        MPOProductTerm((1, 2), (x, x), coefficient=.5),
        MPOProductTerm((2, 3), (z, x)),
        MPOProductTerm((2,), (z,), coefficient=.2),
    ])
    o = FirstDegreeMPO.from_local_terms(4, [MPOProductTerm((0,), (z,))])
    rate = h.commutator(o).scale(1j)
    step = h.exp(-.35j, order=3)
    dense_step = step.to_mpo().to_dense()
    fit = DensityFit(1, observables=[(rate, .3)], density_weight=2,
                     n_steps=4, solver_options={"method": method})
    state = qtn.MPS_computational_state("0101", dtype="complex128")
    for i in range(2):
        if i:
            step = h.exp(-.27j, order=3)
            dense_step = step.to_mpo().to_dense()
            fit.density_weight = 64.
            fit.observables = ((rate.scale(-.5), 16.),)
        target = _normalized(dense_step @ state.to_dense())
        state, info = fit.run(state, step, return_info=True)
        fitted = state.to_dense().reshape(-1)
        assert state.max_bond() == 1
        assert info["history"]
        assert info["solver_reason"]
        assert info["reused_loss_layout"] == (i > 0)
        assert info["loss"] <= info["initial_loss"]
        np.testing.assert_allclose(info["fidelity"], abs(np.vdot(target, fitted)) ** 2, atol=1e-12)
        density_error = np.mean([
            np.linalg.norm(_density(fitted, patch, 4) - _density(target, patch, 4)) ** 2
            for patch in ((0, 1, 2), (1, 2, 3))
        ])
        np.testing.assert_allclose(info["density_error"], density_error, atol=1e-12)
        operator, weight = fit.observables[0]
        dense_op = operator.to_mpo().to_dense()
        observable_error = weight * abs(np.vdot(fitted, dense_op @ fitted)
                                        - np.vdot(target, dense_op @ target)) ** 2
        np.testing.assert_allclose(info["observable_error"], observable_error, atol=1e-12)
        np.testing.assert_allclose(info["loss"], 1 - info["fidelity"] +
                                   fit.density_weight * density_error + observable_error,
                                   atol=1e-12)


@pytest.mark.parametrize("method, dtype, expected", [
    ("L-BFGS-B", "auto", "complex128"),
    ("L-BFGS-B", None, "complex64"),
    ("L-BFGS-B", "complex64", "complex64"),
    ("trust-ncg", "auto", "complex64"),
])
def test_density_fit_torch_preserves_backend_and_fixed_rank(method, dtype, expected):
    torch = pytest.importorskip("torch")
    state = qtn.MPS_rand_state(4, 3, dtype="complex64", seed=95)
    state.apply_to_arrays(torch.as_tensor)
    mpo = qtn.MPO_rand(4, 2, dtype="complex64", seed=3)
    fitted, info = DensityFit(2, n_steps=5, solver_options={"method": method}, dtype=dtype).run(
        state, mpo, return_info=True,
    )

    assert fitted[0].data.dtype == getattr(torch, expected)
    assert getattr(fitted[0].data, "device", None) == getattr(state[0].data, "device", None)
    assert fitted.max_bond() <= 2
    assert info["loss"] < info["initial_loss"]
    norm = fitted.to_dense().norm()
    torch.testing.assert_close(norm, norm.new_tensor(1.0))


def test_density_fit_recovers_global_fidelity_within_local_budget():
    pytest.importorskip("jax")
    state = qtn.MPS_rand_state(5, 3, dtype="complex128", seed=10)
    mpo = qtn.MPO_rand(5, 2, dtype="complex128", seed=11)
    fitted, info = DensityFit(
        2, density_weight=64, local_slack=.05, n_steps=16, contraction_opt="greedy",
    ).run(state, mpo, return_info=True)

    target = _normalized(mpo.to_dense() @ state.to_dense())
    vector = fitted.to_dense().ravel()
    error = np.mean([
        np.linalg.norm(_density(vector, patch, 5) - _density(target, patch, 5)) ** 2
        for patch in [(0, 1, 2), (1, 2, 3), (2, 3, 4)]
    ])
    np.testing.assert_allclose(info["density_error"], error, atol=1e-12)
    np.testing.assert_allclose(info["fidelity"], abs(np.vdot(target, vector)) ** 2, atol=1e-12)
    assert fitted.max_bond() <= 2
    assert info["local_reference_density_error"] < info["initial_density_error"]
    assert info["density_error"] <= info["local_density_limit"]
    assert info["fidelity"] > info["local_reference_fidelity"] + 1e-6


@pytest.mark.parametrize("length", [1, 3])
def test_density_fit_baseline_handles_orthogonal_step(length):
    pytest.importorskip("jax")
    state = qtn.MPS_computational_state("0" * length)
    mpo = qtn.MPO_product_operator([np.array([[0., 1.], [1., 0.]])] * length)

    fitted, info = DensityFit(1, n_steps=0).run(state, mpo, return_info=True)

    reference = qtn.MPS_computational_state("1" * length)
    np.testing.assert_allclose(fitted.to_dense(), reference.to_dense(), atol=1e-12)
    assert info["loss"] == info["initial_loss"]
    assert info["history"] == []


@pytest.mark.parametrize(("backend", "block_elements"), [("jax", 4), ("jax", 4096), ("torch", 4)],
                         ids=["jax-sliced", "jax-single-block", "torch-sliced"])
def test_density_fit_scalar_bounds_resolve_small_rdm_errors(monkeypatch, backend, block_elements):
    library = pytest.importorskip(backend)
    from pepsy.fitting import _density_objective

    monkeypatch.setattr(_density_objective, "_RDM_RESIDUAL_BLOCK_ELEMENTS", block_elements)
    theta = 1e-4
    state = qtn.MPS_computational_state("000", dtype="complex64")
    solver = {}
    if backend == "torch":
        state.apply_to_arrays(library.as_tensor)
        solver = dict(solver="torch-lbfgs", dtype="complex64", ftol=0.,
                      solver_options={"lr": 1e-4, "max_iter": 4, "line_search_fn": "strong_wolfe"})
    c, s = np.cos(theta), np.sin(theta)
    rotation = np.array([[c, -s], [s, c]], dtype="complex64")
    identity = np.eye(2, dtype="complex64")
    mpo = qtn.MPO_product_operator((rotation, identity, identity))
    patch = (2, 0)
    fit = DensityFit(1, patches=(patch,), initial_guess="previous", global_weight=0.,
                     density_tolerance=1e-12, n_steps=0, contraction_opt="greedy", **solver)

    with pytest.raises(RuntimeError, match=r"Patch error=2e-08"):
        fit.run(state, mpo)

    fit.n_steps = 100
    fitted, info = fit.run(state, mpo, return_info=True)
    target = _normalized(np.asarray(mpo.to_dense(), dtype=np.complex128) @ np.asarray(state.to_dense()))
    vector = _normalized(np.asarray(fitted.to_dense(), dtype=np.complex128))
    error = np.linalg.norm(_density(vector, patch, state.L) - _density(target, patch, state.L))**2
    assert info["constraints_met"]
    assert error <= fit.density_tolerance
    assert info["density_error"] == pytest.approx(error, abs=1e-13)


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_density_fit_meets_fixed_and_post_step_expectation_bounds(backend):
    library = pytest.importorskip(backend)
    state = qtn.MPS_computational_state("00", dtype="complex128")
    if backend == "torch":
        state.apply_to_arrays(library.as_tensor)
    step = qtn.MPO_identity(2, dtype="complex128")
    identity, x = np.eye(2), np.array([[0., 1.], [1., 0.]])
    energy = qtn.MPO_product_operator([x, identity])
    energy.exponent = np.log10(2.)
    observable = qtn.MPO_product_operator([identity, x])
    fit = DensityFit(1, density_tolerance=.1, expectation_constraints=[
        (energy, .2, .01), (observable, None, .01),
    ], contraction_opt="greedy")

    fitted, info = fit.run(state, step, return_info=True)

    assert info["constraints_met"]
    assert info["density_error"] <= .1
    vector = np.asarray(fitted.to_dense()).ravel()
    for op, reference, error in zip((energy, observable), (.2, 0.), info["expectation_errors"]):
        value = np.vdot(vector, op.to_dense() @ vector).real
        assert abs(value - reference) <= .01
        assert error == pytest.approx(abs(value - reference))
    impossible = DensityFit(1, expectation_constraints=[(energy, 3., .01)], n_steps=3)
    with pytest.raises(RuntimeError, match="no feasible fit"):
        impossible.run(state, step)


def _reduced_operator(matrix, patch, length):
    other = tuple(i for i in range(length) if i not in patch)
    order = patch + other
    axes = order + tuple(i + length for i in order)
    retained, traced = 2 ** len(patch), 2 ** len(other)
    view = matrix.reshape((2,) * (2 * length)).transpose(axes)
    return np.trace(view.reshape(retained, traced, retained, traced), axis1=1, axis2=3)


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_density_mpo_fits_explicit_ordered_rdms_with_refinement(backend):
    lib = pytest.importorskip(backend)
    seed = qtn.MPO_identity(4, dtype="complex128")
    original = seed.to_dense()
    if backend == "torch":
        seed.apply_to_arrays(lib.as_tensor)
    short = ((2, 0), (1,), (3, 1))
    large = ((3, 0, 2), (3, 2, 1))
    fit = DensityFit(2, patches=short, local_slack=0., n_steps=7, refine_patches=large, refine_steps=5,
                     contraction_opt="greedy", solver_options={"method": "trust-ncg"})
    rng = np.random.default_rng(42)
    for i in range(2):
        vectors = rng.normal(size=(16, 3)) + 1j * rng.normal(size=(16, 3))
        target = vectors @ vectors.conj().T
        target /= np.trace(target)
        rdms = {p: _reduced_operator(target, p, 4) for p in (*short, *large)}
        result, info = fit.run(seed, rdm_targets=rdms, return_info=True)
        matrix = np.asarray(result.to_dense())
        assert result.max_bond() <= 2
        assert "hilbert_schmidt_error" not in info
        assert info["reused_loss_layout"] == (i > 0)
        np.testing.assert_allclose(matrix, matrix.conj().T, atol=1e-12)
        np.testing.assert_allclose(np.trace(matrix), 1., atol=1e-12)
        short_error = np.mean([np.linalg.norm(_reduced_operator(matrix, p, 4) - rdms[p])**2 for p in short])
        large_error = np.mean([np.linalg.norm(_reduced_operator(matrix, p, 4) - rdms[p])**2 for p in large])
        assert info["density_error"] == pytest.approx(short_error, abs=1e-12)
        assert info["refinement_error"] == pytest.approx(large_error, abs=1e-12)
        assert info["density_error"] <= info["local_density_limit"] + 1e-12
        assert info["refinement_error"] <= info["local_reference_refinement_error"] + 1e-12
        assert info["density_error"] < info["initial_density_error"]
    np.testing.assert_array_equal(np.asarray(seed.to_dense()), original)


def test_density_mpo_explicit_rdms_validate_coverage_and_normalization():
    pytest.importorskip("jax")
    seed = qtn.MPO_identity(2)
    fit = DensityFit(2, patches=[(1,)], local_slack=0., refine_steps=0)
    with pytest.raises(ValueError, match="map each configured patch"):
        fit.run(seed, rdm_targets={(0,): np.eye(2) / 2})
    with pytest.raises(ValueError, match="trace one"):
        fit.run(seed, rdm_targets={(1,): np.eye(2)})


@pytest.mark.parametrize("backend,method", [
    ("jax", "trust-krylov"), ("torch", "trust-ncg"),
    ("jax", "L-BFGS-B"), ("torch", "L-BFGS-B"),
])
def test_density_mpo_solver_matches_dense_reference(backend, method):
    library = pytest.importorskip(backend)
    if backend == "jax":
        context = library.enable_x64()
        convert = library.numpy.asarray
    else:
        from contextlib import nullcontext

        context = nullcontext()
        convert = library.as_tensor
    y = np.array([[0, -1j], [1j, 0]])
    mixed = np.eye(2) / 2 + .15 * y
    state = qtn.MPO_product_operator([mixed, mixed.conj(), mixed], site_tag_id="rho{}",
                                     upper_ind_id="ket{}", lower_ind_id="bra{}")
    state[0].add_tag("left boundary")
    state.exponent = .5
    source = state.to_dense()
    patches = ((2, 0), (0, 1), (1,))
    fit = DensityFit(1, patches=patches, density_weight=3., n_steps=12, contraction_opt="greedy",
                     solver_options={"method": method})

    with context:
        state.apply_to_arrays(convert)
        for i in range(2 if backend == "jax" else 1):
            step = qtn.MPO_rand(3, 2, dtype="complex128", seed=47 + i)
            step.exponent = -.4
            observable = qtn.MPO_product_operator([np.eye(2), y, (1j + i) * y + np.eye(2)])
            observable.exponent = .3
            fit.observables = ((observable, 2. + i),)
            propagated = step.to_dense() @ source @ step.to_dense().conj().T
            target = propagated / np.trace(propagated)

            fitted, info = fit.run(state, step, return_info=True)
            assert isinstance(fitted, qtn.MatrixProductOperator)
            assert type(fitted[0].data) is type(state[0].data)
            assert fitted[0].data.dtype == state[0].data.dtype
            if backend == "torch":
                assert fitted[0].data.device == state[0].data.device
            assert fitted.max_bond() == 1
            assert fitted.site_tag_id == "rho{}"
            assert fitted.upper_ind_id == "ket{}"
            assert fitted.lower_ind_id == "bra{}"
            assert "left boundary" in fitted[0].tags
            assert info["history"] and info["solver_reason"]
            assert info["loss"] < info["initial_loss"] - 1e-6
            assert info["reused_loss_layout"] == (i > 0)
            dense = np.asarray(fitted.to_dense())
            np.testing.assert_allclose(dense, dense.conj().T, atol=1e-12)
            np.testing.assert_allclose(np.trace(dense), 1., atol=1e-12)
            delta = dense - target
            density_error = np.mean([np.linalg.norm(_reduced_operator(delta, p, 3)) ** 2 for p in patches])
            observable_error = (2. + i) * abs(np.trace(observable.to_dense() @ delta)) ** 2
            assert info["hilbert_schmidt_error"] == pytest.approx(np.linalg.norm(delta) ** 2, abs=1e-12)
            assert info["density_error"] == pytest.approx(density_error, abs=1e-12)
            assert info["observable_error"] == pytest.approx(observable_error, abs=1e-12)
            assert info["loss"] == pytest.approx(np.linalg.norm(delta) ** 2 + 3. * density_error + observable_error)
            np.testing.assert_allclose(np.asarray(state.to_dense()), source, atol=1e-15)


def test_density_mpo_direct_single_site():
    pytest.importorskip("jax")
    matrix = np.array([[2., -.2j, .3], [.2j, 1., 0.], [.3, 0., 4.]])
    state = qtn.MPO_product_operator([matrix])
    fitted, info = DensityFit(1, density_weight=0).run(state, return_info=True)

    assert isinstance(fitted[0].data, np.ndarray)
    np.testing.assert_allclose(fitted.to_dense(), matrix / 7., atol=1e-12)
    assert info["hilbert_schmidt_error"] == pytest.approx(0., abs=1e-12)
    assert info["solver_reason"]
    traceless = qtn.MPO_product_operator([np.diag([1., 0., -1.])])
    with pytest.raises(ValueError, match="positive trace"):
        DensityFit(1).run(traceless)


def test_density_mpo_without_active_loss_skips_the_solver():
    torch = pytest.importorskip("torch")
    state = qtn.MPO_identity(2, dtype="float64")
    state.apply_to_arrays(torch.as_tensor)
    fit = DensityFit(1, density_weight=0., global_weight=0., contraction_opt="greedy")

    result, info = fit.run(state, return_info=True)

    torch.testing.assert_close(result.to_dense(), torch.eye(4, dtype=torch.complex128) / 4.)
    assert info["loss"] == 0.
    assert info["history"] == []
    assert info["solver_reason"] is None


def test_density_mpo_meets_patch_and_expectation_bounds():
    pytest.importorskip("jax")
    zero = np.diag([1., 0.])
    state = qtn.MPO_product_operator([zero, zero])
    x = np.array([[0., 1.], [1., 0.]])
    op = qtn.MPO_product_operator([(1. + 1j) * x, np.eye(2)])
    reference = .2 + .2j
    fit = DensityFit(1, density_tolerance=.1, expectation_constraints=[(op, reference, .01)],
                     solver_options={"method": "trust-krylov"}, contraction_opt="greedy")

    fitted, info = fit.run(state, return_info=True)

    error = abs(np.trace(op.to_dense() @ fitted.to_dense()) - reference)
    assert info["constraints_met"] and info["history"]
    assert info["density_error"] <= .1
    assert error <= .01
    assert info["expectation_errors"] == pytest.approx((error,))


@pytest.mark.parametrize("density_mpo", [False, True])
def test_per_patch_bound_rejects_a_seed_with_feasible_mean(density_mpo):
    torch = pytest.importorskip("torch")
    zero = torch.tensor([1., 0.], dtype=torch.complex128)
    if density_mpo:
        projector = torch.diag(zero)
        mixed = torch.diag(torch.tensor([.8, .2], dtype=torch.complex128))
        initial = qtn.MPO_product_operator([projector, projector])
        target = qtn.MPO_product_operator([projector, mixed])
    else:
        rotated = torch.tensor([np.sqrt(.96), .2], dtype=torch.complex128)
        initial = qtn.MPS_product_state([zero, zero])
        target = qtn.MPS_product_state([zero, rotated])
    options = dict(patches=((0,), (1,)), density_tolerance=.05, n_steps=0,
                   initial_guess="previous", contraction_opt="greedy")
    _, info = DensityFit(1, **options).run(initial, global_target=target, return_info=True)
    assert info["density_error"] == pytest.approx(.04)
    with pytest.raises(RuntimeError, match=r"Patch error=0\.08"):
        DensityFit(1, density_tolerance_mode="per_patch", **options).run(initial, global_target=target)


def test_density_mpo_warm_start_recovers_discarded_trace_sector():
    pytest.importorskip("jax")
    x = np.array([[0., 1.], [1., 0.]])
    mixed = qtn.MPO_product_operator([np.eye(2) / 2] * 2)
    state = mixed + qtn.MPO_product_operator([x, x])
    fitted, info = DensityFit(1, n_steps=0, contraction_opt="greedy").run(state, return_info=True)

    assert fitted.max_bond() == 1
    np.testing.assert_allclose(fitted.to_dense(), mixed.to_dense(), atol=1e-12)
    assert info["hilbert_schmidt_error"] == pytest.approx(4.)


def test_density_mpo_previous_seed_is_independent_of_target_scale():
    pytest.importorskip("jax")
    state = qtn.MPO_product_operator([np.diag([1., 0.])] * 2)
    flip = qtn.MPO_product_operator([np.fliplr(np.eye(2))] * 2)
    fit = DensityFit(1, n_steps=0, initial_guess="previous", contraction_opt="greedy")

    for step in (flip, 1e10 * flip):
        result, info = fit.run(state, step, return_info=True)
        np.testing.assert_allclose(result.to_dense(), state.to_dense(), atol=1e-12)
        assert info["initial_density_error"] == pytest.approx(2.)


@pytest.mark.parametrize("density_mpo", [False, True])
def test_density_fit_can_start_from_previous_state(density_mpo):
    pytest.importorskip("jax")
    zero = np.diag([1., 0.])
    state = qtn.MPO_product_operator([zero, zero]) if density_mpo else qtn.MPS_computational_state("00")
    x = np.array([[0., 1.], [1., 0.]])
    step = qtn.MPO_product_operator([x, x])
    fitted, info = DensityFit(1, local_slack=0., initial_guess="previous", n_steps=0).run(
        state, step, return_info=True,
    )

    np.testing.assert_allclose(fitted.to_dense(), state.to_dense(), atol=1e-12)
    assert info["density_error"] == pytest.approx(2.)
    assert info["local_density_limit"] == info["local_reference_density_error"]
    assert info["history"] == info["refinement_history"] == []


@pytest.mark.parametrize("backend", ["numpy", "torch"])
@pytest.mark.parametrize("adjoint", [False, True])
def test_density_mpo_sandwich_direction_and_backend(backend, adjoint):
    rho = np.array([[.7, .15j], [-.15j, .3]], dtype=np.complex128)
    unitary = np.array([[1., -1j], [1., 1j]]) / np.sqrt(2.)
    state = qtn.MPO_product_operator([rho], upper_ind_id="ket{}", lower_ind_id="bra{}")
    gate = qtn.MPO_product_operator([unitary], site_tag_id="gate{}")
    if backend == "torch":
        torch = pytest.importorskip("torch")
        for mpo in (state, gate):
            mpo.apply_to_arrays(torch.as_tensor)

    fitted = DensityFit(1, n_steps=0, solver="dmrg", contraction_opt="greedy").run(state, gate, adjoint=adjoint)
    assert type(fitted[0].data) is type(state[0].data)
    assert fitted[0].data.dtype == state[0].data.dtype
    assert fitted[0].data.device == state[0].data.device
    if adjoint:
        unitary = unitary.conj().T
    np.testing.assert_allclose(fitted.to_dense(), unitary @ rho @ unitary.conj().T, atol=1e-12)


@pytest.mark.parametrize("backend,slack", [("jax", 0.), ("torch", .02)])
def test_density_fit_refines_larger_connected_patches_with_a_local_bound(backend, slack):
    library = pytest.importorskip(backend)
    step = qtn.MPO_rand(4, 2, dtype="complex128", seed=11)
    w = step.to_dense()
    lattice = ClusterLattice.square(2, 2)
    if backend == "jax":
        state = qtn.MPS_rand_state(4, 2, dtype="complex128", seed=10)
        vector = _normalized(w @ state.to_dense())
        target = np.outer(vector, vector.conj())
    else:
        rng = np.random.default_rng(10)
        a = rng.normal(size=(16, 16)) + 1j * rng.normal(size=(16, 16))
        rho = a @ a.conj().T
        state = qtn.MatrixProductOperator.from_dense(rho, dims=[2] * 4)
        state.apply_to_arrays(library.as_tensor)
        target = w @ rho @ w.conj().T
        target /= np.trace(target)
    before = np.asarray(state.to_dense()).copy()
    fit = DensityFit(
        2, initial_guess="previous", patch_size=1, local_slack=slack, refine_patch_size=2,
        refine_steps=0, lattice=lattice, n_steps=7, solver_options={"method": "trust-krylov"},
        contraction_opt="greedy",
    )
    _, local = fit.run(state, step, return_info=True)
    fit.refine_steps = 16
    fitted, info = fit.run(state, step, return_info=True)

    dense = np.asarray(fitted.to_dense())
    if backend == "jax":
        dense = np.outer(dense.ravel(), dense.ravel().conj())
    else:
        assert fitted[0].data.dtype == library.complex128
        np.testing.assert_allclose(dense, dense.conj().T, atol=1e-12)
        np.testing.assert_allclose(np.trace(dense), 1., atol=1e-12)
    assert fitted.max_bond() <= 2
    assert local["refinement_history"] == []
    assert info["local_reference_density_error"] == pytest.approx(local["density_error"], abs=1e-12)
    assert info["local_reference_density_error"] < info["initial_density_error"]
    assert info["density_error"] <= info["local_density_limit"]
    assert info["refinement_error"] < info["local_reference_refinement_error"] - 1e-6
    assert info["refinement_history"] and info["refinement_solver_reason"]
    delta = dense - target
    local_error = np.mean([np.linalg.norm(_reduced_operator(delta, (i,), 4)) ** 2 for i in range(4)])
    lattice_edges = ((0, 1), (2, 3), (0, 2), (1, 3))
    refine_error = np.mean([np.linalg.norm(_reduced_operator(delta, edge, 4)) ** 2 for edge in lattice_edges])
    assert info["density_error"] == pytest.approx(local_error, abs=1e-12)
    assert info["refinement_error"] == pytest.approx(refine_error, abs=1e-12)
    np.testing.assert_allclose(np.asarray(state.to_dense()), before, atol=1e-14)


@pytest.mark.parametrize("backend,solver", [("torch", "mma"), ("jax", "mma-ccsaq"), ("jax", "cobyla")])
def test_nlopt_refinement_skips_gradients_on_value_only_trials(backend, solver, monkeypatch):
    nlopt = pytest.importorskip("nlopt")
    library = pytest.importorskip(backend)
    from pepsy.fitting import _density_refine as refinement

    convert = library.as_tensor if backend == "torch" else library.numpy.asarray
    initial = {"x": convert(np.array([0., 0.]))}
    host_problem = refinement._host_problem
    calls = []
    optimizers = []
    optimizer = nlopt.opt

    def record_optimizer(*args):
        opt = optimizer(*args)
        optimizers.append(opt)
        return opt

    def count_calls(*args):
        host = host_problem(*args)
        value, value_and_grad = host.value, host.value_and_grad
        evaluated = {"value": [], "gradient": []}
        calls.append(evaluated)

        def evaluate_only(x):
            evaluated["value"].append(tuple(x))
            return value(x)

        def differentiate(x):
            evaluated["gradient"].append(tuple(x))
            return value_and_grad(x)

        host.value, host.value_and_grad = evaluate_only, differentiate
        return host

    monkeypatch.setattr(refinement, "_host_problem", count_calls)
    monkeypatch.setattr(nlopt, "opt", record_optimizer)
    result, history, _, method = refinement._refine_density_fit(
        initial, lambda params: ((params["x"] - 1.) ** 2).sum(),
        ((lambda params: (params["x"] ** 2).sum(), .5),), n_steps=60, method=solver,
        options={"inner_gradients": False},
    )

    assert method == solver
    algorithms = [opt.get_algorithm() for opt in optimizers]
    assert algorithms == {
        "mma": [nlopt.LD_MMA],
        "mma-ccsaq": [nlopt.LD_MMA, nlopt.LD_CCSAQ],
        "cobyla": [nlopt.LN_COBYLA],
    }[solver]
    assert len(history) <= 60
    x = np.asarray(result["x"])
    assert x @ x <= .5
    np.testing.assert_allclose(x, [.5, .5], atol=2e-4, rtol=0.)
    for evaluated in calls:
        assert bool(evaluated["gradient"]) == (solver != "cobyla")
        assert set(evaluated["value"]) - set(evaluated["gradient"])


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_mps_gauss_newton_product_matches_dense_residual_jacobian(backend, request):
    library = pytest.importorskip(backend)
    from pepsy.backends.config import _ensure_dense_backend_dispatch
    from pepsy.fitting._density_objective import _global_fidelity_kernel, _norm_and_densities, _rdm_kernel
    from pepsy.fitting._density_refine import _gauss_newton_product
    from pepsy.solvers.gradient import _LossWithData, _host_problem, _param_ordered_items

    _ensure_dense_backend_dispatch(backend)
    if backend == "jax":
        precision = library.enable_x64()
        precision.__enter__()
        request.addfinalizer(lambda: precision.__exit__(None, None, None))

    state = qtn.MPS_rand_state(3, 2, dtype="complex128", seed=70, normalize=True)
    step = qtn.MPO_rand(3, 2, dtype="complex128", seed=71)
    target = step.apply(state, compress=False)
    target_vector = np.asarray(target.to_dense()).ravel()
    target_norm = np.linalg.norm(target_vector)
    target_vector /= target_norm
    convert = library.as_tensor if backend == "torch" else library.numpy.asarray
    state.apply_to_arrays(convert)
    target.apply_to_arrays(convert)
    initial, skeleton = qtn.pack(state)
    reference, reference_skeleton = qtn.pack(target)
    weight = .7
    kernel = _LossWithData(_global_fidelity_kernel(skeleton, reference_skeleton, "greedy"),
                           (reference, convert(np.array(target_norm**2)), weight))
    items = _param_ordered_items(initial) if backend == "torch" else list(initial.items())
    problem = _host_problem(items, lambda params: kernel.function(params, params, *kernel.data))
    patches = ((2, 0), (1,))
    patch_kernel = _LossWithData(_rdm_kernel(skeleton, patches, "greedy", _norm_and_densities), ())

    def residual(vector):
        problem.assign(vector)
        candidate = qtn.unpack({key: value.detach() for key, value in problem.params.items()}
                               if backend == "torch" else problem.params, skeleton)
        normalized = np.asarray(candidate.to_dense()).ravel()
        normalized = normalized / np.linalg.norm(normalized)
        projected = normalized - target_vector * np.vdot(target_vector, normalized)
        rdms = np.concatenate([_density(normalized, patch, 3).ravel() for patch in patches])
        return np.concatenate((np.sqrt(weight) * projected, rdms / np.sqrt(len(patches))))

    basis = np.eye(problem.x0.size)
    eps = 1e-6
    jac = np.stack([(residual(problem.x0 + eps * e) - residual(problem.x0 - eps * e)) / (2 * eps)
                    for e in basis], axis=1)
    direction = np.random.default_rng(72).normal(size=problem.x0.size)
    for model, derivative in ((kernel, jac[:8]), (patch_kernel, jac[8:])):
        product = _gauss_newton_product(problem, model, backend == "torch")
        expected = (derivative.conj().T @ (derivative @ direction)).real
        np.testing.assert_allclose(product(problem.x0, direction), expected, atol=5e-9, rtol=1e-7)


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_density_fit_gauss_newton_refines_mps_within_zero_slack(backend):
    library = pytest.importorskip(backend)
    state = qtn.MPS_rand_state(4, 2, dtype="complex128", seed=10)
    step = qtn.MPO_rand(4, 2, dtype="complex128", seed=11)
    target = _normalized(step.to_dense() @ state.to_dense())
    if backend == "torch":
        state.apply_to_arrays(library.as_tensor)
    patches = ((0,), (2,), (3, 1))
    fit = DensityFit(2, initial_guess="previous", patches=patches, local_slack=0., n_steps=4,
                     refine_steps=20, refine_solver="gauss-newton", contraction_opt="greedy",
                     solver_options={"method": "L-BFGS-B"})
    result, info = fit.run(state, step, return_info=True)
    vector = _normalized(np.asarray(result.to_dense()).ravel())
    error = np.mean([np.linalg.norm(_density(vector, patch, 4) - _density(target, patch, 4)) ** 2
                     for patch in patches])
    assert info["refinement_solver"] == "gauss-newton"
    assert info["refinement_accepted"]
    assert info["refinement_error"] < info["local_reference_refinement_error"]
    assert error <= info["local_density_limit"]
    assert info["density_error"] == pytest.approx(error, abs=1e-12)
    assert info["fidelity"] == pytest.approx(abs(np.vdot(target, vector)) ** 2, abs=1e-12)
    assert result.max_bond() == 2


def test_density_fit_uses_the_full_connected_three_site_cover():
    pytest.importorskip("jax")
    state = qtn.MPS_rand_state(6, 2, dtype="complex128", seed=61)
    step = qtn.MPO_rand(6, 2, dtype="complex128", seed=17)
    target = _normalized(step.to_dense() @ state.to_dense())
    fitted, info = DensityFit(
        2, patch_size=3, lattice=ClusterLattice.square(2, 3), initial_guess="previous",
        n_steps=0, contraction_opt="greedy",
    ).run(state, step, return_info=True)

    vector = fitted.to_dense().ravel()
    patches = ((0, 1, 2), (3, 4, 5), (0, 1, 3), (0, 1, 4), (1, 2, 4),
               (1, 2, 5), (0, 3, 4), (1, 3, 4), (1, 4, 5), (2, 4, 5))
    error = np.mean([np.linalg.norm(_density(vector, patch, 6) - _density(target, patch, 6)) ** 2
                     for patch in patches])
    assert info["density_error"] == pytest.approx(error, abs=1e-12)


@pytest.mark.parametrize("backend", ["jax", "torch"])
@pytest.mark.parametrize("density_mpo", [False, True])
def test_density_fit_one_site_warmup_improves_exact_patch_error(backend, density_mpo):
    library = pytest.importorskip(backend)
    step = qtn.MPO_rand(4, 2, dtype="complex128", seed=3)
    w = step.to_dense()
    if density_mpo:
        mixed = np.array([[.66, .17j], [-.17j, .34]])
        state = .67 * qtn.MPO_product_operator([mixed] * 4)
        state += .33 * qtn.MPO_product_operator([mixed.conj()] * 4)
        target = w @ state.to_dense() @ w.conj().T
        target /= np.trace(target)
    else:
        state = qtn.MPS_rand_state(4, 2, dtype="complex128", seed=5)
        vector = _normalized(w @ state.to_dense())
        target = np.outer(vector, vector.conj())
    before = state.to_dense().copy()
    if backend == "torch":
        state.apply_to_arrays(library.as_tensor)
    patches = ((2, 0), (1, 2, 3))
    fit = DensityFit(2, patches=patches, initial_guess="previous", local_slack=0.,
                     n_steps=0, warmup_sweeps=2, contraction_opt="greedy")

    fitted, info = fit.run(state, step, return_info=True)

    assert fitted.max_bond() == state.max_bond() == 2
    assert fitted[0].data.dtype == state[0].data.dtype
    assert info["history"] == []
    before_warmup, forward_error, reverse_error = info["warmup_density_errors"]
    assert reverse_error < forward_error < before_warmup
    dense = np.asarray(fitted.to_dense())
    if density_mpo:
        np.testing.assert_allclose(dense, dense.conj().T, atol=1e-12)
        np.testing.assert_allclose(np.trace(dense), 1., atol=1e-12)
    else:
        np.testing.assert_allclose(np.linalg.norm(dense), 1., atol=1e-12)
        dense = np.outer(dense.ravel(), dense.ravel().conj())
    error = np.mean([np.linalg.norm(_reduced_operator(dense - target, patch, 4)) ** 2 for patch in patches])
    assert info["density_error"] == pytest.approx(error, abs=1e-12)
    assert reverse_error == pytest.approx(error, abs=1e-12)
    np.testing.assert_allclose(np.asarray(state.to_dense()), before, atol=1e-14)

    if backend == "jax" and not density_mpo:
        fit.n_steps = 4
        fit.refine_steps = 0
        fit.solver_options = {"method": "trust-krylov"}
        _, polished = fit.run(state, step, return_info=True)
        assert polished["initial_density_error"] == pytest.approx(reverse_error, abs=1e-12)
        assert polished["history"] and polished["solver_reason"]
        assert polished["density_error"] < polished["initial_density_error"]
