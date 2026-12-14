"""Independent local and global targets on small 2D MPS circuits."""

import sys

import autoray as ar
import cotengra as ctg
import numpy as np
import pytest
import quimb.tensor as qtn

from _mps_test_helpers import _assert_canonical_center, _dense_qubit_rdm as _rdm, _evolve_dense_qubits as _evolve

from pepsy.fitting import DensityFit
from pepsy.fitting._density_window import _WindowRDMs
from pepsy.operators import CircuitLightCone, ClusterLattice, IsingLightCone
from pepsy.optimizers import DmtOptimizer
from pepsy.optimizers.mps import MpsOptimizer, build_mps_reference
from pepsy.tensors import OneDMap

pytestmark = pytest.mark.mps


def _circuit():
    rng = np.random.default_rng(23)
    gates = []
    # A 2x3 physical graph, including edges nonlocal in the MPS ordering.
    for sites in ((0,), (0, 3), (4, 1), (1, 2), (5, 4), (0,)):
        size = 2 ** len(sites)
        gate, _ = np.linalg.qr(rng.normal(size=(size, size)) + 1j * rng.normal(size=(size, size)))
        gates.append((gate, sites))
    return gates


@pytest.mark.parametrize("solver", ["dmrg", "scipy-L-BFGS-B", "torch-lbfgs", "jax-lbfgs"])
def test_density_fit_canonicalizes_after_each_mpo_step(solver):
    state = qtn.MPS_rand_state(5, 2, dtype="complex128", seed=59)
    step = qtn.MPO_rand(5, 2, dtype="complex128", seed=61)
    if solver == "torch-lbfgs":
        torch = pytest.importorskip("torch")
        state.apply_to_arrays(torch.as_tensor)
        step.apply_to_arrays(torch.as_tensor)
    elif solver != "dmrg":
        pytest.importorskip("jax")
    fit = DensityFit(2, patch_size=2, solver=solver, n_steps=2, contraction_opt="greedy",
                     initial_guess="previous")
    for requested, expected in ((None, 2), (1, 1)):
        exact = ar.to_numpy(step.to_dense()) @ ar.to_numpy(state.to_dense())
        exact /= np.linalg.norm(exact)
        state, info = fit.run(state, step, center_site=requested, return_info=True)
        assert info["center_site"] == expected
        assert state.max_bond() == 2
        assert info["fidelity"] == pytest.approx(abs(np.vdot(exact, ar.to_numpy(state.to_dense())))**2, abs=2e-12)
        assert info["reused_loss_layout"] is (requested is not None)
        _assert_canonical_center(state, expected)


@pytest.mark.parametrize(("solver", "stateful"), [
    ("dmrg", False), ("scipy-L-BFGS-B", False), ("torch-lbfgs", False), ("jax-lbfgs", False),
    ("torch-lbfgs", True), ("jax-lbfgs", True),
])
def test_fixed_bonds_reuse_on_fresh_mpo_targets(solver, stateful, monkeypatch):
    state = qtn.MPS_computational_state("001010", dtype="complex128")
    steps = [qtn.MPO_rand(state.L, 2, dtype="complex128", seed=seed) for seed in (83, 89)]
    observable = qtn.MPO_identity(state.L, dtype="complex128")
    traces = []
    trace_counts = []
    if solver == "dmrg":
        state.expand_bond_dimension_(4, rand_strength=0.)
    elif solver == "torch-lbfgs":
        from pepsy.fitting import density

        torch = pytest.importorskip("torch")
        for network in (state, observable, *steps):
            network.apply_to_arrays(torch.as_tensor)
        trace = density._trace_replica_loss

        def record(*args):
            traces.append(True)
            return trace(*args)

        monkeypatch.setattr(density, "_trace_replica_loss", record)
    else:
        jax = pytest.importorskip("jax")
        if solver == "jax-lbfgs":
            from pepsy.fitting import density

            loss_parts = density._loss_parts

            def record_parts(*args, **kwargs):
                parts, loss, *rest = loss_parts(*args, **kwargs)

                def record_loss(params, *data):
                    if isinstance(next(iter(params.values())), jax.core.Tracer):
                        traces.append(True)
                    return loss(params, *data)

                return parts, record_loss, *rest

            monkeypatch.setattr(density, "_loss_parts", record_parts)
    settings = dict(patch_size=2, solver=solver, n_steps=1, contraction_opt="greedy",
                    initial_guess="previous", rdm_loss="dense", observables=((observable, 0.5, 1.0),))
    center = 1 if stateful else 3
    if stateful:
        fit = DmtOptimizer(state, chi=4, center_site=center, mps_cumulative_fidelity=.9995, **settings)
    else:
        fit = DensityFit(4, fixed_bond_layout=True, **settings)
    for index, step in enumerate(steps):
        exact = ar.to_numpy(step.to_dense()) @ ar.to_numpy(state.to_dense())
        exact /= np.linalg.norm(exact)
        if stateful:
            state, info = fit.run(mpo=step, return_info=True)
            assert fit.mps_cumulative_fidelity is None
            assert info.get("mps_replay") is None
            assert info["history"]
        else:
            state, info = fit.run(state, step, return_info=True)
        trace_counts.append(len(traces))
        assert state.bond_sizes() == [2, 4, 4, 4, 2]
        assert info["center_site"] == center
        assert info["reused_loss_layout"] is bool(index)
        vector = ar.to_numpy(state.to_dense()).ravel()
        assert info["fidelity"] == pytest.approx(abs(np.vdot(exact, vector))**2, abs=2e-12)
        errors = [np.linalg.norm(_rdm(vector, (i, i + 1), state.L) - _rdm(exact.ravel(), (i, i + 1), state.L))**2
                  for i in range(state.L - 1)]
        assert info["density_error"] == pytest.approx(np.mean(errors), abs=2e-12)
        _assert_canonical_center(state, center)
    if solver == "torch-lbfgs":
        assert trace_counts == [1, 1]
    elif solver == "jax-lbfgs":
        assert trace_counts[0] > 0
        assert trace_counts[1] == trace_counts[0]


def test_nlopt_rdms_reuse_torch_contractions_with_fresh_mpo_targets(monkeypatch):
    pytest.importorskip("nlopt")
    torch = pytest.importorskip("torch")
    from pepsy.backends.config import _ensure_dense_backend_dispatch
    from pepsy.fitting import density

    _ensure_dense_backend_dispatch("torch")
    tracings = []
    trace = density._trace_replica_loss

    def record(function, params, data):
        tracings.append(function.__name__)
        return trace(function, params, data)

    monkeypatch.setattr(density, "_trace_replica_loss", record)
    state = qtn.MPS_rand_state(4, 2, dtype="complex128", seed=31)
    state.apply_to_arrays(torch.as_tensor)
    fit = DensityFit(2, fixed_bond_layout=True, patch_size=2, initial_guess="previous",
                     rdm_loss="scalar", local_slack=0., solver="torch-lbfgs", n_steps=3,
                     refine_solver="ccsaq", refine_steps=30, contraction_opt="greedy")

    for i, seed in enumerate((32, 33)):
        if i:
            fit.refine_solver = "mma-ccsaq"
            fit.refine_solver_options = {"maxtime": 30., "inner_gradients": False}
        evolution = qtn.MPO_rand(state.L, 2, dtype="complex128", seed=seed)
        exact = (evolution.to_dense() @ ar.to_numpy(state.to_dense())).ravel()
        exact /= np.linalg.norm(exact)
        state, info = fit.run(state, evolution, return_info=True)
        vector = ar.to_numpy(state.to_dense()).ravel()
        rdm_error = np.mean([
            np.linalg.norm(_rdm(vector, (j, j + 1), state.L) - _rdm(exact, (j, j + 1), state.L)) ** 2
            for j in range(state.L - 1)
        ])

        assert info["reused_loss_layout"] is bool(i)
        assert ar.infer_backend(state[0].data) == "torch"
        assert info["refinement_solver"] == ("mma-ccsaq" if i else "ccsaq")
        assert len(info["refinement_history"]) <= 30
        assert info["fidelity"] == pytest.approx(abs(np.vdot(exact, vector)) ** 2, abs=2e-12)
        assert info["density_error"] == pytest.approx(rdm_error, abs=2e-12)
        assert rdm_error <= info["local_density_limit"] + 2e-12
        assert tracings.count("refine_loss") == 1
        assert tracings.count("local_error") == 1


def test_density_fit_fixed_bonds_survive_the_adaptive_transition():
    state = qtn.MPS_computational_state("000000", dtype="complex128")
    fit = DensityFit(4, solver="dmrg", n_steps=0, contraction_opt="greedy", fixed_bond_layout=True)
    x = np.array([[0., 1.], [1., 0.]])
    unitaries = [(x, (0,)), (x, (5,))]
    prefix, info = fit.run(state, gates=unitaries[:1], mps_cumulative_fidelity=1., return_info=True)
    assert info["mps_replay"]["gate_indices"] == (0,)
    assert info["batches"] == ()
    assert prefix.bond_sizes() == [2, 4, 4, 4, 2]
    _assert_canonical_center(prefix, 3)

    for i, gate in enumerate(unitaries):
        exact = _evolve(prefix.to_dense().ravel(), (gate,), prefix.L)
        prefix, info = fit.run(prefix, gates=[gate], mps_cumulative_fidelity=.9995 if i == 0 else None,
                               reference_max_bond=8, return_info=True)
        assert info["mps_cumulative_fidelity"] is None
        assert info["batches"][0]["fit"]["reused_loss_layout"] is bool(i)
        assert prefix.bond_sizes() == [2, 4, 4, 4, 2]
        assert abs(np.vdot(exact, prefix.to_dense().ravel())) == pytest.approx(1.)
        _assert_canonical_center(prefix, 3)


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_native_density_fit_reuses_fixed_layout_after_dmrg_handoff(backend):
    library = pytest.importorskip(backend)
    state = qtn.MPS_computational_state("0000", dtype="complex128")
    z = np.diag([1., -1.])
    observable = qtn.MPO_product_operator([z, np.eye(2), np.eye(2), np.eye(2)])
    initial = state.to_dense().ravel()
    if backend == "jax":
        with library.enable_x64():
            for network in (state, observable):
                network.apply_to_arrays(library.numpy.asarray)
    else:
        for network in (state, observable):
            network.apply_to_arrays(library.as_tensor)

    x = np.array([[0., 1.], [1., 0.]])
    xx = np.kron(x, x)
    angle = .008
    gates = [(np.cos(theta) * np.eye(4) + 1j * np.sin(theta) * xx, sites)
             for theta, sites in ((np.pi / 4, (1, 2)), (angle, (0, 3)))]
    patches = ((0, 3), (1, 2))
    fit = DensityFit(2, patches=patches, solver=f"{backend}-lbfgs", n_steps=1,
                     observables=((observable, .01, .8),), rdm_loss="dense",
                     contraction_opt="greedy", fixed_bond_layout=True)
    options = dict(reference_max_bond=4, reference_mode="direct", return_info=True)
    start = .99955
    result, info = fit.run(state, gates=gates, mps_cumulative_fidelity=start, **options)
    assert info["mps_replay"]["gate_indices"] == (0,)
    assert info["mps_replay"]["rejected_gate_index"] == 1
    fidelity = info["mps_replay"]["next_gate_fidelity"]
    assert fidelity == pytest.approx(np.cos(angle)**2, abs=2e-10)
    assert fidelity > .9999 and start * fidelity < .9995
    assert info["mps_cumulative_fidelity"] is None
    batch, = info["batches"]
    assert batch["gate_indices"] == (1,)

    def check_fit(state, report, target, *, reused):
        assert report["reused_loss_layout"] is reused
        assert report["history"]
        assert state.bond_sizes() == [2, 2, 2]
        assert all(ar.infer_backend(array) == backend for array in state.arrays)
        _assert_canonical_center(state, 2)
        readout = state.copy()
        readout.apply_to_arrays(ar.to_numpy)
        vector = readout.to_dense().ravel()
        rdm_error = np.mean([np.linalg.norm(_rdm(vector, patch, 4) - _rdm(target, patch, 4))**2
                             for patch in patches])
        overlap = abs(np.vdot(target, vector))**2
        z_mean = np.trace(z @ _rdm(vector, (0,), 4)).real
        observable_error = .01 * (z_mean - .8)**2
        assert report["density_error"] == pytest.approx(rdm_error, abs=2e-12)
        assert report["fidelity"] == pytest.approx(overlap, abs=2e-12)
        assert report["observable_error"] == pytest.approx(observable_error, abs=2e-12)
        assert report["loss"] == pytest.approx(1 - overlap + rdm_error + observable_error, abs=2e-12)
        return vector

    vector = check_fit(result, batch["fit"], _evolve(initial, gates, 4), reused=False)
    followup = [(x, (1,))]
    result, info = fit.run(result, gates=followup, mps_cumulative_fidelity=info["mps_cumulative_fidelity"], **options)
    assert info["mps_replay"] is None
    batch, = info["batches"]
    check_fit(result, batch["fit"], _evolve(vector, followup, 4), reused=True)


def test_density_fit_fixed_bonds_for_gate_window_and_single_site():
    pytest.importorskip("jax")
    x = np.array([[0., 1.], [1., 0.]])
    for bits, sites in (("00", (0, 1)), ("0", (0,))):
        state = qtn.MPS_computational_state(bits, dtype="complex128")
        gate = (np.kron(x, x), sites) if len(sites) > 1 else (x, sites)
        fit = DensityFit(4, n_steps=0, contraction_opt="greedy", fixed_bond_layout=True)
        result = fit.run(state, gates=[gate], gate_window="touching")
        assert result.bond_sizes() == ([2] if len(bits) == 2 else [])
        np.testing.assert_allclose(result.to_dense().ravel(), _evolve(state.to_dense().ravel(), [gate], state.L),
                                   atol=2e-12, rtol=0.)
        _assert_canonical_center(result, len(bits) // 2)


def test_density_fit_fixed_bonds_preserve_density_mpo_trace_and_labels():
    local = np.array([[.6, .1j], [-.1j, .4]])
    state = qtn.MPO_product_operator([local] * 3, site_tag_id="rho{}")
    state[0].add_tag("boundary")
    fit = DensityFit(5, solver="dmrg", n_steps=0, contraction_opt="greedy",
                     initial_guess="previous", fixed_bond_layout=True)
    result, info = fit.run(state, return_info=True)
    assert result.bond_sizes() == [4, 4]
    assert state.bond_sizes() == [1, 1]
    assert "boundary" in result[0].tags
    np.testing.assert_allclose(result.to_dense(), state.to_dense(), atol=2e-12, rtol=0.)
    assert info["hilbert_schmidt_error"] == pytest.approx(0., abs=2e-12)


@pytest.mark.parametrize("scope", ["touching", "all"])
def test_density_fit_gate_window_matches_dense_loss_and_keeps_exterior(scope):
    pytest.importorskip("jax")
    state = qtn.MPS_rand_state(7, 3, dtype="complex128", seed=41)
    incoming = state.to_dense().ravel().copy()
    zz = np.diag(np.exp(-.3j * np.array([1., -1., -1., 1.])))
    gates = [(zz, (4, 2)), (np.array([[0., 1.], [1., 0.]]), (3,)), (zz, (3, 2))]
    patches = ((0, 1), (3, 2, 0), (4, 6), (5, 6))
    active = patches if scope == "all" else ((3, 2, 0), (4, 6))
    target = _evolve(incoming, gates, state.L)
    target /= np.linalg.norm(target)
    settings = dict(patches=patches, solver_options={"method": "L-BFGS-B"}, contraction_opt="greedy")
    seed = DensityFit(3, n_steps=0, **settings).run(state, gates=gates, gate_window=scope)
    result, info = DensityFit(3, n_steps=8, **settings).run(
        state, gates=gates, gate_window=scope, return_info=True,
    )

    out = result.to_dense().ravel()
    error = np.mean([np.linalg.norm(_rdm(out, patch, state.L) - _rdm(target, patch, state.L))**2
                     for patch in active])
    assert info["density_error"] == pytest.approx(error, abs=2e-12)
    assert 0. < info["density_error"] < info["initial_density_error"]
    assert info["gate_window"] == (2, 5)
    assert info["center_site"] == 3
    _assert_canonical_center(result, 3)
    assert info["window_patch_scope"] == scope
    assert info["window_patch_count"] == len(active)
    assert result.max_bond() <= 3
    np.testing.assert_allclose(np.linalg.norm(out), 1., atol=2e-12)
    np.testing.assert_array_equal(state.to_dense().ravel(), incoming)
    for site in (0, 1, 5, 6):
        np.testing.assert_array_equal(seed[site].data, result[site].data)


def test_gate_window_reuses_layout_with_fresh_exterior_and_targets():
    pytest.importorskip("jax")
    fit = DensityFit(3, patch_size=3, n_steps=3, contraction_opt="greedy",
                     solver_options={"method": "L-BFGS-B"})
    zz = np.diag(np.exp(-.3j * np.array([1., -1., -1., 1.])))
    gates = [(zz, (2, 4))]
    for i in range(2):
        state = qtn.MPS_rand_state(7, 3, dtype="complex128", seed=60 + i)
        exact = _evolve(state.to_dense().ravel(), gates, state.L)
        exact /= np.linalg.norm(exact)
        result, info = fit.run(state, gates=gates, gate_window="touching", return_info=True)
        actual = result.to_dense().ravel()
        patches = tuple(tuple(range(start, start + 3)) for start in range(5))
        error = np.mean([np.linalg.norm(_rdm(actual, patch, state.L) - _rdm(exact, patch, state.L))**2
                         for patch in patches])
        assert info["reused_loss_layout"] is bool(i)
        assert info["density_error"] == pytest.approx(error, abs=2e-12)


@pytest.mark.parametrize(("support", "target_source"), [
    ((4, 2, 3), "canonical_gate_window"),
    ((6, 1, 4), "circuit_lightcone"),
])
def test_gate_window_seed_applies_ordered_wide_gates_exactly_when_rank_allows(support, target_source):
    pytest.importorskip("jax")
    state = qtn.MPS_rand_state(7, 2, dtype="complex128", seed=44)
    rng = np.random.default_rng(50)
    gate, _ = np.linalg.qr(rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8)))
    hadamard = np.array([[1., 1.], [1., -1.]]) / np.sqrt(2.)
    gates = [(gate, support), (hadamard, (4,))]
    adjoint = [(matrix.conj().T, sites) for matrix, sites in reversed(gates)]
    target = _evolve(state.to_dense().ravel(), adjoint, state.L)
    target /= np.linalg.norm(target)
    result, info = DensityFit(8, patch_size=3, n_steps=0, contraction_opt="greedy").run(
        state, gates=gates, adjoint=True, gate_window="all", return_info=True,
    )
    np.testing.assert_allclose(result.to_dense().ravel(), target, atol=2e-12, rtol=0)
    assert info["density_error"] < 1e-22
    assert info["local_target_source"] == target_source


def test_cached_gate_window_rdm_gradient_matches_dense_finite_difference():
    torch = pytest.importorskip("torch")
    state = qtn.MPS_rand_state(7, 3, dtype="complex128", seed=46).canonicalize((2, 4))
    patches = ((4, 2, 0), (6, 3), (6, 1))
    reference = qtn.MPS_rand_state(7, 3, dtype="complex128", seed=47).to_dense().ravel()
    reference /= np.linalg.norm(reference)
    targets = tuple(_rdm(reference, patch, state.L) for patch in patches)
    rng = np.random.default_rng(18)
    directions = {i: rng.normal(size=state[i].shape) + 1j * rng.normal(size=state[i].shape) for i in (2, 3, 4)}

    def dense_loss(delta):
        trial = state.copy()
        for i, direction in directions.items():
            trial[i].modify(data=trial[i].data + delta * direction)
        values = trial.to_dense().ravel()
        values /= np.linalg.norm(values)
        return sum(np.linalg.norm(_rdm(values, patch, state.L) - target)**2 for patch, target in zip(patches, targets))

    native = state.copy()
    native.apply_to_arrays(torch.as_tensor)
    read = _WindowRDMs(native, (2, 5), patches, "greedy")
    delta = torch.tensor(0., dtype=torch.float64, requires_grad=True)
    params = {i: native[i].data + delta * torch.as_tensor(direction) for i, direction in directions.items()}
    _, densities = read(params)
    loss = sum((rdm - torch.as_tensor(target)).abs().square().sum() for rdm, target in zip(densities, targets))
    loss.backward()
    step = 1e-6
    assert loss.item() == pytest.approx(dense_loss(0.), abs=2e-12)
    assert delta.grad.item() == pytest.approx((dense_loss(step) - dense_loss(-step)) / (2 * step), abs=1e-8)


def test_gate_window_rejects_bond_cap_below_frozen_exterior_rank():
    pytest.importorskip("jax")
    state = qtn.MPS_rand_state(8, 3, dtype="complex128", seed=43)
    fit = DensityFit(2, n_steps=0, contraction_opt="greedy")
    with pytest.raises(ValueError, match="frozen gate-window bond"):
        fit.run(state, gates=[(np.eye(2), (3,))], gate_window="touching")


def test_gate_window_supports_a_one_site_chain():
    pytest.importorskip("jax")
    state = qtn.MPS_computational_state("0", dtype="complex128")
    result, info = DensityFit(1, n_steps=0, contraction_opt="greedy").run(
        state, gates=[(np.array([[0., 1.], [1., 0.]]), (0,))], gate_window="touching", return_info=True,
    )
    np.testing.assert_allclose(result.to_dense().ravel(), [0., 1.], atol=2e-12)
    assert info["density_error"] == pytest.approx(0., abs=2e-12)


@pytest.mark.parametrize("adjoint", [False, True])
@pytest.mark.parametrize("gate_mode", ["gate-compressed", "gate-exact"])
def test_density_fit_gate_list_uses_mapped_sites_and_independent_reference(adjoint, gate_mode):
    pytest.importorskip("jax")
    mapper = OneDMap(2, 3, mode="snake-row-major")
    coordinates, _ = mapper.build()
    gates = _circuit()
    patches = ((3, 0), (5, 1, 4), (2,))
    coordinate_gates = [(gate, tuple(coordinates[i] for i in support)) for gate, support in gates]
    coordinate_patches = tuple(tuple(coordinates[i] for i in patch) for patch in patches)
    state = qtn.MPS_rand_state(6, 2, dtype="complex128", seed=29)
    before = state.to_dense().ravel().copy()
    directed = [(gate.conj().T, support) for gate, support in reversed(gates)] if adjoint else gates
    exact = _evolve(before, directed, 6)
    exact /= np.linalg.norm(exact)

    fit = DensityFit(2, mapper=mapper, patches=coordinate_patches, n_steps=0,
                     initial_guess="previous", contraction_opt="greedy")
    reference = {"reference_max_bond": 8} if gate_mode == "gate-compressed" else {}
    fitted, info = fit.run(state, gates=coordinate_gates, gate_mode=gate_mode,
                           reference_rdms=False, adjoint=adjoint, return_info=True, **reference)

    assert fit.patches == patches
    assert fitted.max_bond() <= 2
    np.testing.assert_array_equal(state.to_dense().ravel(), before)
    out = fitted.to_dense().ravel()
    error = np.mean([np.linalg.norm(_rdm(out, patch, 6) - _rdm(exact, patch, 6))**2 for patch in patches])
    assert info["density_error"] == pytest.approx(error, abs=2e-12)
    assert info["fidelity"] == pytest.approx(abs(np.vdot(exact, out))**2, abs=2e-12)
    assert info["local_target_source"] == "circuit_lightcone"
    assert info["global_target_source"] == ("compressed_reference" if reference else "layered_circuit")

    _, local = fit.run(state, gates=coordinate_gates, reference_rdms=False, adjoint=adjoint, return_info=True)
    assert local["density_error"] == pytest.approx(error, abs=2e-12)
    assert "fidelity" not in local


def test_density_fit_gate_exact_fits_layered_target_and_implicit_expectation(monkeypatch):
    rng = np.random.default_rng(83)
    state = qtn.MPS_rand_state(5, 2, dtype="complex128", seed=18, site_tag_id="site-{}", site_ind_id="phys-{}")
    state[2].add_tag("metadata")
    state[0].modify(data=2. * state[0].data)
    gates = []
    for sites in ((4, 1, 3), (1,), (4, 0)):
        dim = 2 ** len(sites)
        gate, _ = np.linalg.qr(rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim)))
        gates.append((gate, sites))
    patches = ((4, 0, 1), (2,))
    observable = qtn.MPO_product_operator([np.diag([1., -1.])] + [np.eye(2)] * 4)
    before = state.to_dense().ravel()
    exact = _evolve(before, gates, state.L)

    def reject_replay(*args, **kwargs):
        pytest.fail("gate-exact should use the layered gate target")

    monkeypatch.setattr(DensityFit, "_evolution_reference", reject_replay)
    fit = DensityFit(2, patches=patches, observables=((observable, .4),), n_steps=1,
                     solver="dmrg", contraction_opt="greedy")
    result, info = fit.run(state, gates=iter(gates), gate_mode="gate-exact", return_info=True)

    out = result.to_dense().ravel()
    error = np.mean([np.linalg.norm(_rdm(out, p, state.L) - _rdm(exact, p, state.L)) ** 2 for p in patches])
    op = observable.to_dense()
    assert info["fidelity"] == pytest.approx(abs(np.vdot(exact, out)) ** 2, abs=2e-12)
    assert info["density_error"] == pytest.approx(error, abs=2e-12)
    observable_error = abs(np.vdot(out, op @ out) - np.vdot(exact, op @ exact)) ** 2
    assert info["observable_error"] == pytest.approx(.4 * observable_error, abs=2e-12)
    assert result.max_bond() <= 2
    assert np.linalg.norm(out) == pytest.approx(1., abs=2e-12)
    assert result[2].tags == state[2].tags
    np.testing.assert_array_equal(state.to_dense().ravel(), before)


@pytest.mark.parametrize("adjoint", [False, True])
def test_density_fit_gate_exact_batches_use_the_previous_fit(adjoint):
    gates = _circuit()[:5]
    patches = ((4, 0), (5, 1, 2))
    state = qtn.MPS_rand_state(6, 2, dtype="complex128", seed=18)
    before = state.to_dense().ravel().copy()
    fit = DensityFit(2, patches=patches, n_steps=0, solver="dmrg", contraction_opt="greedy")
    result, info = fit.run(state, gates=iter(gates), gate_mode="gate-exact", gate_batch_size=2,
                           adjoint=adjoint, return_info=True)

    indices = (4, 3, 2, 1, 0) if adjoint else (0, 1, 2, 3, 4)
    assert info["gate_indices"] == indices
    assert info["gate_batch_size"] == 2
    assert tuple(batch["gate_indices"] for batch in info["batches"]) == (indices[:2], indices[2:4], indices[4:])
    expected = state
    for batch in info["batches"]:
        directed = [(gates[i][0].conj().T, gates[i][1]) if adjoint else gates[i] for i in batch["gate_indices"]]
        target = _evolve(expected.to_dense().ravel(), directed, state.L)
        expected = fit.run(expected, gates=directed, gate_mode="gate-exact", gate_batching="whole")
        out = expected.to_dense().ravel()
        report = batch["fit"]
        assert report["global_target_source"] == "layered_circuit"
        assert report["center_site"] == max(directed[-1][1])
        assert report["fidelity"] == pytest.approx(abs(np.vdot(target, out)) ** 2, abs=2e-12)
        error = np.mean([np.linalg.norm(_rdm(out, p, state.L) - _rdm(target, p, state.L)) ** 2 for p in patches])
        assert report["density_error"] == pytest.approx(error, abs=2e-12)
    assert "fidelity" not in info
    assert result.max_bond() <= 2
    assert abs(np.vdot(result.to_dense(), expected.to_dense())) ** 2 == pytest.approx(1., abs=2e-12)
    np.testing.assert_array_equal(state.to_dense().ravel(), before)


def test_density_fit_gate_exact_auto_caps_batch_size():
    state = qtn.MPS_computational_state("0")
    gates = [(np.array([[0., 1.], [1., 0.]]), (0,))] * 9
    fit = DensityFit(1, n_steps=0, solver="dmrg", contraction_opt="greedy")
    result, info = fit.run(state, gates=gates, gate_mode="gate-exact", return_info=True)

    assert info["gate_batch_size"] == 8
    assert tuple(len(batch["gate_indices"]) for batch in info["batches"]) == (8, 1)
    np.testing.assert_allclose(result.to_dense().ravel(), [0., 1.], atol=2e-12)
    whole, whole_info = fit.run(state, gates=gates, gate_mode="gate-exact", gate_batching="whole", return_info=True)
    assert whole_info["fidelity"] == pytest.approx(1., abs=2e-12)
    np.testing.assert_allclose(whole.to_dense(), result.to_dense(), atol=2e-12)


def test_density_fit_replays_wide_gates_with_declared_axis_order():
    pytest.importorskip("jax")
    rng = np.random.default_rng(83)
    state = qtn.MPS_rand_state(5, 2, dtype="complex128", seed=18)
    gates = []
    for sites in ((4, 1, 3), (1,), (2, 0, 4, 1)):
        dim = 2 ** len(sites)
        gate, _ = np.linalg.qr(rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim)))
        gates.append((gate, sites))
    exact = _evolve(state.to_dense().ravel(), gates, state.L)
    fit = DensityFit(4, patches=((4, 0, 1), (2,)), n_steps=0, contraction_opt="greedy")

    result, info = fit.run(state, gates=gates, reference_rdms=False, reference_max_bond=4, return_info=True)

    assert abs(np.vdot(exact, result.to_dense().ravel()))**2 == pytest.approx(1., abs=2e-12)
    assert info["initial_fidelity"] == pytest.approx(1., abs=2e-12)
    assert info["initial_density_error"] < 1e-22


def test_density_fit_maps_lattice_patches_and_supplied_rdm_keys():
    pytest.importorskip("jax")
    mapper = OneDMap(2, 3, mode="snake-row-major")
    coordinates, indices = mapper.build()
    lattice = ClusterLattice.square(2, 3)
    patches = tuple(tuple(sorted(indices[xy] for xy in edge)) for edge in lattice.edges)
    state = qtn.MPS_rand_state(6, 2, dtype="complex128", seed=31)
    exact = _evolve(state.to_dense().ravel(), _circuit(), 6)
    targets = {tuple(coordinates[i] for i in patch): _rdm(exact, patch, 6) for patch in patches}
    fit = DensityFit(2, mapper=mapper, lattice=lattice, patch_size=2, n_steps=0, contraction_opt="greedy")

    result, info = fit.run(state, rdm_targets=targets, return_info=True)
    assert fit.lattice.sites == tuple(coordinates[i] for i in range(6))
    out = result.to_dense().ravel()
    error = np.mean([np.linalg.norm(_rdm(out, patch, 6) - _rdm(exact, patch, 6))**2 for patch in patches])
    assert info["density_error"] == pytest.approx(error, abs=2e-12)
    assert info["local_target_source"] == "supplied_rdms"
    with pytest.raises(ValueError, match="same mapped patch"):
        fit.run(state, rdm_targets={**targets, patches[0]: _rdm(exact, patches[0], 6)})


def test_density_fit_mpo_reference_cap_preserves_exact_local_targets():
    pytest.importorskip("jax")
    state = qtn.MPS_rand_state(4, 2, dtype="complex128", seed=41)
    mpo = qtn.MPO_rand(4, 2, dtype="complex128", seed=42)
    patches = ((3, 0), (2, 1))
    reference = build_mps_reference(state, mpo=mpo.H.partial_transpose(range(mpo.L)),
                                    max_bond=2, contraction_opt="greedy")
    fit = DensityFit(1, patches=patches, n_steps=0, contraction_opt="greedy")

    expected, expected_info = fit.run(state, mpo, adjoint=True, global_target=reference, return_info=True)
    result, info = fit.run(state, mpo=mpo, adjoint=True, reference_max_bond=2, return_info=True)

    np.testing.assert_allclose(result.to_dense(), expected.to_dense(), atol=2e-12)
    assert info["density_error"] == pytest.approx(expected_info["density_error"], abs=2e-12)
    assert info["fidelity"] == pytest.approx(expected_info["fidelity"], abs=2e-12)
    assert info["local_target_source"] == "evolution_mpo"
    assert info["global_target_source"] == "compressed_reference"


@pytest.mark.parametrize("strategy, method", [("guess-zipup", "zipup"), ("guess_src", "src")])
def test_mpo_fit_seed_strategy_and_sweeps_with_qr_reference(strategy, method, monkeypatch):
    pytest.importorskip("jax")
    from pepsy.fitting.local import FIT
    from pepsy.solvers.gradient import GradientOptimizer

    state = qtn.MPS_rand_state(5, 2, dtype="complex128", seed=37)
    step = qtn.MPO_rand(5, 2, dtype="complex128", seed=38)
    exact = (step.to_dense() @ state.to_dense()).ravel()
    exact /= np.linalg.norm(exact)
    reference = qtn.MatrixProductState.from_dense(exact, dims=[2] * 5, method="qr", cutoff=0.)
    patches = ((4, 1), (2, 3))
    compress = qtn.tensor_network_1d_compress
    run_eff = FIT.run_eff
    optimize = GradientOptimizer.run
    methods, sweeps = [], []

    def check_compression(network, *, method, **kwargs):
        methods.append(method)
        if method == "src":
            assert all(ar.infer_backend(tensor.data) == "numpy" for tensor in network)
        return compress(network, method=method, **kwargs)

    def check_fit(self, *, n_iter, block_size, **kwargs):
        sweeps.append((n_iter, block_size))
        return run_eff(self, n_iter=n_iter, block_size=block_size, **kwargs)

    def check_optimizer(self, *, params_init, **kwargs):
        assert all(ar.infer_backend(array) == "jax" for array in params_init.values())
        return optimize(self, params_init=params_init, **kwargs)

    monkeypatch.setattr(qtn, "tensor_network_1d_compress", check_compression)
    monkeypatch.setattr(FIT, "run_eff", check_fit)
    monkeypatch.setattr(GradientOptimizer, "run", check_optimizer)
    fit = DensityFit(2, patches=patches, fit_init_strategy=strategy, fit_sweeps=5, n_steps=1,
                     contraction_opt="greedy")
    result, info = fit.run(state, step, global_target=reference, return_info=True)
    assert methods == [method]
    assert sweeps == [(5, 2)]
    assert result.max_bond() == 2
    assert info["history"]
    vector = result.to_dense().ravel()
    error = np.mean([np.linalg.norm(_rdm(vector, patch, 5) - _rdm(exact, patch, 5))**2 for patch in patches])
    assert info["density_error"] == pytest.approx(error, abs=2e-12)
    assert info["fidelity"] == pytest.approx(abs(np.vdot(exact, vector))**2, abs=2e-12)


def test_density_fit_rejects_inconsistent_evolution_or_map():
    state = qtn.MPS_computational_state("0000", dtype="complex128")
    mapper = OneDMap(2, 2)
    fit = DensityFit(2, mapper=mapper, n_steps=0, contraction_opt="greedy")

    with pytest.raises(ValueError, match="either gates or mpo"):
        fit.run(state, qtn.MPO_identity(4), gates=[])
    with pytest.raises(ValueError, match="replaces global_target"):
        fit.run(state, gates=[], reference_max_bond=2, global_target=state)
    with pytest.raises(ValueError, match="same number of sites"):
        fit.run(qtn.MPS_computational_state("00"), gates=[])
    with pytest.raises(TypeError, match="requires an open-boundary bosonic MatrixProductOperator"):
        fit.run(qtn.MPO_rand(4, 2, cyclic=True), gates=[])
    with pytest.raises(ValueError, match="outside the mapper"):
        fit.run(state, gates=[(np.eye(2), ((2, 0),))])


@pytest.mark.parametrize("evolution", ["gates", "layered-mpo", "mpo-reference"])
def test_joint_dmrg_sweeps_match_dense_mps_cost(evolution, monkeypatch):
    from pepsy.solvers.gradient import GradientOptimizer

    def check_no_autodiff(*args, **kwargs):
        raise AssertionError("DMRG sweeps should keep the solve on the input backend")

    monkeypatch.setattr(GradientOptimizer, "run", check_no_autodiff)
    state = qtn.MPS_rand_state(6, 3, dtype="complex128", seed=42)
    before = state.to_dense().ravel().copy()
    patches = ((3, 0), (4, 1, 2), (5,))
    if evolution == "gates":
        gates = _circuit()
        run_options = {"gates": gates, "reference_rdms": False, "reference_max_bond": 4}
        exact = _evolve(before, gates, 6)
        reference = build_mps_reference(state, gates, max_bond=4, contraction_opt="greedy").to_dense().ravel()
    else:
        step = qtn.MPO_rand(6, 2, dtype="complex128", seed=43)
        run_options = {"mpo": step}
        exact = step.to_dense() @ before
        reference = exact / np.linalg.norm(exact)
        if evolution == "mpo-reference":
            run_options["reference_max_bond"] = 4
            reference = build_mps_reference(state, mpo=step, max_bond=4, contraction_opt="greedy").to_dense().ravel()
    exact = exact / np.linalg.norm(exact)
    fit = DensityFit(3, patches=patches, initial_guess="previous", n_steps=3, solver="dmrg",
                     density_weight=2., global_weight=.7, contraction_opt="greedy")
    fitted, info = fit.run(state, return_info=True, **run_options)

    assert fitted.max_bond() <= 3
    assert info["loss"] < info["initial_loss"] - 1e-4
    loss_trace = [info["initial_loss"], *info["history"]]
    assert len(loss_trace) > 1 and np.all(np.diff(loss_trace) <= 0.)
    np.testing.assert_array_equal(state.to_dense().ravel(), before)
    vector = fitted.to_dense().ravel()
    np.testing.assert_allclose(np.linalg.norm(vector), 1., atol=2e-12)
    local_error = np.mean([np.linalg.norm(_rdm(vector, p, 6) - _rdm(exact, p, 6))**2 for p in patches])
    fidelity = abs(np.vdot(reference, vector))**2
    assert info["density_error"] == pytest.approx(local_error, abs=2e-12)
    assert info["fidelity"] == pytest.approx(fidelity, abs=2e-12)
    assert info["loss"] == pytest.approx(2 * local_error + .7 * (1 - fidelity), abs=2e-12)


def test_joint_dmrg_rolls_back_sweep_when_full_objective_increases():
    from pepsy.fitting._density_dmrg import _run_joint_sweeps

    state = qtn.MPS_rand_state(4, 2, dtype="complex128", seed=15)
    reference = qtn.MPS_rand_state(4, 2, dtype="complex128", seed=16)
    before = state.to_dense().copy()
    start = (.5, 0., 0., 1.)
    fitted, terms, history, reason = _run_joint_sweeps(
        state, reference, float(reference.norm())**2, (), (), optimize="greedy", n_sweeps=2,
        density_weight=0., global_weight=1., ftol=0., gtol=0.,
        evaluate=lambda trial: (.6, 0., 0., 1.), start=start,
    )
    assert terms == start and history == [] and reason == "sweep_rejected"
    np.testing.assert_array_equal(fitted.to_dense(), before)
    np.testing.assert_array_equal(state.to_dense(), before)


def test_joint_dmrg_layered_overlap_cache_matches_dense_in_both_directions():
    from pepsy.fitting._density_dmrg import _OverlapEnvironments, _overlap_layers

    state = qtn.MPS_rand_state(5, 2, dtype="complex128", seed=53)
    source = qtn.MPS_rand_state(5, 3, dtype="complex128", seed=54)
    step = qtn.MPO_rand(5, 2, dtype="complex128", seed=55)
    vector = (step.to_dense() @ source.to_dense()).ravel()
    expected = np.vdot(vector / np.linalg.norm(vector), state.to_dense().ravel())
    layers = _overlap_layers(state, source.gate_with_op_lazy(step), np.linalg.norm(vector)**2)
    state.right_canonicalize_()
    previous = None
    for rightward in (True, False):
        env = _OverlapEnvironments(state, layers, "greedy", rightward, previous)
        sites = range(state.L) if rightward else range(state.L - 1, -1, -1)
        move = state.left_canonize_site if rightward else state.right_canonize_site
        for site in sites:
            overlap = np.sum(env.effective(site) * state[site].data)
            assert overlap == pytest.approx(expected, abs=2e-13)
            if site != sites[-1]:
                move(site)
                env.advance(site)
        previous = env


@pytest.mark.parametrize("density_weight, expected_site", [(0.05, 0), (1., 1)])
def test_joint_dmrg_weights_select_between_conflicting_targets(density_weight, expected_site):
    state = qtn.MPS_product_state([np.array([1., 1j]) / np.sqrt(2)])
    reference = qtn.MPS_computational_state("0", dtype="complex128")
    patch = (0,)
    fit = DensityFit(1, patches=(patch,), initial_guess="previous", solver="dmrg", n_steps=16,
                     density_weight=density_weight, global_weight=1., contraction_opt="greedy")
    result = fit.run(state, rdm_targets={patch: np.diag([0., 1.])}, global_target=reference)
    assert abs(result.to_dense().ravel()[expected_site])**2 > .999


@pytest.mark.parametrize("independent", [False, True], ids=["layered", "independent"])
@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_joint_dmrg_density_mpo_matches_dense_losses(independent, backend, monkeypatch):
    from pepsy.solvers.gradient import GradientOptimizer

    def check_no_autodiff(*args, **kwargs):
        raise AssertionError("density MPO sweeps should use trace-constrained center updates")

    monkeypatch.setattr(GradientOptimizer, "run", check_no_autodiff)
    y = np.array([[0, -1j], [1j, 0]])
    mixed = np.eye(2) / 2 + .15 * y
    state = qtn.MPO_product_operator([mixed, mixed.conj(), mixed, mixed.conj()])
    step = qtn.MPO_rand(4, 2, dtype="complex128", seed=48)
    before = state.to_dense()
    w = step.to_dense()
    target = w @ before @ w.conj().T
    target /= np.trace(target)
    patches = ((2, 0), (1, 2), (3,))
    if independent:
        reference = .95 * target + .05 * np.eye(16) / 16
        global_target = qtn.MatrixProductOperator.from_dense(reference, dims=[2] * 4)
    else:
        reference, global_target = target, None
    if backend == "torch":
        torch = pytest.importorskip("torch")
        for network in (state, step, global_target):
            if network is not None:
                network.apply_to_arrays(torch.as_tensor)

    fit = DensityFit(1, patches=patches, initial_guess="previous", solver="dmrg", n_steps=3,
                     global_weight=.7, density_weight=2., contraction_opt="greedy")
    result, info = fit.run(state, step, global_target=global_target, return_info=True)
    assert ar.infer_backend(result[0].data) == backend
    dense = ar.to_numpy(result.to_dense())
    np.testing.assert_array_equal(ar.to_numpy(state.to_dense()), before)
    np.testing.assert_allclose(dense, dense.conj().T, atol=2e-12)
    np.testing.assert_allclose(np.trace(dense), 1., atol=2e-12)
    assert isinstance(result, qtn.MatrixProductOperator) and result.max_bond() == 1
    assert info["loss"] < info["initial_loss"] - 1e-4
    assert np.all(np.diff([info["initial_loss"], *info["history"]]) <= 0.)

    hs_error = np.linalg.norm(dense - reference)**2
    difference = (dense - target).reshape((2,) * 8)
    patch_errors = []
    for patch in patches:
        exterior = tuple(site for site in range(4) if site not in patch)
        order = patch + exterior + tuple(4 + i for i in patch + exterior)
        kept, traced = 2**len(patch), 2**len(exterior)
        reduced = np.trace(difference.transpose(order).reshape(kept, traced, kept, traced), axis1=1, axis2=3)
        patch_errors.append(np.linalg.norm(reduced)**2)
    assert info["density_error"] == pytest.approx(np.mean(patch_errors), abs=2e-12)
    assert info["hilbert_schmidt_error"] == pytest.approx(hs_error, abs=2e-12)
    assert info["loss"] == pytest.approx(2 * np.mean(patch_errors) + .7 * hs_error, abs=2e-12)


def test_circuit_lightcone_matches_dense_and_refreshes_state():
    gates = _circuit()
    patches = ((3, 0), (2,), (5, 1, 4))
    plan = CircuitLightCone(6, gates, patches, contraction_opt="greedy")
    state = qtn.MPS_rand_state(6, 2, dtype="complex128", seed=11)
    state.exponent = 1.7
    initial = state.to_dense().copy()
    for repeat in range(2):
        if repeat:
            state[0].modify(data=state[0].data * np.array([1., 1j]))
        vector = _evolve(state.to_dense(), gates, 6)
        panels = plan(state)
        for patch in patches:
            np.testing.assert_allclose(panels[patch], _rdm(vector, patch, 6), atol=2e-13)
        if repeat == 0:
            np.testing.assert_array_equal(state.to_dense(), initial)
            misses = plan.contraction_cache_info().misses
    assert plan.contraction_cache_info().misses == misses
    assert plan.contraction_cache_info().hits >= len(patches)
    assert min(plan.cone_gate_counts) < len(gates)
    with pytest.raises(ValueError, match="unitary"):
        CircuitLightCone(2, [(np.eye(2) * .5, (0,))], [(0,)])
    with pytest.raises(ValueError, match="unitary"):
        CircuitLightCone(2, [(np.eye(2, dtype=np.float16) * .9, (0,))], [(0,)])


@pytest.mark.parametrize("rotate_boundary", [False, True])
def test_circuit_lightcone_prunes_diagonal_gates_beyond_patch_boundary(rotate_boundary):
    phase = np.diag(np.exp(-.31j * np.array([1., -1., -1., 1.])))
    x = np.array([[0., 1.], [1., 0.]])
    rotation = np.cos(.23) * np.eye(2) - 1j * np.sin(.23) * x
    gates = [(phase, (3, 2)), (phase, (2, 1))]
    if rotate_boundary:
        gates.append((rotation, (1,)))
    gates.append((phase, (1, 0)))
    state = qtn.MPS_rand_state(4, 2, dtype="complex128", seed=17)
    patch = (0,)
    cone = CircuitLightCone(state.L, gates, (patch,), contraction_opt="greedy")
    exact = _evolve(state.to_dense(), gates, state.L)

    assert cone.cone_gate_counts == (3 if rotate_boundary else 1,)
    np.testing.assert_allclose(cone(state)[patch], _rdm(exact, patch, state.L), atol=2e-13, rtol=0.)


def test_ising_mps_cones_match_commuting_dense_circuit():
    state = qtn.MPS_rand_state(6, 2, dtype="complex128", seed=17)
    state.permute_arrays("prl")
    original = state.to_dense().copy()
    edges = ((0, 1), (1, 2), (3, 4), (4, 5), (0, 3), (1, 4), (2, 5), (0, 5))
    patches = ((5, 0), (1,), (4, 0, 2))
    x_angle, zz_angle = .23, -.31
    rx = np.array([[np.cos(x_angle), -1j * np.sin(x_angle)],
                   [-1j * np.sin(x_angle), np.cos(x_angle)]])
    zz = np.diag(np.exp(-1j * zz_angle * np.array([1., -1., -1., 1.])))
    onsite = [(rx, (i,)) for i in range(6)]
    vector = _evolve(original, onsite + [(zz, edge) for edge in edges] + onsite, 6)
    plan = IsingLightCone(6, edges, patches, x_angle=x_angle, zz_angle=zz_angle, contraction_opt="greedy")
    for _ in range(2):
        for patch, panel in plan(state).items():
            np.testing.assert_allclose(panel, _rdm(vector, patch, 6), atol=2e-13)
    assert plan.contraction_cache_info().hits > 0
    np.testing.assert_array_equal(state.to_dense(), original)


def test_ising_large_product_cone_with_greedy_matches_dense():
    folded = (0, 1, 3, 5, 7, 6, 4, 2)

    def site(x, y):
        return folded[x % 8] + 8 * folded[y % 8]

    edges = tuple(sorted(tuple(sorted((site(x, y), site(u, v))))
                         for x in range(8) for y in range(8) for u, v in ((x + 1, y), (x, y + 1))))
    patch = (34, 48, 50, 52)
    local_sites = sorted(set(patch).union(*(e for e in edges if set(e).intersection(patch))))
    local = {site: i for i, site in enumerate(local_sites)}
    x_angle, zz_angle = .25, -.25
    rx = np.array([[np.cos(x_angle), -1j * np.sin(x_angle)],
                   [-1j * np.sin(x_angle), np.cos(x_angle)]])
    zz = np.diag(np.exp(-1j * zz_angle * np.array([1., -1., -1., 1.])))
    vector = np.array([np.cos(.12), np.sin(.12)], dtype="complex128")
    state = qtn.MPS_product_state([vector] * 64)
    dense = qtn.MPS_product_state([vector] * len(local)).to_dense()
    onsite = [(rx, (i,)) for i in range(len(local))]
    bindings = [(zz, (local[a], local[b])) for a, b in edges if a in local and b in local]
    exact = _evolve(dense, onsite + bindings + onsite, len(local))
    expected = _rdm(exact, tuple(local[i] for i in patch), len(local))

    cone = IsingLightCone(64, edges, (patch,), x_angle=x_angle, zz_angle=zz_angle, contraction_opt="greedy")
    np.testing.assert_allclose(cone(state)[patch], expected, atol=2e-13, rtol=0)


def test_lightcone_costs_and_default_disk_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    gates = _circuit()
    patches = ((3, 0), (2,))
    state = qtn.MPS_rand_state(6, 2, dtype="complex128", seed=11)
    plan = CircuitLightCone(6, gates, patches)
    assert plan.contraction_stats() is None
    expected = plan(state)
    stats = plan.contraction_stats()
    assert stats["log10_flops"] == pytest.approx(np.log10(stats["flops"]))
    assert stats["log2_peak_memory_bytes"] == pytest.approx(np.log2(stats["peak_memory_bytes"]))
    directory = tmp_path / "pepsy" / "cotengra" / "lightcone-rg256"
    assert any(path.is_file() for path in directory.rglob("*"))

    def fail_search(*args, **kwargs):
        pytest.fail("A second plan should reuse the saved Cotengra paths")

    monkeypatch.setattr(ctg.RandomGreedyOptimizer, "search", fail_search)
    cached = CircuitLightCone(6, gates, patches, cache_dir=directory)
    for patch, panel in cached(state).items():
        np.testing.assert_allclose(panel, expected[patch], atol=2e-13)
    assert cached.contraction_stats() == stats


def test_lightcone_costs_use_working_dtype():
    plan = CircuitLightCone(3, (), ((1,),), contraction_opt="greedy")
    state = qtn.MPS_rand_state(3, 2, dtype="float64", seed=19)
    plan(state)
    real = plan.contraction_stats()
    state.apply_to_arrays(lambda array: array.astype("complex128"))
    plan(state)
    complex_ = plan.contraction_stats()
    assert complex_["flops"] == 2 * real["flops"]
    assert complex_["peak_memory_bytes"] == 2 * real["peak_memory_bytes"]
    assert plan.contraction_cache_info().hits == 2


def test_ising_lightcone_reports_mps_and_mpo_costs(tmp_path):
    plan = IsingLightCone(2, ((0, 1),), ((0,),), x_angle=.23, zz_angle=-.31, cache_dir=tmp_path)
    assert plan.contraction_stats() is None
    state = qtn.MPS_computational_state("01", dtype="complex128")
    rho = qtn.MPO_product_operator([np.diag([1., 0.]), np.diag([0., 1.])])
    expected = plan(state)
    mps_stats = plan.contraction_stats()
    for patch, panel in plan(rho).items():
        np.testing.assert_allclose(panel, expected[patch], atol=2e-13)
    mpo_stats = plan.contraction_stats()
    assert mps_stats["flops"] > 0
    assert mpo_stats["flops"] > 0 and mpo_stats != mps_stats
    assert mpo_stats["peak_memory_bytes"] > 0
    assert any(path.is_file() for path in tmp_path.rglob("*"))


def test_gate_reference_uses_dmrg_guess_src_defaults():
    state = qtn.MPS_rand_state(6, 2, dtype="complex128", seed=27)
    gates = _circuit()
    options = {"contraction_opt": "greedy"}
    optimizer = MpsOptimizer(state.copy(), gates, chi=2, mode="dmrg", **options)
    expected = optimizer.run(fit_block_size=1, fit_init_strategy="guess-src").to_dense().ravel()
    reference = build_mps_reference(state, gates, max_bond=2, **options)

    assert reference.max_bond() == 2
    np.testing.assert_allclose(reference.to_dense().ravel(), expected / np.linalg.norm(expected), atol=2e-12)


@pytest.mark.parametrize("mode", [None, "direct"], ids=["default-dmrg", "direct"])
@pytest.mark.parametrize("rdm_loss", ["auto", "scalar", "dense"])
def test_density_fit_uses_one_capped_gate_reference_for_both_losses(mode, rdm_loss, monkeypatch):
    def reject_lightcone(*args, **kwargs):
        pytest.fail("Reference RDMs must come from the replay MPS.")

    monkeypatch.setattr(CircuitLightCone, "_from_prepared_gates", reject_lightcone)
    state = qtn.MPS_computational_state("000000", dtype="complex128")
    gates = []
    for site, angle in enumerate((.31, .42, .25)):
        c, s = np.cos(angle), np.sin(angle)
        gate = np.array([[c, 0., 0., 1j * s], [0., 1., 0., 0.],
                         [0., 0., 1., 0.], [1j * s, 0., 0., c]])
        gates.append((gate, (5 - site, site)))
    patches = ((5, 0), (4, 1), (3, 2), (0, 4, 2))
    density_weight, global_weight = 1.3, .6
    fit = DensityFit(1, patches=patches, solver="dmrg", n_steps=2,
                     density_weight=density_weight, global_weight=global_weight, contraction_opt="greedy",
                     rdm_loss=rdm_loss)
    before = state.to_dense().ravel().copy()
    exact = _evolve(before, gates, state.L)
    reference, replay = build_mps_reference(
        state, gates, max_bond=4, mode=mode, contraction_opt="greedy", return_info=True,
    )
    target = reference.to_dense().ravel()
    result, info = fit.run(state, gates=gates, gate_batching="whole", reference_mode=mode, return_info=True)

    np.testing.assert_array_equal(state.to_dense().ravel(), before)
    assert result.max_bond() == 1
    assert reference.max_bond() == 4
    assert replay["mode"] == (mode or "dmrg")
    assert replay["max_bond"] == 4
    np.testing.assert_allclose(info["reference_replay"]["local_fidelities"], replay["local_fidelities"], atol=2e-12)
    local_fidelities = replay["local_fidelities"]
    assert len(local_fidelities) == len(gates)
    assert 0. < min(local_fidelities) < .99
    assert replay["cumulative_fidelity"] == pytest.approx(np.prod(local_fidelities), abs=2e-12)
    assert replay["final_cap_fidelity"] is None
    assert info["local_target_source"] == info["global_target_source"] == "compressed_reference"
    np.testing.assert_allclose(result.norm(), 1., atol=2e-12)
    out = result.to_dense().ravel()
    density_error = np.mean([np.linalg.norm(_rdm(target, p, state.L) - _rdm(out, p, state.L))**2 for p in patches])
    exact_error = np.mean([np.linalg.norm(_rdm(exact, p, state.L) - _rdm(out, p, state.L))**2 for p in patches])
    fidelity = abs(np.vdot(target, out))**2
    assert abs(density_error - exact_error) > 1e-3
    assert info["density_error"] == pytest.approx(density_error, abs=2e-12)
    assert info["fidelity"] == pytest.approx(fidelity, abs=2e-12)
    assert info["loss"] == pytest.approx(density_weight * density_error + global_weight * (1 - fidelity), abs=2e-12)

    checked, checked_info = fit.run(
        state, gates=gates, reference_rdms=True, reference_mode=mode, reference_check_max_bond=8, return_info=True,
    )
    check_errors = [np.linalg.norm(_rdm(target, p, state.L) - _rdm(exact, p, state.L))**2 for p in patches]
    worst = int(np.argmax(check_errors))
    accuracy = checked_info["reference_accuracy"]
    assert accuracy["worst_patch"] == patches[worst]
    assert {key: value for key, value in accuracy.items() if key != "worst_patch"} == pytest.approx({
        "infidelity": 1 - abs(np.vdot(exact, target))**2,
        "reference_bond": 4,
        "check_bond": 8,
        "check_max_bond": 8,
        "density_error": np.mean(check_errors),
        "max_patch_error": check_errors[worst],
    }, abs=2e-12)
    assert checked_info["loss"] == pytest.approx(info["loss"], abs=2e-12)
    assert checked_info["reused_loss_layout"]
    np.testing.assert_allclose(checked.to_dense(), result.to_dense(), atol=2e-12)


@pytest.mark.parametrize("backend", ["numpy", "torch"])
@pytest.mark.parametrize("density_mpo", [False, True])
def test_scalar_reference_diagnostic_keeps_fit_on_the_same_loss(backend, density_mpo):
    state = qtn.MPS_rand_state(3, 2, dtype="complex128", seed=320)
    if density_mpo:
        vector = state.to_dense().ravel()
        state = qtn.MatrixProductOperator.from_dense(np.outer(vector, vector.conj()), dims=(2,) * 3)
    if backend == "torch":
        torch = pytest.importorskip("torch")
        state.apply_to_arrays(lambda a: torch.as_tensor(a, dtype=torch.complex128))
    gate = np.diag([1., 1j, -1., -1j])
    options = dict(gates=[(gate, (2, 0))], gate_batching="whole", reference_rdms=True,
                   reference_max_bond=2, reference_mode="direct", return_info=True)
    fit = DensityFit(2, patch_size=1, solver="dmrg", n_steps=2,
                     rdm_loss="scalar", contraction_opt="greedy")
    result, info = fit.run(state, **options)
    checked, checked_info = fit.run(state, reference_check_max_bond=4, **options)

    assert checked_info["reused_loss_layout"]
    for key in ("loss", "density_error", "hilbert_schmidt_error" if density_mpo else "fidelity"):
        assert checked_info[key] == pytest.approx(info[key], abs=2e-12)
    assert np.isfinite(checked_info["reference_accuracy"]["density_error"])
    if backend == "torch":
        np.testing.assert_allclose(checked.to_dense().numpy(), result.to_dense().numpy(), atol=2e-12)
    else:
        np.testing.assert_allclose(checked.to_dense(), result.to_dense(), atol=2e-12)


def test_gate_reference_reports_final_compression_without_replay_events(monkeypatch):
    state = qtn.MPS_rand_state(6, 3, dtype="complex128", seed=60)
    # Exponent capability detection probes the class norm twice on a cold
    # process. This counter measures reference normalization, independently
    # of whether another test has already populated that capability cache.
    MpsOptimizer._install_represented_norm(state.copy())
    norm = qtn.MatrixProductState.norm
    optimizers = []

    def record_norm(mps, *args, **kwargs):
        optimizers.append(kwargs.get("optimize"))
        return norm(mps, *args, **kwargs)

    monkeypatch.setattr(qtn.MatrixProductState, "norm", record_norm)
    reference, info = build_mps_reference(state, [], max_bond=2, contraction_opt="greedy", return_info=True)

    assert optimizers == ["greedy"]
    fidelity = abs(np.vdot(state.to_dense().ravel(), reference.to_dense().ravel()) / state.norm())**2
    assert reference.max_bond() == 2
    assert info["local_fidelities"] == ()
    assert info["cumulative_fidelity"] is None
    assert info["final_cap_fidelity"] == pytest.approx(fidelity, abs=2e-12)
    assert .0 < fidelity < .999


def test_density_fit_whole_block_replay_fidelity_is_invariant_under_small_gauge_rescale():
    state = qtn.MPS_computational_state("00", dtype="complex64")
    rescaled = state.copy()
    scale = np.float32(1. - 3e-6)
    rescaled[0].modify(data=rescaled[0].data * scale)
    rescaled[1].modify(data=rescaled[1].data / scale)
    flip_pair = np.kron([[0., 1.], [1., 0.]], [[0., 1.], [1., 0.]])
    loss = 6e-7
    gate = np.sqrt(1. - loss) * np.eye(4) + 1j * np.sqrt(loss) * flip_pair
    fit = DensityFit(1, solver="dmrg", n_steps=0, contraction_opt="greedy")
    options = dict(gates=[(gate, (0, 1))], gate_batching="whole", reference_mode="direct",
                   reference_max_bond=1, return_info=True)

    _, ordinary = fit.run(state, **options)
    _, regauged = fit.run(rescaled, **options)

    ordinary_fidelity, = ordinary["reference_replay"]["local_fidelities"]
    regauged_fidelity, = regauged["reference_replay"]["local_fidelities"]
    assert 1. - ordinary_fidelity == pytest.approx(loss, abs=3e-8)
    assert regauged_fidelity == pytest.approx(ordinary_fidelity, abs=3e-8)


@pytest.mark.parametrize("start_fidelity, angle", [(1., .02), (.99955, .008)])
def test_density_fit_dmrg_prefix_retries_at_either_fidelity_limit(start_fidelity, angle):
    state = qtn.MPS_computational_state("0000", dtype="complex128")
    x = np.array([[0., 1.], [1., 0.]])
    zz_flip = np.kron(x, x)
    gate = np.cos(angle) * np.eye(4) + 1j * np.sin(angle) * zz_flip
    fit = DensityFit(1, patch_size=2, solver="dmrg", n_steps=1, contraction_opt="greedy")

    prefix, accepted = fit.run(state, gates=[(x, (0,))], mps_cumulative_fidelity=start_fidelity,
                               return_info=True)
    assert accepted["mps_cumulative_fidelity"] == pytest.approx(start_fidelity, abs=2e-14)
    assert accepted["mps_replay"]["gate_indices"] == (0,)
    assert accepted["batches"] == ()
    _assert_canonical_center(prefix, 0)

    gates = [(x, (0,)), (gate, (1, 2))]
    result, info = fit.run_adaptive(state, gates, mps_cumulative_fidelity=start_fidelity,
                                    reference_mode="direct", return_info=True)
    dmrg = info["mps_replay"]
    assert dmrg["gate_indices"] == (0,)
    assert dmrg["rejected_gate_index"] == 1
    assert dmrg["next_gate_fidelity"] == pytest.approx(np.cos(angle) ** 2, abs=2e-10)
    assert dmrg["rejected_retained_fidelity"] == pytest.approx(start_fidelity * np.cos(angle) ** 2, abs=2e-10)
    assert (dmrg["next_gate_fidelity"] < .9999) == (start_fidelity == 1.)
    assert (dmrg["rejected_retained_fidelity"] <= .9995) == (start_fidelity != 1.)
    assert info["mps_cumulative_fidelity"] is None
    batch, = info["batches"]
    assert batch["gate_indices"] == (1,)

    expected, continuation = fit.run_adaptive(prefix, gates[1:], reference_mode="direct",
                                               mps_cumulative_fidelity=info["mps_cumulative_fidelity"],
                                               return_info=True)
    assert continuation["mps_replay"] is None
    assert abs(np.vdot(result.to_dense().ravel(), expected.to_dense().ravel())) ** 2 == pytest.approx(1., abs=2e-12)


@pytest.mark.parametrize("adjoint", [False, True])
def test_density_fit_mpo_dmrg_uses_three_sweeps_and_retries_from_input(adjoint, monkeypatch):
    state = qtn.MPS_computational_state("000", dtype="complex128")
    x = np.array([[0., 1.], [1., 0.]])
    rotate = np.cos(.1) * np.eye(2) + 1j * np.sin(.1) * x
    mpo = qtn.MPO_product_operator([rotate, np.eye(2), np.eye(2)])
    fit = DensityFit(1, patch_size=2, solver="dmrg", n_steps=1, contraction_opt="greedy")
    run = MpsOptimizer.run
    sweeps = []

    def record(optimizer, **kwargs):
        sweeps.append((kwargs["n_iter"], kwargs["fit_init_strategy"], kwargs["fit_rtol"]))
        return run(optimizer, **kwargs)

    monkeypatch.setattr(MpsOptimizer, "run", record)
    result, accepted = fit.run(state, mpo, adjoint=adjoint, mps_cumulative_fidelity=.9998, return_info=True)
    assert accepted["mps_replay"]["accepted"]
    assert accepted["mps_cumulative_fidelity"] == pytest.approx(.9998, abs=2e-13)
    expected = (mpo.to_dense().conj().T if adjoint else mpo.to_dense()) @ state.to_dense()
    assert abs(np.vdot(result.to_dense().ravel(), expected.ravel())) ** 2 == pytest.approx(1., abs=2e-12)
    _assert_canonical_center(result, 1)

    angle = .008
    bond_gate = np.cos(angle) * np.eye(4) + 1j * np.sin(angle) * np.kron(x, x)
    mpo = qtn.MatrixProductOperator.from_dense(np.kron(np.eye(2), bond_gate), dims=(2,) * 3)
    result, rejected = fit.run(state, mpo, adjoint=adjoint, mps_cumulative_fidelity=.99955, return_info=True)
    replay = rejected["mps_replay"]
    assert not replay["accepted"]
    assert replay["fidelity"] == pytest.approx(np.cos(angle) ** 2, abs=2e-12)
    assert replay["fidelity"] > .9999 and replay["retained_fidelity"] < .9995
    assert rejected["mps_cumulative_fidelity"] is None
    expected = fit.run(state, mpo, adjoint=adjoint)
    assert abs(np.vdot(result.to_dense().ravel(), expected.to_dense().ravel())) ** 2 == pytest.approx(1., abs=2e-12)
    assert sweeps == [(3, "guess-src", None)] * 2


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_density_fit_mpo_src_guess_keeps_native_backend(backend):
    if backend == "jax":
        jax = pytest.importorskip("jax")
        with jax.enable_x64():
            _check_native_mpo_src_guess(jax.numpy.asarray, backend)
    else:
        torch = pytest.importorskip("torch")
        _check_native_mpo_src_guess(torch.as_tensor, backend)


def _check_native_mpo_src_guess(convert, backend):
    state = qtn.MPS_computational_state("000", dtype="complex128")
    mpo = qtn.MPO_product_operator([np.eye(2), np.array([[0., 1.], [1., 0.]]), np.eye(2)])
    for network in (state, mpo):
        network.apply_to_arrays(convert)
    fit = DensityFit(2, patch_size=2, solver="dmrg", contraction_opt="greedy")
    result, info = fit.run(state, mpo, mps_cumulative_fidelity=1., return_info=True)
    assert info["mps_replay"]["accepted"]
    assert info["fidelity"] == pytest.approx(1., abs=2e-12)
    assert all(ar.infer_backend(array) == backend for array in result.arrays)


@pytest.mark.parametrize("mode", [None, "direct"], ids=["default-dmrg", "direct"])
def test_density_fit_adaptive_retries_first_rejected_gate_after_fit(mode, monkeypatch):
    state = qtn.MPS_computational_state("000000", dtype="complex128")
    before = state.to_dense().ravel().copy()
    flip_pair = np.kron([[0., 1.], [1., 0.]], [[0., 1.], [1., 0.]])
    gates = [(np.cos(angle) * np.eye(4) + 1j * np.sin(angle) * flip_pair, sites)
             for angle, sites in zip((.31, .42, .25), ((5, 0), (4, 1), (3, 2)))]
    # The last entangler still exceeds the rank cap in the first trial. Its
    # extra local flip makes skipping or double-applying it observable at chi=1.
    last_gate, last_sites = gates[-1]
    gates[-1] = (np.kron([[0., 1.], [1., 0.]], np.eye(2)) @ last_gate, last_sites)
    fit = DensityFit(1, patches=((5, 0), (4, 1), (3, 2)), solver="dmrg", n_steps=1, contraction_opt="greedy")
    run = MpsOptimizer.run
    replay_options = []

    def record_replay_options(optimizer, *args, **kwargs):
        replay_options.append((kwargs.get("fit_block_size"), kwargs.get("fit_init_strategy")))
        return run(optimizer, *args, **kwargs)

    monkeypatch.setattr(MpsOptimizer, "run", record_replay_options)
    mode_options = {} if mode is None else {"reference_mode": mode}
    result, info = fit.run(state, gates=iter(gates), gate_batching="adaptive", return_info=True, **mode_options)
    first, last = info["batches"]
    assert first["reference_replay"]["mode"] == (mode or "dmrg")
    assert replay_options == [(1, "guess-src") if mode is None else (None, None)] * 4
    assert first["gate_indices"] == (0, 1)
    assert last["gate_indices"] == (2,)
    assert first["fit"]["center_site"] == 4
    assert last["fit"]["center_site"] == info["center_site"] == 3
    _assert_canonical_center(result, 3)
    assert info["gate_indices"] == (0, 1, 2)
    assert info["reference_max_bond"] == 4
    assert first["reference_replay"]["next_gate_fidelity"] < info["min_local_fidelity"]
    assert last["reference_replay"]["next_gate_fidelity"] is None
    assert all(value >= info["min_local_fidelity"] for batch in (first, last)
               for value in batch["reference_replay"]["local_fidelities"])
    assert result.max_bond() == 1
    assert result.norm() == pytest.approx(1., abs=2e-12)
    assert abs(np.vdot(before, result.to_dense().ravel())) < 2e-12

    expected = state
    for group in (gates[:2], gates[2:]):
        reference = build_mps_reference(expected, group, max_bond=4, mode=mode, contraction_opt="greedy",
                                        run_options={"cutoff": 0.})
        expected = fit.run(expected, global_target=reference)
    fidelity = abs(np.vdot(result.to_dense().ravel(), expected.to_dense().ravel())) ** 2
    assert fidelity == pytest.approx(1., abs=2e-12)

    with pytest.raises(ValueError, match=r"Gate 0 fails the replay fidelity limits.*reference cap 1"):
        fit.run_adaptive(state, gates, reference_max_bond=1, **mode_options)
    np.testing.assert_array_equal(state.to_dense().ravel(), before)


@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
@pytest.mark.parametrize("backend,mode", [
    ("numpy", "direct"),
    ("numpy", "dmrg"),
    pytest.param("cupy", "direct", marks=pytest.mark.optional),
])
def test_density_fit_adaptive_ignores_roundoff_for_exact_replay(dtype, backend, mode):
    state = qtn.MPS_computational_state("00", dtype=dtype)
    if backend == "cupy":
        cp = pytest.importorskip("cupy")
        try:
            if not cp.cuda.runtime.getDeviceCount():
                pytest.skip("CuPy CUDA device unavailable")
        except cp.cuda.runtime.CUDARuntimeError as exc:
            pytest.skip(str(exc))
        state.apply_to_arrays(cp.asarray)
    flip_pair = np.kron([[0., 1.], [1., 0.]], [[0., 1.], [1., 0.]])
    angles = np.random.default_rng(1907).uniform(.1, .8, 40)
    gates = [(np.cos(a) * np.eye(4) + 1j * np.sin(a) * flip_pair, (0, 1)) for a in angles]
    fit = DensityFit(2, solver="dmrg", n_steps=0, contraction_opt="greedy")

    result, info = fit.run_adaptive(state, gates, reference_mode=mode, min_local_fidelity=1.,
                                   max_batch_infidelity=0., return_info=True)

    batch, = info["batches"]
    assert batch["gate_indices"] == tuple(range(len(gates)))
    assert batch["reference_replay"]["cumulative_infidelity"] == 0.
    angle = angles.sum()
    expected = np.array([np.cos(angle), 0., 0., 1j * np.sin(angle)])
    assert ar.infer_backend(result[0].data) == backend
    actual = ar.to_numpy(result.to_dense()).ravel().astype("complex128")
    actual /= np.linalg.norm(actual)
    np.testing.assert_allclose(actual, expected * np.exp(1j * np.angle(np.vdot(expected, actual))),
                               atol=max(2e-12, 8 * np.finfo(dtype).eps), rtol=0.)


@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
def test_density_fit_adaptive_limits_product_of_local_fidelities(dtype):
    state = qtn.MPS_computational_state("00", dtype=dtype)
    local_loss = 2e-6
    atol = max(2e-12, 2 * np.finfo(dtype).eps)
    x = np.array([[0., 1.], [1., 0.]])
    weak_gate = np.sqrt(1. - local_loss) * np.eye(4) + 1j * np.sqrt(local_loss) * np.kron(x, x)
    gates = [(weak_gate, (0, 1))] * 3
    fit = DensityFit(1, patches=((0, 1),), solver="dmrg", n_steps=0, contraction_opt="greedy")
    options = dict(reference_max_bond=1, reference_mode="direct", return_info=True)

    _, info = fit.run(state, gates=gates, **options)
    first, second = info["batches"]
    assert info["max_batch_infidelity"] == 5e-6
    assert info["min_local_fidelity"] == 0.999995
    assert first["gate_indices"] == (0, 1)
    assert second["gate_indices"] == (2,)
    first_replay = first["reference_replay"]
    assert first_replay["next_gate_fidelity"] > info["min_local_fidelity"]
    assert first_replay["next_batch_infidelity"] > info["max_batch_infidelity"]
    expected_trial_loss = 1. - (1. - local_loss)**3
    assert first_replay["next_batch_infidelity"] == pytest.approx(expected_trial_loss, abs=atol)
    for batch in (first, second):
        replay = batch["reference_replay"]
        expected_fidelity = (1. - local_loss)**len(batch["gate_indices"])
        assert replay["cumulative_fidelity"] == pytest.approx(expected_fidelity, abs=atol)
        assert replay["cumulative_infidelity"] == pytest.approx(1. - expected_fidelity, abs=atol)
    assert second["reference_replay"]["next_batch_infidelity"] is None

    _, relaxed = fit.run_adaptive(state, gates, max_batch_infidelity=7e-6, **options)
    batch, = relaxed["batches"]
    assert batch["gate_indices"] == (0, 1, 2)
    assert batch["reference_replay"]["cumulative_infidelity"] == pytest.approx(expected_trial_loss, abs=atol)


@pytest.mark.optional
@pytest.mark.parametrize("sites", [(0, 1), (2, 0, 1)])
def test_density_fit_adaptive_cupy_rechecks_real_loss_near_roundoff(sites):
    cp = pytest.importorskip("cupy")
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip("CuPy CUDA device unavailable")
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(str(exc))
    state = qtn.MPS_computational_state("000", dtype="complex64")
    state.apply_to_arrays(cp.asarray)
    size = 2 ** len(sites)
    loss = 1.5e-6
    gate = np.sqrt(1. - loss) * np.eye(size) + 1j * np.sqrt(loss) * np.eye(size)[::-1]
    fit = DensityFit(1, solver="dmrg", n_steps=0, contraction_opt="greedy")
    options = dict(reference_mode="direct", reference_max_bond=1, return_info=True)

    with pytest.raises(ValueError, match="Gate 0 fails the replay fidelity limits"):
        fit.run_adaptive(state, [(gate, sites)], max_batch_infidelity=1e-6, **options)

    _, info = fit.run_adaptive(state, [(gate, sites)], max_batch_infidelity=2e-6, **options)
    batch, = info["batches"]
    assert batch["reference_replay"]["cumulative_infidelity"] == pytest.approx(loss, abs=2e-12)


def test_density_fit_adaptive_initial_cap_rechecks_real_loss_near_roundoff():
    loss = 2e-7
    ket = np.array([np.sqrt(1. - loss), 0., 0., np.sqrt(loss)], dtype="float32")
    state = qtn.MatrixProductState.from_dense(ket, dims=(2, 2), cutoff=0.)
    fit = DensityFit(1, solver="dmrg", n_steps=0, contraction_opt="greedy")

    with pytest.raises(ValueError, match="Initial MPS compression exceeds the replay fidelity limits"):
        fit.run_adaptive(state, [(np.eye(2), (0,))], reference_mode="direct", reference_max_bond=1,
                         max_batch_infidelity=1e-7)


@pytest.mark.parametrize("adjoint", [False, True])
def test_density_fit_adaptive_mountain_order_preserves_diagonal_and_nondiagonal_circuit(adjoint):
    state = qtn.MPS_rand_state(5, 2, dtype="complex128", seed=113)
    vec = state.to_dense().ravel()
    zz = np.diag(np.exp(-.39j * np.array([1., -1., -1., 1.])))
    x = np.array([[0., 1.], [1., 0.]])
    gates = [(zz, (4, 0)), (zz, (0, 1)), (x, (0,)), (zz, (3, 0)), (zz, (4, 2)), (x, (4,))]
    fit = DensityFit(4, patches=((4, 0, 2),), solver="dmrg", n_steps=0, contraction_opt="greedy")

    result, info = fit.run(state, gates=gates, gate_batching="adaptive", gate_order="mountain",
                           reference_mode="direct", adjoint=adjoint, return_info=True)
    indices = info["gate_indices"]
    assert sorted(indices) == list(range(len(gates)))
    assert len(info["batches"]) == 1
    if adjoint:
        assert indices.index(2) < indices.index(0)
        assert indices.index(2) < indices.index(1)
        assert indices.index(3) < indices.index(2)
        directed = [(gate.conj().T, sites) for gate, sites in reversed(gates)]
    else:
        # These first two gates share site 0, so disjoint scheduling alone
        # could not reverse them. The intervening X still acts in order.
        assert indices.index(1) < indices.index(0) < indices.index(2) < indices.index(3)
        directed = gates
    exact = _evolve(vec, directed, state.L)
    assert abs(np.vdot(exact / np.linalg.norm(exact), result.to_dense().ravel())) ** 2 == pytest.approx(1., abs=2e-12)


@pytest.mark.parametrize(("options", "message"), [
    ({"gate_mode": "exact"}, "gate_mode must be"),
    ({"gate_mode": "gate-exact"}, "gate_mode requires gates"),
    ({"gate_mode": "gate-exact", "gates": (), "gate_batching": "adaptive"}, "sized batches"),
    ({"gate_mode": "gate-exact", "gates": (), "reference_max_bond": 2}, "layered target"),
    ({"gate_mode": "gate-exact", "gates": (), "gate_batch_size": 0}, "gate_batch_size must be positive"),
    ({"gate_mode": "gate-compressed", "gates": (), "gate_batch_size": 2}, "gate_batch_size requires"),
    ({"gate_mode": "gate-exact", "gates": (), "gate_batch_size": 2, "gate_batching": "whole"},
     "gate_batch_size requires"),
    ({"gate_mode": "gate-exact", "gates": (), "gate_batch_size": 2, "rdm_targets": {}}, "automatic RDM targets"),
    ({"gate_batching": "per-gate"}, "gate_batching must be"),
    ({"gate_batching": "adaptive"}, "requires gates"),
    ({"gate_batching": "adaptive", "gates": (), "rdm_targets": {}}, "builds full-chain batch targets"),
    ({"gate_batching": "adaptive", "gates": (), "reference_rdms": False}, "Use whole-block batching"),
    ({"gate_batching": "whole", "gates": (), "gate_order": "mountain"}, "require gate_batching='adaptive'"),
])
def test_density_fit_rejects_incompatible_gate_batching_options(options, message):
    state = qtn.MPS_computational_state("00", dtype="complex128")
    fit = DensityFit(1, contraction_opt="greedy")
    with pytest.raises(ValueError, match=message):
        fit.run(state, **options)


@pytest.mark.parametrize("mode", ["direct", "dmrg"])
@pytest.mark.parametrize("adaptive", [False, True], ids=["whole-block", "adaptive"])
def test_density_fit_replays_wide_gate_with_custom_site_tags(mode, adaptive):
    state = qtn.MPS_rand_state(6, 3, dtype="complex128", seed=8, site_tag_id="site-{}", site_ind_id="phys-{}")
    for site in range(state.L):
        state[site].add_tag(f"metadata-{site}")
    before = state.to_dense().ravel().copy()
    rng = np.random.default_rng(22)
    gate, _ = np.linalg.qr(rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8)))
    mapper = OneDMap(2, 3, mode="snake")
    _, coordinate_to_site = mapper.build()
    coordinates = {site: coord for coord, site in coordinate_to_site.items()}
    sites = (4, 0, 2)
    support = tuple(coordinates[site] for site in sites)
    fit = DensityFit(8, patches=(support,), mapper=mapper, solver="dmrg", n_steps=0, contraction_opt="greedy")
    if adaptive:
        result = fit.run_adaptive(state, [(gate, support)], reference_mode=mode, gate_order="mountain", adjoint=True)
    else:
        result = fit.run(state, gates=[(gate, support)], gate_batching="whole", reference_mode=mode, adjoint=True)

    expected = _evolve(before, [(gate.conj().T, sites)], state.L)
    fidelity = abs(np.vdot(expected / np.linalg.norm(expected), result.to_dense().ravel())) ** 2
    assert fidelity == pytest.approx(1., abs=2e-12)
    assert result.site_tag_id == state.site_tag_id
    assert result.site_ind_id == state.site_ind_id
    for site in range(state.L):
        assert result[site].tags == state[site].tags
    np.testing.assert_array_equal(state.to_dense().ravel(), before)


@pytest.mark.parametrize("automatic", [False, True], ids=["supplied", "automatic"])
def test_density_fit_default_seed_directly_compresses_mps_reference(automatic):
    pytest.importorskip("jax")
    state = qtn.MPS_rand_state(6, 2, dtype="complex128", seed=27)
    gates = _circuit()
    patches = ((3, 0), (4, 1))
    reference = build_mps_reference(state, gates, max_bond=4, contraction_opt="greedy")
    reference_vector = reference.to_dense().ravel().copy()
    assert reference.max_bond() == 4
    expected = qtn.tensor_network_1d_compress(
        reference, method="direct", max_bond=2, cutoff=0., optimize="greedy",
    ).to_dense().ravel()
    expected /= np.linalg.norm(expected)

    target_options = {"reference_max_bond": 4} if automatic else {"global_target": reference}
    fit = DensityFit(2, patches=patches, n_steps=0, contraction_opt="greedy")
    result, info = fit.run(state, gates=gates, reference_rdms=False, return_info=True, **target_options)

    assert result.max_bond() == 2
    np.testing.assert_allclose(result.to_dense().ravel(), expected, atol=2e-12)
    np.testing.assert_array_equal(reference.to_dense().ravel(), reference_vector)
    exact = _evolve(state.to_dense().ravel(), gates, 6)
    exact /= np.linalg.norm(exact)
    error = np.mean([np.linalg.norm(_rdm(expected, patch, 6) - _rdm(exact, patch, 6))**2 for patch in patches])
    assert info["density_error"] == pytest.approx(error, abs=2e-12)
    assert info["initial_fidelity"] == pytest.approx(abs(np.vdot(reference_vector, expected))**2, abs=2e-12)


@pytest.mark.optional
def test_cupy_density_fit_with_zero_weights_needs_no_autodiff(monkeypatch):
    cp = pytest.importorskip("cupy")
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip("CuPy CUDA device unavailable")
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(str(exc))

    def unexpected_autodiff(*args):
        pytest.fail("A zero-objective fit must keep the initializer on CuPy.")

    monkeypatch.setattr("pepsy.fitting.density._cupy_autodiff", unexpected_autodiff)
    state = qtn.MPS_computational_state("00", dtype="complex128")
    state.apply_to_arrays(cp.asarray)
    result, info = DensityFit(1, global_weight=0., density_weight=0., contraction_opt="greedy").run(
        state, return_info=True,
    )

    assert all(isinstance(array.data, cp.ndarray) for array in result)
    assert info["loss"] == 0.
    assert info["history"] == []


@pytest.mark.optional
@pytest.mark.parametrize("autodiff_backend", ["torch", "jax"])
@pytest.mark.parametrize("density_mpo,dtype", [
    pytest.param(False, "complex128", id="gates-double"),
    pytest.param(False, "complex64", id="gates-single"),
    pytest.param(True, "complex128", id="density-mpo"),
])
def test_cupy_density_fit_keeps_preparation_on_cuda(autodiff_backend, density_mpo, dtype, monkeypatch):
    cp = pytest.importorskip("cupy")
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip("CuPy CUDA device unavailable")
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(str(exc))
    library = pytest.importorskip(autodiff_backend)
    if autodiff_backend == "jax":
        try:
            library.devices("gpu")
        except RuntimeError as exc:
            pytest.skip(str(exc))
    elif not library.cuda.is_available():
        pytest.skip("Torch CUDA device unavailable")

    from pepsy.solvers.gradient import GradientOptimizer

    if density_mpo:
        y = np.array([[0, -1j], [1j, 0]])
        mixed = np.eye(2) / 2 + .15 * y
        state = qtn.MPO_product_operator([mixed, mixed.conj(), mixed])
        step = qtn.MPO_rand(3, 2, dtype="complex128", seed=47)
        step.apply_to_arrays(cp.asarray)
        run_options = {"mpo": step}
        patches, chi = ((2, 0), (0, 1), (1,)), 1
    else:
        state = qtn.MPS_rand_state(6, 2, dtype=dtype, seed=27)
        gates = [(cp.asarray(gate, dtype=dtype), support) for gate, support in _circuit()]
        run_options = {"gates": gates, "reference_rdms": False, "reference_max_bond": 4}
        patches, chi = ((0, 3), (1, 4)), 2
    state.apply_to_arrays(cp.asarray)
    device = state[0].data.__dlpack_device__()
    as_numpy = ar.to_numpy
    optimize = GradientOptimizer.run
    compress = qtn.tensor_network_1d_compress
    compressed_on_cuda = []

    def check_to_numpy(array, *args, **kwargs):
        assert not isinstance(array, cp.ndarray) or array.ndim == 0
        return as_numpy(array, *args, **kwargs)

    def check_compression(network, *args, **kwargs):
        assert all(isinstance(tensor.data, cp.ndarray) for tensor in network)
        compressed_on_cuda.append(True)
        return compress(network, *args, **kwargs)

    def check_optimization(self, *, params_init, **kwargs):
        assert all(ar.infer_backend(array) == autodiff_backend and array.__dlpack_device__() == device
                   for array in params_init.values())
        return optimize(self, params_init=params_init, **kwargs)

    monkeypatch.setattr(ar, "to_numpy", check_to_numpy)
    monkeypatch.setattr(qtn, "tensor_network_1d_compress", check_compression)
    monkeypatch.setattr(GradientOptimizer, "run", check_optimization)
    fit = DensityFit(chi, patches=patches, n_steps=3, warmup_sweeps=1,
                     autodiff_backend=autodiff_backend, contraction_opt="greedy")
    result, info = fit.run(state, return_info=True, **run_options)

    assert compressed_on_cuda and info["history"]
    assert len(info["warmup_density_errors"]) == 2
    assert info["loss"] < info["initial_loss"]
    assert all(isinstance(tensor.data, cp.ndarray) and tensor.data.dtype == dtype
               and tensor.data.__dlpack_device__() == device for tensor in result)
    if density_mpo:
        dense = result.to_dense()
        cp.testing.assert_allclose(cp.trace(dense), 1., atol=1e-12)
        cp.testing.assert_allclose(dense, dense.conj().T, atol=1e-12)
    else:
        cp.testing.assert_allclose(result.norm(), 1., atol=4 * np.finfo(dtype).eps)
    if dtype == "complex64":
        fit.n_steps = 0
        _, seed = fit.run(state, return_info=True, **run_options)
        assert info["initial_loss"] == pytest.approx(seed["loss"], abs=2e-6)


@pytest.mark.parametrize("mpo_input", [False, True])
def test_compressed_reference_preserves_source_and_order(mpo_input, monkeypatch):
    state = qtn.MPS_rand_state(6, 2, dtype="complex128", seed=13)
    before = state.to_dense().copy()
    if mpo_input:
        operator = qtn.MPO_rand(6, 2, dtype="complex128", seed=19)
        original_operator = operator.to_dense().copy()
        gate_with_submpo = qtn.MatrixProductState.gate_with_submpo_
        optimizers = []

        def record_compression(mps, *args, **kwargs):
            optimizers.append(kwargs.get("optimize"))
            return gate_with_submpo(mps, *args, **kwargs)

        monkeypatch.setattr(qtn.MatrixProductState, "gate_with_submpo_", record_compression)
        reference = build_mps_reference(state, mpo=operator, max_bond=4, contraction_opt="greedy")
        assert optimizers == ["greedy"]
        exact = original_operator @ before
        np.testing.assert_array_equal(operator.to_dense(), original_operator)
    else:
        reference = build_mps_reference(state, _circuit(), max_bond=4, mode="perm", contraction_opt="greedy")
        exact = _evolve(before, _circuit(), 6)
    assert reference.max_bond() <= 4
    np.testing.assert_allclose(reference.norm(), 1., atol=1e-13)
    np.testing.assert_array_equal(state.to_dense(), before)
    assert abs(np.vdot(reference.to_dense().ravel(), exact.ravel() / np.linalg.norm(exact))) > .9
    if mpo_input:
        np.testing.assert_allclose(reference.to_dense().ravel(), exact.ravel() / np.linalg.norm(exact), atol=5e-13)
    else:
        # At the full six-site Schmidt ceiling, gate replay and permutation
        # restoration must recover the uncompressed circuit, not merely a
        # normalized low-rank approximation.
        full = build_mps_reference(state, _circuit(), max_bond=8, mode="perm", contraction_opt="greedy")
        np.testing.assert_allclose(full.to_dense().ravel(), exact, atol=5e-13)
    with pytest.raises(ValueError, match="control events"):
        build_mps_reference(state, [("measure", "Z", (0,))], max_bond=2)
    with pytest.raises(ValueError, match="control events"):
        build_mps_reference(state, [("leakage", .1, 0)], max_bond=2)


@pytest.mark.parametrize("backend", ["jax", "torch"])
@pytest.mark.parametrize("reuse_environments", [False, True])
def test_mps_targets_are_independent_and_cache_fresh_data(backend, reuse_environments):
    library = pytest.importorskip(backend)
    patches = ((3, 0), (2,), (5, 1, 4))
    state = qtn.MPS_rand_state(6, 2, dtype="complex128", seed=7)
    vector = state.to_dense().ravel()
    reference = qtn.MPS_rand_state(6, 3, dtype="complex128", seed=9)
    target = _evolve(vector, _circuit(), 6)
    rdms = {p: _rdm(target, p, 6) for p in patches}
    if backend == "torch":
        state.apply_to_arrays(library.as_tensor)
    fit = DensityFit(2, patches=patches, initial_guess="previous", n_steps=0,
                     global_weight=.37, density_weight=1.9, contraction_opt="greedy",
                     reuse_rdm_environments=reuse_environments)
    for repeat in range(2):
        if repeat:
            reference[0].modify(data=reference[0].data * np.array([1., -1j]))
            target = _evolve(target, _circuit(), 6)
            rdms = {p: _rdm(target, p, 6) for p in patches}
            fit.global_weight = .61
        _, info = fit.run(state, rdm_targets=rdms, global_target=reference, return_info=True)
        local = np.mean([np.linalg.norm(_rdm(vector, p, 6) - rdms[p]) ** 2 for p in patches])
        ref = reference.to_dense().ravel()
        fidelity = abs(np.vdot(ref, vector)) ** 2 / (np.vdot(ref, ref).real * np.vdot(vector, vector).real)
        assert info["density_error"] == pytest.approx(local, abs=1e-12)
        assert info["fidelity"] == pytest.approx(fidelity, abs=1e-12)
        assert info["loss"] == pytest.approx(fit.global_weight * (1 - fidelity) + 1.9 * local, abs=1e-12)
        assert info["reused_loss_layout"] == bool(repeat)


def test_reused_mps_rdm_environments_match_weighted_autodiff_fit():
    pytest.importorskip("jax")
    state = qtn.MPS_rand_state(6, 2, dtype="complex128", seed=31)
    reference = qtn.MPS_rand_state(6, 3, dtype="complex128", seed=32)
    patches = ((5, 1, 4, 0), (5, 1, 3, 0), (4, 0), (2,))
    evolved = _evolve(state.to_dense().ravel(), _circuit(), 6)
    targets = {patch: _rdm(evolved, patch, 6) for patch in patches}
    settings = dict(patches=patches, initial_guess="previous", n_steps=4,
                    solver="scipy-L-BFGS-B", global_weight=.02, density_weight=.98,
                    contraction_opt="greedy")
    baseline_fit = DensityFit(2, reuse_rdm_environments=False, **settings)
    shared_fit = DensityFit(2, **settings)
    assert shared_fit.reuse_rdm_environments
    inputs = dict(global_target=reference, rdm_targets=targets, return_info=True)
    baseline, baseline_info = baseline_fit.run(state, **inputs)
    shared, shared_info = shared_fit.run(state, **inputs)
    assert shared_info["loss"] < shared_info["initial_loss"]
    for key in ("initial_loss", "loss", "density_error", "fidelity"):
        assert shared_info[key] == pytest.approx(baseline_info[key], abs=1e-11)
    np.testing.assert_allclose(shared.to_dense(), baseline.to_dense(), atol=2e-9)
    assert shared.max_bond() == baseline.max_bond() == 2


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_mps_rdm_solve_and_constrained_global_refinement(backend):
    library = pytest.importorskip(backend)
    state = qtn.MPS_rand_state(4, 2, dtype="complex128", seed=31)
    reference = qtn.MPS_rand_state(4, 3, dtype="complex128", seed=32)
    vector = reference.to_dense().ravel()
    patches = ((0,), (1,), (2,), (3,))
    rdms = {p: _rdm(vector, p, 4) for p in patches}
    before = state.to_dense().copy()
    if backend == "torch":
        state.apply_to_arrays(library.as_tensor)
    tensor_snapshots = [np.asarray(tensor.data).copy() for tensor in state]
    fit = DensityFit(2, patches=patches, initial_guess="previous", warmup_sweeps=2, local_slack=.05,
                     n_steps=5, refine_steps=6, contraction_opt="greedy")
    result, info = fit.run(state, rdm_targets=rdms, global_target=reference, return_info=True)
    assert info["density_error"] <= info["local_density_limit"]
    assert info["local_reference_density_error"] < info["initial_density_error"]
    assert info["refinement_error"] <= info["local_reference_refinement_error"]
    assert result.max_bond() <= 2
    np.testing.assert_allclose(np.asarray(result.to_dense()).conj().T @ np.asarray(result.to_dense()), 1., atol=1e-12)
    np.testing.assert_allclose(np.asarray(state.to_dense()), before, atol=1e-14)
    for tensor, snapshot in zip(state, tensor_snapshots):
        np.testing.assert_array_equal(np.asarray(tensor.data), snapshot)
    # The same supplied targets also support a genuinely local-only solve.
    fit = DensityFit(2, patches=patches, initial_guess="previous", n_steps=4, contraction_opt="greedy")
    _, local = fit.run(state, rdm_targets=rdms, return_info=True)
    assert "fidelity" not in local
    assert local["density_error"] < local["initial_density_error"]


def test_mpo_local_targets_survive_independent_mps_reference():
    pytest.importorskip("jax")
    state = qtn.MPS_rand_state(4, 2, dtype="complex128", seed=1)
    operator = qtn.MPO_rand(4, 2, dtype="complex128", seed=2)
    reference = qtn.MPS_rand_state(4, 2, dtype="complex128", seed=3)
    patches = ((3, 0), (1, 2))
    target = operator.to_dense() @ state.to_dense()
    vector = state.to_dense().ravel()
    fit = DensityFit(2, patches=patches, initial_guess="previous", n_steps=0, contraction_opt="greedy")
    _, info = fit.run(state, operator, global_target=reference, return_info=True)
    expected = np.mean([np.linalg.norm(_rdm(vector, p, 4) - _rdm(target.ravel(), p, 4)) ** 2 for p in patches])
    assert info["density_error"] == pytest.approx(expected, abs=1e-12)
    assert info["local_target_source"] == "evolution_mpo"


@pytest.mark.parametrize("patches", [(), ((3, 0),)])
def test_mpo_weighted_expectation_keeps_all_layers_with_capped_reference(patches, monkeypatch):
    state = qtn.MPS_rand_state(4, 2, dtype="complex128", seed=43)
    step = qtn.MPO_rand(4, 2, dtype="complex128", seed=44)
    z = np.diag([1., -1.])
    observable = qtn.MPO_product_operator((z, np.eye(2), np.eye(2), z))
    weight, fixed_weight, fixed_reference = .7, .3, -.4
    fit = DensityFit(2, patches=patches, initial_guess="previous", solver="dmrg", n_steps=0,
                     observables=((observable, weight), (observable, fixed_weight, fixed_reference)),
                     contraction_opt="greedy")
    contract = qtn.TensorNetwork.contract
    layered_calls = []

    def track_contraction(network, tags=all, *args, **kwargs):
        if network.num_tensors == 5 * state.L:
            layered_calls.append((tags, kwargs.get("optimize")))
        return contract(network, tags, *args, **kwargs)

    monkeypatch.setattr(qtn.TensorNetwork, "contract", track_contraction)
    result, info = fit.run(state, step, reference_max_bond=1, return_info=True)

    evolved = (step.to_dense() @ state.to_dense()).ravel()
    dense_observable = observable.to_dense()
    expected = np.vdot(evolved, dense_observable @ evolved) / np.vdot(evolved, evolved)
    fitted = result.to_dense().ravel()
    measured = np.vdot(fitted, dense_observable @ fitted)
    error = weight * abs(expected - measured)**2 + fixed_weight * abs(fixed_reference - measured)**2
    assert info["global_target_source"] == "compressed_reference"
    assert info["observable_error"] == pytest.approx(error, abs=2e-12)
    assert layered_calls == [(all, fit.contraction_opt)]


def test_independent_target_gradient_matches_finite_difference(monkeypatch):
    jax = pytest.importorskip("jax")
    from pepsy.solvers.gradient import GradientOptimizer

    original = GradientOptimizer.run
    checked = []

    def run(self, *, params_init, loss_fn, **kwargs):
        name = next(iter(params_init))
        index = (0,) * params_init[name].ndim

        def probe(epsilon):
            params = dict(params_init)
            params[name] = params[name].at[index].add(epsilon)
            return loss_fn(params)

        step = 1e-5
        derivative = jax.grad(probe)(0.)
        difference = (probe(step) - probe(-step)) / (2 * step)
        np.testing.assert_allclose(derivative, difference, atol=2e-8, rtol=1e-6)
        checked.append(True)
        return original(self, params_init=params_init, loss_fn=loss_fn, **kwargs)

    monkeypatch.setattr(GradientOptimizer, "run", run)
    state = qtn.MPS_rand_state(4, 2, dtype="complex128", seed=44)
    reference = qtn.MPS_rand_state(4, 3, dtype="complex128", seed=45)
    patches = ((3, 0), (1, 2))
    targets = {p: np.eye(4, dtype=complex) / 4 for p in patches}
    fit = DensityFit(2, patches=patches, initial_guess="previous", n_steps=3, global_weight=.23,
                     contraction_opt="greedy")
    _, info = fit.run(state, rdm_targets=targets, global_target=reference, return_info=True)
    assert checked and info["loss"] < info["initial_loss"]


@pytest.mark.parametrize("global_weight", [0., .7])
def test_optional_global_term_and_global_only_fit(global_weight):
    pytest.importorskip("jax")
    state = qtn.MPS_rand_state(4, 2, dtype="complex128", seed=51)
    reference = qtn.MPS_rand_state(4, 3, dtype="complex128", seed=52)
    fit = DensityFit(2, density_weight=0., global_weight=global_weight, initial_guess="previous",
                     n_steps=4, contraction_opt="greedy")
    _, info = fit.run(state, global_target=reference, return_info=True)
    if global_weight:
        assert info["loss"] < info["initial_loss"]
        assert info["fidelity"] > info["initial_fidelity"]
    else:
        assert "fidelity" not in info
        assert info["loss"] == 0.


def test_independent_target_validation_and_physical_index_alignment():
    pytest.importorskip("jax")
    state = qtn.MPS_rand_state(4, 2, dtype="complex128", seed=61)
    state.site_tag_id = "source{}"
    state.site_ind_id = "s{}"
    reference = qtn.MPS_rand_state(4, 2, dtype="complex128", seed=62)
    reference.site_tag_id = "ref{}"
    reference.site_ind_id = "r{}"
    reference.reindex_({reference.bond(0, 1): state.site_ind(0)})
    expected = abs(np.vdot(state.to_dense().ravel(), reference.to_dense().ravel())) ** 2
    fit = DensityFit(2, density_weight=0., n_steps=0, initial_guess="previous", contraction_opt="greedy")
    result, info = fit.run(state, global_target=reference, return_info=True)
    assert result.site_tag_id == state.site_tag_id
    assert result.site_ind_id == state.site_ind_id
    assert reference.site_ind_id == "r{}"
    assert info["fidelity"] == pytest.approx(expected, abs=1e-12)
    with pytest.raises(ValueError, match="physical dimensions"):
        fit.run(state, global_target=qtn.MPS_rand_state(3, 2))
    with pytest.raises(ValueError, match="global_weight"):
        DensityFit(2, global_weight=-1.)


@pytest.mark.parametrize("backend,method", [("jax", "trust-krylov"), ("torch", "trust-ncg")])
def test_independent_mps_targets_support_hessian_products(backend, method):
    library = pytest.importorskip(backend)
    state = qtn.MPS_rand_state(4, 2, dtype="complex128", seed=71)
    reference = qtn.MPS_rand_state(4, 2, dtype="complex128", seed=72)
    if backend == "torch":
        state.apply_to_arrays(library.as_tensor)
    patches = ((3, 0), (1, 2))
    rdms = {patch: np.eye(4, dtype=complex) / 4 for patch in patches}
    fit = DensityFit(2, patches=patches, initial_guess="previous", n_steps=3,
                     solver_options={"method": method}, contraction_opt="greedy")
    _, info = fit.run(state, rdm_targets=rdms, global_target=reference, return_info=True)
    assert info["loss"] < info["initial_loss"]


@pytest.mark.parametrize("evaluator,gate_dtype", [("general", "complex64"),
                                                ("general", "complex128"), ("ising", "complex128")])
def test_single_precision_lightcones_return_usable_normalized_rdms(evaluator, gate_dtype):
    pytest.importorskip("jax")
    state = qtn.MPS_rand_state(4, 2, dtype="complex64", seed=83)
    snapshots = [tensor.data.copy() for tensor in state]
    patches = ((3, 0), (2,))
    if evaluator == "general":
        rotation = np.array([[np.cos(.2), -1j * np.sin(.2)],
                             [-1j * np.sin(.2), np.cos(.2)]], dtype=gate_dtype)
        gates = [(rotation, (0,))]
        cone = CircuitLightCone(4, gates, patches, contraction_opt="greedy")
    else:
        edges = ((0, 1), (1, 2), (2, 3), (3, 0))
        cone = IsingLightCone(4, edges, patches,
                             x_angle=.2, zz_angle=.1, contraction_opt="greedy")
        rotation = np.array([[np.cos(.2), -1j * np.sin(.2)],
                             [-1j * np.sin(.2), np.cos(.2)]])
        zz = np.diag(np.exp(-.1j * np.array([1., -1., -1., 1.])))
        onsite = [(rotation, (site,)) for site in range(4)]
        gates = onsite + [(zz, edge) for edge in edges] + onsite
    vector = _evolve(state.to_dense().astype(np.complex128), gates, 4)
    panels = cone(state)
    for patch, panel in panels.items():
        tolerance = 8 * np.finfo(panel.real.dtype).eps
        np.testing.assert_allclose(panel, panel.conj().T, atol=tolerance, rtol=0.)
        np.testing.assert_allclose(np.trace(panel), 1., atol=tolerance, rtol=0.)
        np.testing.assert_allclose(panel, _rdm(vector, patch, 4), atol=3e-6, rtol=0.)
    DensityFit(2, patches=patches, n_steps=0, contraction_opt="greedy").run(state, rdm_targets=panels)
    for tensor, snapshot in zip(state, snapshots):
        np.testing.assert_array_equal(tensor.data, snapshot)


@pytest.mark.parametrize("exponent", [-400., 400.])
def test_mps_reference_ignores_canceling_stored_scale(exponent):
    state = qtn.MPS_rand_state(4, 2, dtype="complex128", seed=84)
    vector = state.to_dense().copy()
    state.exponent = exponent
    reference = build_mps_reference(state, [], max_bond=2, contraction_opt="greedy")
    assert state.exponent == exponent
    np.testing.assert_allclose(reference.to_dense(), vector / np.linalg.norm(vector), atol=2e-13)


def test_torch_reference_freezes_nonleaf_input_without_mutation():
    torch = pytest.importorskip("torch")
    state = qtn.MPS_rand_state(4, 2, dtype="complex128", seed=85)
    theta = torch.tensor(.2, dtype=torch.float64, requires_grad=True)
    state.apply_to_arrays(lambda array: torch.tensor(array) * torch.exp(theta))
    snapshots = [tensor.data.detach().clone() for tensor in state]
    before = state.to_dense().detach().numpy()
    x = torch.tensor([[0., 1.], [1., 0.]], dtype=torch.complex128)
    gate = torch.matrix_exp(-1j * theta * x)
    reference = build_mps_reference(state, [(gate, (0,))], max_bond=2, contraction_opt="greedy")
    expected = _evolve(before, [(gate.detach().numpy(), (0,))], 4)
    assert all(not tensor.data.requires_grad for tensor in reference)
    np.testing.assert_allclose(reference.to_dense().numpy().ravel(), expected, atol=2e-13)
    for tensor, snapshot in zip(state, snapshots):
        assert tensor.data.grad_fn is not None
        torch.testing.assert_close(tensor.data, snapshot, atol=0., rtol=0.)


def test_density_mpo_reference_aligns_independent_coefficient_names():
    pytest.importorskip("jax")
    state = qtn.MPO_rand_herm(3, 2, dtype="complex128", seed=86) + 5 * qtn.MPO_identity(3)
    reference = qtn.MPO_rand_herm(3, 2, dtype="complex128", seed=87) + 5 * qtn.MPO_identity(3)
    state.upper_ind_id = "_densityfit{}"
    # These legs become internal and collide with the candidate coefficient
    # names. Both those internals and the open reference names must align safely.
    reference.upper_ind_id = "__densityfit{}"
    fit = DensityFit(4, n_steps=0, initial_guess="previous", contraction_opt="greedy")
    result, info = fit.run(state, global_target=reference, return_info=True)
    target = reference.to_dense()
    expected = np.linalg.norm(result.to_dense() - target / np.trace(target)) ** 2
    assert info["hilbert_schmidt_error"] == pytest.approx(expected, abs=2e-13)
    assert reference.upper_ind_id == "__densityfit{}"


def test_global_reference_tags_do_not_replace_candidate_site_tags():
    pytest.importorskip("jax")
    state = qtn.MPS_rand_state(4, 2, dtype="complex128", seed=91)
    reference = qtn.MPS_rand_state(4, 2, dtype="complex128", seed=92)
    state[0].add_tag("source-extra")
    reference[0].add_tag("reference-extra")
    result = DensityFit(2, n_steps=0, contraction_opt="greedy").run(state, global_target=reference)
    for site in range(state.L):
        assert result[site].tags == state[site].tags
    assert "reference-extra" in reference[0].tags


@pytest.mark.parametrize("density_mpo", [False, True])
@pytest.mark.parametrize("with_reference", [False, True])
def test_auxiliary_tags_cannot_become_wrong_site_tags(density_mpo, with_reference):
    pytest.importorskip("jax")
    zero, one = np.diag([1., 0.]), np.diag([0., 1.])
    if density_mpo:
        state = qtn.MPO_product_operator([zero, zero])
        target = qtn.MPO_product_operator([one, zero])
    else:
        state = qtn.MPS_computational_state("00")
        target = qtn.MPS_computational_state("10")
    state.site_tag_id = "source{}"
    step = qtn.MPO_product_operator([np.fliplr(np.eye(2)), np.eye(2)])
    target.site_tag_id = "reference{}"
    for auxiliary in (step, target):
        auxiliary[0].add_tag(state.site_tag(1))
    fit = DensityFit(1, patches=((1,), (0,)), n_steps=0, contraction_opt="greedy")

    result, info = fit.run(state, step, global_target=target if with_reference else None, return_info=True)

    np.testing.assert_allclose(result.to_dense(), target.to_dense(), atol=1e-12)
    assert info["density_error"] == pytest.approx(0., abs=1e-12)
    assert state.site_tag(1) not in result[0].tags
    assert all(state.site_tag(1) in auxiliary[0].tags for auxiliary in (step, target))


@pytest.mark.parametrize("density_mpo", [False, True])
def test_invalid_evolution_target_is_reported_even_with_a_valid_global_reference(density_mpo):
    pytest.importorskip("jax")
    state = (qtn.MPO_product_operator([np.diag([1., 0.])] * 2) if density_mpo
             else qtn.MPS_computational_state("00"))
    step = qtn.MPO_product_operator([np.zeros((2, 2)), np.eye(2)])
    options = dict(n_steps=0, contraction_opt="greedy")
    quantity = "trace" if density_mpo else "norm"

    with pytest.raises(ValueError, match=f"evolution MPO local target must have a finite, positive {quantity}"):
        DensityFit(1, **options).run(state, step, global_target=state)

    result = DensityFit(1, density_weight=0., **options).run(state, step, global_target=state)
    np.testing.assert_allclose(result.to_dense(), state.to_dense(), atol=1e-12)


@pytest.mark.parametrize(("refine_solver", "use_nlopt"), [("auto", True), ("auto", False), ("trust-constr", True)],
                         ids=["mma-default", "scipy-fallback", "scipy-override"])
def test_rdm_first_refinement_can_use_only_a_weighted_observable(monkeypatch, refine_solver, use_nlopt):
    pytest.importorskip("jax")
    if use_nlopt and refine_solver == "auto":
        pytest.importorskip("nlopt")
    elif not use_nlopt:
        monkeypatch.setitem(sys.modules, "nlopt", None)
    state = qtn.MPS_computational_state("00")
    x = np.fliplr(np.eye(2))
    observable = qtn.MPO_product_operator([x, np.eye(2)])
    reference = qtn.MPS_product_state([np.ones(2) / np.sqrt(2), np.array([1., 0.])])
    # The RDM on site 1 leaves the observable on site 0 free to improve.
    fit = DensityFit(
        1, patches=((1,),), initial_guess="previous", global_weight=0., local_slack=.1,
        observables=[(observable, .7)], n_steps=0, refine_steps=15, refine_solver=refine_solver,
        contraction_opt="greedy",
    )
    result, info = fit.run(state, global_target=reference, rdm_targets={(1,): np.diag([.9, .1])},
                           return_info=True)

    vector = result.to_dense().ravel()
    expectation = np.vdot(vector, observable.to_dense() @ vector).real
    expected = "mma" if use_nlopt and refine_solver == "auto" else "trust-constr"
    assert info["refinement_solver"] == expected
    assert info["refinement_accepted"]
    assert info["density_error"] <= info["local_density_limit"]
    assert expectation > .95
    assert info["refinement_error"] == pytest.approx(.7 * (1 - expectation) ** 2, abs=1e-12)
    assert info["local_reference_refinement_error"] == pytest.approx(.7)
    if not use_nlopt:
        fit.refine_solver = "mma"
        with pytest.raises(ImportError, match="requires NLopt"):
            fit.run(state, global_target=reference, rdm_targets={(1,): np.diag([.9, .1])})


def test_rdm_only_observables_require_a_defined_reference():
    pytest.importorskip("jax")
    state = qtn.MPS_rand_state(4, 2, dtype="complex128", seed=93)
    patches = ((0,), (1,), (2,), (3,))
    targets = {patch: np.eye(2) / 2 for patch in patches}
    identity = qtn.MPO_identity(4)
    for options in ({"observables": [(identity, 1.)]},
                    {"expectation_constraints": [(identity, None, .1)]}):
        fit = DensityFit(2, patches=patches, n_steps=0, contraction_opt="greedy", **options)
        with pytest.raises(ValueError, match="Post-step observable targets require"):
            fit.run(state, rdm_targets=targets)
    fit = DensityFit(2, patches=patches, n_steps=0, expectation_constraints=[(identity, 1., .1)],
                     contraction_opt="greedy")
    _, info = fit.run(state, rdm_targets=targets, return_info=True)
    assert info["constraints_met"]


@pytest.mark.parametrize(("backend", "refine_solver"), [("jax", "auto"), ("torch", "auto"), ("jax", "mma")])
def test_2d_explicit_bounds_refine_an_already_feasible_seed(backend, refine_solver):
    lib = pytest.importorskip(backend)
    if refine_solver == "mma":
        pytest.importorskip("nlopt")
    state = qtn.MPS_computational_state("000000", dtype="complex128")
    identity = np.eye(2)
    x, z = np.flip(identity, axis=0), np.diag([1., -1.])
    gates = [((x + z) / np.sqrt(2), (1,))]
    patches = ((3, 0), (5, 2))
    rdms = CircuitLightCone(6, gates, patches, contraction_opt="greedy")(state)
    reference = build_mps_reference(state, gates, max_bond=1, contraction_opt="greedy")
    expected_ops = (qtn.MPO_product_operator([identity, (1 + .5j) * x, *([identity] * 4)]),
                    qtn.MPO_product_operator([identity, identity, identity, z, identity, identity]))
    expectation_constraints = [(expected_ops[0], 0., .4), (expected_ops[1], 1., .05)]
    if backend == "torch":
        state.apply_to_arrays(lib.as_tensor)
    fit = DensityFit(1, patches=patches, initial_guess="previous", n_steps=16, refine_solver=refine_solver,
                     density_tolerance=.01, expectation_constraints=expectation_constraints,
                     warmup_sweeps=1, contraction_opt="greedy")

    result, info = fit.run(state, rdm_targets=rdms, global_target=reference, return_info=True)

    assert info["constraints_met"] and info["refinement_accepted"]
    assert info["refinement_solver"] == ("trust-constr" if refine_solver == "auto" else "mma")
    assert info["history"] == []  # The initial product state already meets all three bounds.
    assert info["fidelity"] > info["initial_fidelity"] + .1
    vector = np.asarray(result.to_dense()).ravel()
    np.testing.assert_allclose(np.linalg.norm(vector), 1., atol=1e-12)
    expected_density_error = np.mean([np.linalg.norm(_rdm(vector, p, 6) - rdms[p])**2 for p in patches])
    assert info["density_error"] == pytest.approx(expected_density_error, abs=1e-12)
    assert expected_density_error <= .01
    for (operator, target, bound), error in zip(expectation_constraints, info["expectation_errors"]):
        expected = abs(np.vdot(vector, operator.to_dense() @ vector) - target)
        assert expected <= bound
        assert error == pytest.approx(expected, abs=1e-12)
