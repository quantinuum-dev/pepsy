"""Independent local and global targets on small 2D MPS circuits."""

import cotengra as ctg
import numpy as np
import pytest
import quimb.tensor as qtn

from _mps_test_helpers import _dense_qubit_rdm as _rdm, _evolve_dense_qubits as _evolve

from pepsy.fitting import DensityFit
from pepsy.operators import CircuitLightCone, IsingLightCone
from pepsy.optimizers.mps import build_mps_reference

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


@pytest.mark.parametrize("mpo_input", [False, True])
def test_compressed_reference_preserves_source_and_order(mpo_input):
    state = qtn.MPS_rand_state(6, 2, dtype="complex128", seed=13)
    before = state.to_dense().copy()
    if mpo_input:
        operator = qtn.MPO_rand(6, 2, dtype="complex128", seed=19)
        original_operator = operator.to_dense().copy()
        reference = build_mps_reference(state, mpo=operator, max_bond=4, contraction_opt="greedy")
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
def test_mps_targets_are_independent_and_cache_fresh_data(backend):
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
                     global_weight=.37, density_weight=1.9, contraction_opt="greedy")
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


def test_rdm_first_refinement_can_use_only_a_weighted_observable():
    pytest.importorskip("jax")
    state = qtn.MPS_computational_state("00")
    x = np.fliplr(np.eye(2))
    observable = qtn.MPO_product_operator([x, np.eye(2)])
    reference = qtn.MPS_product_state([np.ones(2) / np.sqrt(2), np.array([1., 0.])])
    # The RDM on site 1 leaves the observable on site 0 free to improve.
    fit = DensityFit(
        1, patches=((1,),), initial_guess="previous", global_weight=0., local_slack=.1,
        observables=[(observable, .7)], n_steps=0, refine_steps=15, contraction_opt="greedy",
    )
    result, info = fit.run(state, global_target=reference, rdm_targets={(1,): np.diag([.9, .1])},
                           return_info=True)

    vector = result.to_dense().ravel()
    expectation = np.vdot(vector, observable.to_dense() @ vector).real
    assert info["refinement_accepted"]
    assert info["density_error"] <= info["local_density_limit"]
    assert expectation > .95
    assert info["refinement_error"] == pytest.approx(.7 * (1 - expectation) ** 2, abs=1e-12)
    assert info["local_reference_refinement_error"] == pytest.approx(.7)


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


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_2d_explicit_bounds_refine_an_already_feasible_seed(backend):
    lib = pytest.importorskip(backend)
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
    fit = DensityFit(1, patches=patches, initial_guess="previous", n_steps=16,
                     density_tolerance=.01, expectation_constraints=expectation_constraints,
                     warmup_sweeps=1, contraction_opt="greedy")

    result, info = fit.run(state, rdm_targets=rdms, global_target=reference, return_info=True)

    assert info["constraints_met"] and info["refinement_accepted"]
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
