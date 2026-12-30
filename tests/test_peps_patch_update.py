"""Frozen open-bond environments and simultaneous PEPS map insertion."""

from itertools import combinations

import autoray as ar
import numpy as np
import pytest
import quimb.tensor as qtn

from pepsy.boundary import PatchContract
from pepsy.bp import gauge_all_simple, two_norm_bp
from pepsy.optimizers import PepsOptimizer


def _state(n=2, m=3, d=2):
    return qtn.PEPS.rand(n, m, bond_dim=d, dtype="complex128", seed=391)


def _ordered(tn, ix):
    return tuple(t for t in tn.tensor_map if t in tn.ind_map[ix])


@pytest.mark.parametrize("n", [3, 4])
def test_crossed_rectangles_match_explicit_signed_open_tensors(n):
    state = _state(n, n, 2 if n == 3 else 1)
    op = qtn.PEPO.rand(n, n, bond_dim=2, dtype="complex128", seed=11)
    lazy = op.apply(state, contract=False, compress=False)
    fused = op.apply(state, contract=True, compress=False)
    fused.make_tids_consecutive()
    shapes = ((n - 1, n), (n, n - 1))
    plan = PatchContract.from_sliding_windows(state, shapes, boundary="bp")
    opts = dict(tol=1e-13, diis=False, optimize="greedy")
    grouped = two_norm_bp(lazy, method="l2bp", **opts)
    plain = two_norm_bp(fused, **opts)
    assert grouped.converged and plain.converged
    # Include a corner and an interior cut with different pinned supports.
    bonds = (state.bond((0, 0), (0, 1)), state.bond((1, 1), (2, 1)))
    raw = plan.contract_bonds(state, layers=lazy, messages=grouped.messages,
                              bonds=bonds, psd_project=False)
    projected = plan.contract_bonds(state, layers=lazy, messages=grouped.messages, bonds=bonds)
    # Construct the four strips without using the window factory. Include all
    # 4 - 6 + 4 - 1 signed terms, even if pinning makes supports coincide.
    strips = [frozenset(t for site in state.gen_site_coos() if site[axis] != side
                        for t in state.tag_map[state.site_tag(*site)])
              for axis in (0, 1) for side in (0, n - 1)]
    assert set(plan.patches) == set(strips)
    for ix in bonds:
        expected = 0
        for k in range(1, 5):
            for subset in combinations(strips, k):
                region = frozenset.intersection(*subset).union(fused.ind_map[ix])
                single = PatchContract([region], boundary="bp").contract_open(
                    fused, output_inds=ix, messages=plain.messages, psd_project=False,
                ).data
                expected = expected + (-1)**(k + 1) * single
        np.testing.assert_allclose(raw[ix].data, expected, atol=2e-10, rtol=2e-10)
        # Clip only the complete signed sum and restore identity closure.
        d = fused.ind_size(ix)
        eig, vec = np.linalg.eigh(expected.reshape(d * d, d * d))
        corrected = ((vec * np.maximum(eig, 0)) @ vec.conj().T).reshape(expected.shape)
        corrected /= np.einsum("aabb->", corrected)
        np.testing.assert_allclose(projected[ix].data, corrected, atol=2e-10, rtol=2e-10)


@pytest.mark.parametrize("n", [3, 4])
def test_mixed_rectangle_update_uses_one_solve_and_one_all_bond_fit(n):
    state = _state(n, n, 1)
    op = qtn.PEPO.rand(n, n, bond_dim=2, dtype="complex128", seed=11)
    shapes = [(n, n - 1), (n - 1, n)]
    opt = PepsOptimizer(state, chi=1, contraction_opt="greedy")
    out = opt.run_patch(op, window_shape=shapes, timing=True)
    record, = opt.get_step_records()
    assert record["num_windows"] == 4 and record["window_shape"] == tuple(shapes)
    assert record["layered"] and record["boundary_info"]["source"] == "l2bp"
    assert record["als_batch_sizes"] == (2 * n * (n - 1),)
    assert out.max_bond() == 1 and np.isfinite(out.to_dense()).all()
    calls = opt.get_timing()["calls"]
    for phase in ("patch_boundary", "patch_environments", "patch_als", "patch_projection"):
        assert calls[phase] == 1


def test_raw_mixed_su_metrics_subtract_common_square_and_ignore_contained_shapes():
    state = _state(4, 4)
    gauges = {ix: np.array([1., .71]) for ix in state.inner_inds()}
    ix = state.bond((1, 1), (1, 2))

    def metric(shape):
        plan = PatchContract.from_sliding_windows(state, shape, boundary="su")
        return plan.contract_bonds(state, gauges=gauges, bonds=ix, psd_project=False)[ix].data

    small = ((2, 3), (3, 2))
    large = ((3, 4), (4, 3))
    for k, shapes in ((2, small), (3, large)):
        # At unit stride a support fits both rectangle families exactly
        # when it fits a k-by-k square. Use raw tensors before spectral clipping.
        both = metric(shapes)
        expected = metric(shapes[0]) + metric(shapes[1]) - metric((k, k))
        np.testing.assert_allclose(both, expected, atol=2e-12, rtol=2e-12)
    np.testing.assert_allclose(metric(small + large), metric(large), atol=2e-12, rtol=2e-12)


@pytest.mark.parametrize("boundary", ["su", "bp"])
def test_all_cuts_match_independent_open_calls_and_refresh(boundary):
    state = _state(3, 4)
    plan = PatchContract.from_sliding_windows(state, (2, 2), boundary=boundary, batch_size=3)
    for _ in range(2):
        if boundary == "su":
            core, gauges, _ = gauge_all_simple(state, max_iterations=2, schedule="batched")
            opts = dict(gauges=gauges)
        else:
            core = state
            opts = dict(messages=two_norm_bp(core, diis=False, tol=1e-9).messages)
        bonds = tuple(core.inner_inds())[::3]
        all_cuts = plan.contract_bonds(core, bonds=bonds, **opts)
        assert tuple(all_cuts) == bonds
        for ix, cut in all_cuts.items():
            ref = plan.contract_open(core, output_inds=ix, **opts)
            assert cut.inds == ref.inds
            np.testing.assert_allclose(cut.data, ref.data, atol=2e-12)
        state[1, 1].modify(data=state[1, 1].data.conj())
    assert plan.cache_info()["hits"]


def test_all_cuts_share_one_bp_solve(monkeypatch):
    from pepsy.bp import relay

    state = _state()
    plan = PatchContract.from_sliding_windows(state, (2, 2), boundary="bp")
    calls = []

    def run(*args, **kwargs):
        calls.append(1)
        return two_norm_bp(*args, **kwargs)

    monkeypatch.setattr(relay, "two_norm_bp", run)
    assert len(plan.contract_bonds(state)) == 7
    assert len(calls) == 1
    operator = qtn.PEPO.rand(2, 3, bond_dim=2, dtype="complex128", seed=11)
    layers = operator.apply(state, contract=False, compress=False)
    assert len(plan.contract_bonds(state, layers=layers)) == 7
    assert len(calls) == 2
    ix = next(iter(state.inner_inds()))
    for bad in ([ix, ix], ["missing"], [state.site_ind(0, 0)]):
        with pytest.raises(ValueError, match="distinct internal"):
            plan.contract_bonds(state, bonds=bad)
    assert len(calls) == 2


def test_layered_bp_and_every_patch_match_fused_target_with_fresh_values():
    state = _state()
    plan = PatchContract.from_sliding_windows(state, (2, 2), boundary="bp")
    opts = dict(tol=1e-13, diis=False)
    for seed in (11, 12):
        # Unequal leg dimensions expose transposition of the joint cut.
        op = qtn.PEPO.rand(2, 3, bond_dim=3, dtype="complex128", seed=seed)
        lazy = op.apply(state, contract=False, compress=False)
        bp = two_norm_bp(lazy, method="l2bp", optimize="greedy", **opts)
        assert bp.converged
        warm = two_norm_bp(lazy, method="l2bp", optimize="greedy", init_messages=bp.snapshot(), **opts)
        assert warm.converged and warm.iterations < bp.iterations
        cuts = plan.contract_bonds(state, layers=lazy, messages=bp.messages)
        if seed == 11:
            plans = plan.cache_info()["plans"]
        else:
            assert plan.cache_info()["plans"] == plans and plan.cache_info()["hits"] >= len(cuts)
        fused = op.apply(state, contract=True, compress=False)
        fused.make_tids_consecutive()
        plain = two_norm_bp(fused, **opts)
        ref = PatchContract.from_sliding_windows(fused, (2, 2), boundary="bp")
        for ix, env in cuts.items():
            assert env.shape == (6,) * 4
            single = ref.contract_open(fused, output_inds=ix, messages=plain.messages)
            np.testing.assert_allclose(env.data, single.data, atol=2e-10, rtol=2e-10)


def test_run_patch_keeps_layers_through_bp_and_fits_before_projecting(monkeypatch):
    from pepsy.bp import relay

    state = _state()
    op = qtn.PEPO.rand(2, 3, bond_dim=3, dtype="complex128", seed=11)
    fused = op.apply(state, contract=True, compress=False)
    fused.make_tids_consecutive()
    # L2BP and D2BP can stop a sweep apart, especially on Quimb 1.15.
    opts = dict(tol=1e-13, diis=False)
    ref = PepsOptimizer(fused, chi=2, contraction_opt="greedy").run_patch(boundary="bp", bp_options=opts)
    original = qtn.PEPO.apply
    snapshots = []

    def lazy_only(self, psi, **kwargs):
        assert kwargs["contract"] is False and kwargs["compress"] is False
        return original(self, psi, **kwargs)

    def solve(network, **kwargs):
        assert kwargs["method"] == "l2bp"
        assert network.num_tensors == 2 * state.num_tensors and network.max_bond() == 3
        bp = two_norm_bp(network, **kwargs)
        assert all(msg.ndim == 4 for msg in bp.messages.values())
        snapshots.append(network)
        return bp

    monkeypatch.setattr(qtn.PEPO, "apply", lazy_only)
    monkeypatch.setattr(relay, "two_norm_bp", solve)
    opt = PepsOptimizer(state, chi=2, contraction_opt="greedy")
    out = opt.run_patch(op, bp_options=opts)
    assert len(snapshots) == 1 and snapshots[0].num_tensors == 12
    assert opt.last_result["layered"] and opt.last_result["boundary_info"]["source"] == "l2bp"
    assert opt.last_result["als_batch_sizes"] == (7,)
    # Independently insert every map into the same unprojected state.
    for ix, (left, right) in opt.last_result["bond_maps"].items():
        a, b = _ordered(fused, ix)
        fused.tensor_map[a].gate_(left.T, ix)
        fused.tensor_map[b].gate_(right, ix)
    np.testing.assert_allclose(out.to_dense(), fused.to_dense(), atol=1e-10)
    np.testing.assert_allclose(out.to_dense(), ref.to_dense(), atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("backend", ["numpy", pytest.param("torch", marks=pytest.mark.optional)])
def test_translated_cuts_batch_and_cancel_disconnected_spectators(backend):
    rng = np.random.default_rng(37)
    tensors = []
    gauges = {}
    patches = []
    convert = np.asarray if backend == "numpy" else pytest.importorskip("torch").as_tensor
    for i in range(5):
        ix = f"v{i}"
        gauges[ix] = convert(np.array([1., .45]))
        patches.append({2*i, 2*i + 1})
        for t in (2*i, 2*i + 1):
            data = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
            tensors.append(qtn.Tensor(convert(data), inds=(ix, f"p{t}")))
    core = qtn.TensorNetwork(tensors)
    plan = PatchContract(patches, boundary="su", batch_size=3)
    envs = plan.contract_bonds(core, gauges=gauges)
    assert plan.cache_info()["plans"] == 1
    if backend == "torch":
        assert plan.cache_info()["mapped_kernels"] == 1
    for ix, env in envs.items():
        single = plan.contract_open(core, gauges=gauges, output_inds=ix)
        np.testing.assert_allclose(ar.to_numpy(env.data), ar.to_numpy(single.data), atol=1e-12)


def test_one_sweep_matches_dense_wavefunction_least_squares_on_all_cuts():
    state = _state(2, 2, 3)
    opt = PepsOptimizer(state, chi=2, contraction_opt="greedy")
    result = opt.run_patch(steps=1, batch_size=3)
    assert opt.get_step_records()[0]["als_batch_sizes"] == (3, 1)
    # Construct the linear map from a single inserted D x D matrix to the
    # entire wavefunction. All four cuts refer to the very same SU state.
    core, weights, _ = gauge_all_simple(state, schedule="batched", max_iterations=2)
    core.gauge_simple_insert(weights)
    expected = core.copy()
    for ix in core.inner_inds():
        a, b = _ordered(core, ix)
        cut = core.copy()
        cut.tensor_map[b].reindex_({ix: "right"})
        amp = cut.contract(all, output_inds=(*core.outer_inds(), ix, "right")).data.reshape(-1, 3, 3)
        target = np.einsum("nii->n", amp)
        left = np.linalg.lstsq(amp[:, :, :2].reshape(-1, 6), target, rcond=None)[0].reshape(3, 2)
        rhs = np.einsum("nij,ik->nkj", amp, left).reshape(-1, 6)
        right = np.linalg.lstsq(rhs, target, rcond=None)[0].reshape(2, 3)
        lmap, rmap = opt.last_result["bond_maps"][ix]
        np.testing.assert_allclose(lmap @ rmap, left @ right, atol=2e-10)
        expected.tensor_map[a].gate_(left.T, ix)
        expected.tensor_map[b].gate_(right, ix)
    np.testing.assert_allclose(result.to_dense(), expected.to_dense(), atol=2e-10)


@pytest.mark.parametrize("boundary", ["su", "bp"])
def test_pepo_and_shared_site_gates_use_one_snapshot(boundary):
    state = _state()
    original = state.to_dense().copy()
    operator = qtn.PEPO.rand(2, 3, bond_dim=2, dtype="complex128", seed=11)
    op_matrix = operator.to_dense().copy()
    zz = np.diag(np.exp(.24j * np.array([1, -1, -1, 1])))
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    gates = [(zz, ((0, 0), (0, 1))), (x, (0, 1)), (zz, ((0, 1), (1, 1)))]
    fit = PepsOptimizer(state, gates, chi=2, contraction_opt="greedy")
    out = fit.run_patch(operator, boundary=boundary, timing=True)
    assert fit.state is out and out.max_bond() == 2 and len(fit.gates) == 3
    assert fit.get_timing()["calls"]["patch_boundary"] == 1
    record, = fit.get_step_records()
    assert record["layered"] == (boundary == "bp")
    assert record["target_max_bond"] == 4 and record["als_batch_sizes"] == (7,)
    assert all(end <= start for start, end in record["bond_costs"].values())
    fit.set_state(state)
    out = fit.run_patch(boundary=boundary, reset_traces=False)
    assert fit.get_step_records()[-1]["layered"] == (boundary == "bp")
    assert fit.get_step_records()[-1]["als_batch_sizes"] == (2,)
    single = PepsOptimizer(state, gates, chi=2, contraction_opt="greedy")
    ref = single.run_patch(boundary=boundary, batch_size=1)
    np.testing.assert_allclose(out.to_dense(), ref.to_dense(), atol=2e-10)
    assert out.max_bond() == 2
    np.testing.assert_array_equal(state.to_dense(), original)
    np.testing.assert_array_equal(operator.to_dense(), op_matrix)

    exact = PepsOptimizer(state, gates, chi=4, contraction_opt="greedy")
    np.testing.assert_allclose(exact.run_patch(operator).to_dense(), op_matrix @ original, atol=1e-10)
    assert exact.get_step_records()[0]["boundary_info"] is None
    exact.set_state(state)
    vec = original.reshape((2,) * 6)
    for (gate, _), axes in zip(gates, [(0, 1), (1,), (1, 4)], strict=True):
        order = (*axes, *(i for i in range(6) if i not in axes))
        vec = (gate @ vec.transpose(order).reshape(len(gate), -1)).reshape(vec.shape)
        vec = vec.transpose(np.argsort(order))
    np.testing.assert_allclose(exact.run_patch(boundary=boundary).to_dense().ravel(), vec.ravel(), atol=1e-11)


@pytest.mark.optional
@pytest.mark.parametrize("backend", ["torch", "jax"])
@pytest.mark.parametrize("layered", [False, True])
def test_backend_patch_update_matches_numpy(backend, layered):
    lib = pytest.importorskip(backend)
    state = _state(2, 2)
    op = qtn.PEPO.rand(2, 2, bond_dim=2, dtype="complex128", seed=11) if layered else None
    if layered:
        state.apply_to_arrays(lambda a: a.real.copy())
    ref = PepsOptimizer(state, chi=1, contraction_opt="greedy").run_patch(op)
    convert = lib.as_tensor if backend == "torch" else lib.numpy.asarray
    state.apply_to_arrays(convert)
    if op is not None:
        op.apply_to_arrays(convert)
    out = PepsOptimizer(state, chi=1, contraction_opt="greedy").run_patch(op)
    assert out.backend == backend
    assert out[0, 0].dtype == (op if layered else state)[0, 0].dtype
    np.testing.assert_allclose(ar.to_numpy(out.to_dense()), ref.to_dense(), rtol=3e-5, atol=3e-5)


def test_two_sided_pepo_queue_keeps_native_lower_convention():
    op = qtn.PEPO.rand(2, 2, bond_dim=2, dtype="complex128", seed=21)
    rng = np.random.default_rng(81)
    upper, lower = (np.linalg.qr(rng.normal(size=(4, 4)) + 1j*rng.normal(size=(4, 4)))[0]
                    for _ in range(2))
    edges = [((0, 0), (0, 1)), ((1, 0), (1, 1))]
    gates = [(upper, edges[0], "upper"), (lower, edges[1], "lower")]
    fit = PepsOptimizer(op, gates, chi=8, contraction_opt="greedy")
    expected = np.kron(upper, np.eye(4)) @ op.to_dense() @ np.kron(np.eye(4), lower.T)
    np.testing.assert_allclose(fit.run_patch().to_dense(), expected, atol=1e-11)
    fit = PepsOptimizer(op, gates, chi=2, contraction_opt="greedy")
    out = fit.run_patch()
    assert isinstance(out, qtn.PEPO) and out.max_bond() == 2
    assert fit.get_step_records()[0]["compressed_bonds"] == 2


def test_bp_groups_leaf_and_bulk_maps_by_retained_rank():
    state = _state(1, 4, 4)
    fit = PepsOptimizer(state, chi=3, contraction_opt="greedy")
    out = fit.run_patch(boundary="bp")
    assert sorted(out.ind_size(ix) for ix in out.inner_inds()) == [2, 2, 3]
    assert sorted(fit.last_result["als_batch_sizes"]) == [1, 2]
    assert np.isfinite(out.to_dense()).all()


def test_invalid_controls_preserve_optimizer_state():
    fit = PepsOptimizer(_state(), chi=1, contraction_opt="greedy")
    before = fit.state
    for opts in (dict(steps=0), dict(boundary="unknown"), dict(batch_size=0),
                 dict(bp_options={}), dict(su_options={"max_iterations": 0})):
        with pytest.raises(ValueError):
            fit.run_patch(**opts)
    assert fit.state is before and not fit.get_step_records()


def test_reused_branches_match_unreduced_cuts_with_nonstationary_caps():
    from pepsy.boundary._layered_bonds import LayeredBonds

    state = _state(2, 3)
    op = qtn.PEPO.rand(2, 3, bond_dim=2, dtype="complex128", seed=11)
    layers = LayeredBonds(state, op.apply(state, contract=False, compress=False))
    fused = op.apply(state, contract=True, compress=False)
    fused.make_tids_consecutive()
    plan = PatchContract.from_connected_regions(state, 2, batch_size=3)
    rng = np.random.default_rng(31)
    for _ in range(2):
        # Independent, arbitrary densities preclude fixed-point leaf pruning.
        caps = {}
        for ix, ends in layers.ends.items():
            for t in ends:
                x = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
                caps[ix, t] = x @ x.conj().T
        values = plan.contract_bonds(state, layers=layers, messages=caps, psd_project=False)
        for ix, env in values.items():
            expected = plan.contract_open(fused, output_inds=ix, messages=caps, psd_project=False)
            np.testing.assert_allclose(env.data, expected.data, atol=2e-12)
    # A directed branch is computed only once even when several jobs need it.
    groups, jobs = plan._open_layouts["layered"][1]
    refs = [ref for _, group in groups for ref, _, _ in group]
    uses = [k for _, _, _, _, keys in jobs for k in keys]
    assert len(set(refs)) == len(refs) and any(uses.count(ref) > 1 for ref in refs)


def test_layered_warm_start_transports_source_and_resets_on_replacement():
    from pepsy.boundary._layered_bonds import LayeredBonds

    state = _state()
    op = qtn.PEPO.rand(2, 3, bond_dim=3, dtype="complex128", seed=11)
    layers = LayeredBonds(state, op.apply(state, contract=False, compress=False))
    options = dict(tol=1e-11, diis=False)
    messages, _ = layers.solve("greedy", options)
    fit = PepsOptimizer(state, chi=2, contraction_opt="greedy")
    fit.run_patch(op, warm_start=True, bp_options=options, bp_convergence="raise")
    assert not fit.last_result["boundary_info"]["warm_started"]
    for ix, (left, right) in fit.last_result["bond_maps"].items():
        a, b = layers.ends[ix]
        for dst, source in ((a, right.T), (b, left)):
            expected = source.conj().T @ messages[ix, dst] @ source
            np.testing.assert_allclose(fit._patch_warm[ix, dst], expected, atol=1e-11)
    cold = PepsOptimizer(fit.state, chi=2, contraction_opt="greedy")
    ref = cold.run_patch(op, bp_options=options)
    result = fit.run_patch(op, warm_start=True, bp_options=options, bp_convergence="raise")
    assert fit.last_result["boundary_info"]["warm_started"]
    np.testing.assert_allclose(result.to_dense(), ref.to_dense(), atol=1e-9, rtol=1e-8)
    fit.set_state(state)
    assert fit._patch_warm is None


def test_failed_solve_retries_or_aborts_before_writing_maps():
    state = _state()
    op = qtn.PEPO.rand(2, 3, bond_dim=2, dtype="complex128", seed=11)
    fit = PepsOptimizer(state, chi=2, contraction_opt="greedy")
    before = fit.state
    options = dict(tol=1e-10, max_iterations=1, diis=False)
    with pytest.raises(RuntimeError, match="L2BP did not converge"):
        fit.run_patch(op, bp_options=options, bp_convergence="raise", retry_iterations=1)
    assert fit.state is before and not fit.get_step_records()
    fit.run_patch(op, bp_options=options, bp_convergence="raise", retry_iterations=300)
    info = fit.last_result["boundary_info"]
    assert info["retried"] and info["converged"] and 1 < info["iterations"] <= 301
    assert options["max_iterations"] == 1


def test_correction_reopens_each_cut_against_the_same_projected_neighbors(monkeypatch):
    state = _state(2, 2)
    op = qtn.PEPO.rand(2, 2, bond_dim=2, dtype="complex128", seed=11)
    target = op.apply(state, contract=True, compress=False)
    target.make_tids_consecutive()
    fit = PepsOptimizer(state, chi=2, contraction_opt="greedy")
    original = fit._patch_als
    observed = []

    def inspect(work, envs, *args):
        result = original(work, envs, *args)
        observed.append((envs, result[0]))
        return result

    monkeypatch.setattr(fit, "_patch_als", inspect)
    out = fit.run_patch(op, correction=True, timing=True, bp_options=dict(tol=1e-11))
    assert fit.get_timing()["calls"]["patch_boundary"] == 2
    assert len(observed) == 2 and len(fit.get_step_records()) == 1
    (_, initial), (envs, final) = observed
    expected = target.copy()
    for active, (left, right) in final.items():
        cut = target.copy()
        for ix, (lmap, rmap) in initial.items():
            a, b = _ordered(cut, ix)
            if ix == active:
                cut.tensor_map[b].reindex_({ix: "other"})
            else:
                cut.tensor_map[a].gate_(lmap.T, ix)
                cut.tensor_map[b].gate_(rmap, ix)
        order = (*target.outer_inds(), active, "other")
        amp = cut.contract(all, output_inds=order).data.reshape(-1, 16)
        gram = (amp.T @ amp.conj()).reshape((4,) * 4)
        gram /= np.einsum("aabb->", gram)
        np.testing.assert_allclose(envs[active].data, gram, atol=1e-11, rtol=1e-10)
        a, b = _ordered(target, active)
        expected.tensor_map[a].gate_(left.T, active)
        expected.tensor_map[b].gate_(right, active)
    np.testing.assert_allclose(out.to_dense(), expected.to_dense(), atol=1e-10)
    info = fit.last_result["correction"]
    assert info["als_batch_sizes"] == (4,)
    assert all(end <= start for start, end in info["bond_costs"].values())


@pytest.mark.parametrize("other", [(0, 2), (2, 0)])
def test_periodic_gate_queue_uses_the_physical_seam(other):
    state = qtn.PEPS.rand(3, 3, bond_dim=1, cyclic=True, dtype="complex128", seed=13)
    pair = ((0, 0), other)
    zz = np.diag(np.exp(.25j * np.array([1, -1, -1, 1])))
    rx = np.cos(.25) * np.eye(2) - 1j * np.sin(.25) * np.eye(2)[::-1]
    fit = PepsOptimizer(state, [(zz, pair), (rx, other)], chi=2, contraction_opt="greedy")
    opts = dict(boundary="bp", max_region_size=2, warm_start=True, retry_iterations=20,
                bp_options=dict(update="parallel", diis=True, tol=1e-10), bp_convergence="raise")
    out = fit.run_patch(**opts)
    assert fit.last_result["layered"] and out.bond_size(*pair) == 2
    ref = state.gate(zz, pair, contract="split", cutoff=0., max_bond=2)
    ref.gate_(rx, other, contract=True)
    np.testing.assert_allclose(out.to_dense(), ref.to_dense(), atol=1e-11)
    fit.run_patch(**opts)
    assert tuple(fit.last_result["bond_maps"]) == (state.bond(*pair),)
    assert fit.last_result["boundary_info"]["source"] == "l2bp"
    fit.run_patch(**opts)
    assert fit.last_result["boundary_info"]["warm_started"]

    # Identical coordinates on an open lattice have no direct edge.
    opened = _state(3, 3, 1)
    distant = PepsOptimizer(opened, [(zz, pair)], chi=2, contraction_opt="greedy")
    with pytest.raises(ValueError, match="layered BP"):
        distant.run_patch(**opts)


def test_patch_optimizer_wraps_torus_and_can_choose_connected_regions():
    state = qtn.PEPS.rand(4, 4, bond_dim=1, cyclic=True, seed=8)
    fit = PepsOptimizer(state, chi=1, contraction_opt="greedy")
    fit.run_patch(window_shape=((2, 3), (3, 2)))
    assert fit.last_result["num_windows"] == 32
    assert fit.last_result["correction"] is None
    fit.run_patch(max_region_size=2)
    assert fit.last_result["num_windows"] == 16 + 32
    assert fit.last_result["window_shape"] is None
    with pytest.raises(ValueError, match="either"):
        fit.run_patch(max_region_size=2, window_shape=(2, 2))
    for option in ("warm_start", "correction", "retry_iterations"):
        with pytest.raises(ValueError, match="layered BP"):
            fit.run_patch(**{option: 1 if option == "retry_iterations" else True})


@pytest.mark.optional
@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_backend_warm_correction_preserves_dense_state(backend):
    lib = pytest.importorskip(backend)
    # An unconverged fixed point is deliberately excluded from warm starts.
    # Respect the residual floor of a complex64 JAX installation.
    tol = 2e-6 if backend == "jax" and not lib.config.x64_enabled else 1e-8
    state = _state(2, 2)
    op = qtn.PEPO.rand(2, 2, bond_dim=2, dtype="complex128", seed=11)

    def run():
        fit = PepsOptimizer(state, chi=2, contraction_opt="greedy")
        for _ in range(2):
            fit.run_patch(op, warm_start=True, correction=True, max_region_size=1,
                          bp_options={"diis": False, "tol": tol})
        assert fit.last_result["boundary_info"]["warm_started"]
        return ar.to_numpy(fit.state.to_dense())

    ref = run()
    convert = lib.as_tensor if backend == "torch" else lib.numpy.asarray
    state.apply_to_arrays(convert)
    op.apply_to_arrays(convert)
    actual = run()
    # Compare the full unnormalized state, including its scale. Elementwise
    # relative errors overemphasize near-zero amplitudes after two ALS fits.
    rel = np.linalg.norm(actual - ref) / np.linalg.norm(ref)
    assert rel < np.sqrt(np.finfo(actual.real.dtype).eps)
