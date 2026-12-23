"""Open patch geometry, normalized PEPS environments and reduced fits."""

import numpy as np
import pytest
import quimb.tensor as qtn

from pepsy.boundary import PatchContract
from pepsy.bp import (
    ReducedEnvironmentUpdateProblem,
    exact_reduced_update_problem,
    prepare_reduced_bond_pair,
    solve_reduced_als,
    su_cluster_reduced_update_problem,
    two_norm_bp,
)


def _state(nx=3, ny=3):
    core = qtn.PEPS.rand(nx, ny, bond_dim=2, dtype="complex128", seed=157)
    gauges = {ix: np.array([1., .63]) for ix in core.inner_inds()}
    physical = core.copy()
    physical.gauge_simple_insert(gauges)
    return core, gauges, physical


def _chain():
    center = np.zeros((2, 2, 2))
    center[0, 0, 0] = center[1, 1, 1] = 1.
    return qtn.TensorNetwork([
        qtn.Tensor(np.diag([3., 1.]), inds=("a", "x")),
        qtn.Tensor(center, inds=("x", "s", "y")),
        qtn.Tensor(np.diag([3., 1.]), inds=("y", "b")),
    ])


def test_common_anchor_only_intersection_and_projection_order():
    tn = _chain()
    weights = {ix: np.ones(2) for ix in tn.inner_inds()}
    plan = PatchContract([{0, 1}, {1, 2}, {0, 1}], boundary="su")
    raw, report = plan.contract_open(
        tn, output_inds=("s",), gauges=weights, psd_project=False, return_report=True,
    )
    # Each interval gives diag(.9, .1). The shared site gives I/2. Its
    # subtraction is essential even though it contains no spectator.
    np.testing.assert_allclose(raw.data, np.diag([1.3, -.3]))
    assert report.region_counts == (1, 1, -1)
    assert report.region_costs[-1].tensor_ids == {1}
    assert report.raw_min_eigenvalue is None
    rho, report = plan.contract_open(tn, output_inds="s", gauges=weights, return_report=True)
    np.testing.assert_allclose(rho.data, np.diag([1., 0.]))
    assert report.clipped_eigenvalues == 1
    assert report.raw_min_eigenvalue == pytest.approx(-.3)
    assert plan.cache_info()["hits"] == 3
    # Extra pins collapse both windows to a single maximal region.
    full, report = plan.contract_open(
        tn, output_inds="s", gauges=weights, support=[0], return_report=True,
    )
    assert report.region_counts == (1,)
    np.testing.assert_allclose(full.data, np.diag([81., 1.]) / 82)


def test_physical_and_cut_bond_outputs_match_dense_complex_wavefunction():
    core, gauges, physical = _state()
    plan = PatchContract([set(core.tensor_map)], boundary="su")
    sites = ((1, 2), (1, 1))
    p, q = (core.site_ind(*xy) for xy in sites)
    rest = [ix for ix in core.outer_inds() if ix not in (p, q)]
    amp = physical.contract(all, output_inds=(p, q, *rest)).data.reshape(4, -1)
    norm = np.vdot(amp, amp)
    core.exponent = 75
    got = plan.contract_open(core, output_inds=(p, q), gauges=gauges)
    assert got.inds[:2] == (p, q)
    np.testing.assert_allclose(got.data.reshape(4, 4), amp @ amp.conj().T / norm, atol=1e-12)

    cut = physical.copy()
    cut.exponent = 0.
    ix = core.bond(*sites)
    first, second = [t for t in cut.tensor_map if t in cut.ind_map[ix]]
    cut.tensor_map[second].reindex_({ix: "right"})
    amp = cut.contract(all, output_inds=(ix, "right", p, q, *rest)).data.reshape(8, -1)
    mixed = plan.contract_open(core, output_inds=(ix, p), gauges=gauges)
    assert mixed.inds[0] == ix and mixed.inds[2] == p
    np.testing.assert_allclose(mixed.data.reshape(8, 8), amp @ amp.conj().T / norm, atol=1e-12)
    bond = plan.contract_open(core, output_inds=[ix], gauges=gauges)
    np.testing.assert_allclose(bond.data, np.trace(mixed.data, axis1=2, axis2=5), atol=1e-12)
    np.testing.assert_allclose(np.einsum("xxXX->", bond.data), 1.)
    assert set(core.ind_map[ix]) == {first, second}
    assert core.exponent == 75


def test_layout_reuse_keeps_extreme_scales_fresh_and_updates_dimensions():
    tn = _chain()
    weights = {ix: np.ones(2) for ix in tn.inner_inds()}
    plan = PatchContract([{0, 1}], boundary="su")
    for magnitude in (1., 1e180, 1e-180):
        tn.tensor_map[0].modify(data=magnitude * np.diag([2., 1.]))
        rho = plan.contract_open(tn, output_inds="s", gauges=weights)
        np.testing.assert_allclose(rho.data, np.diag([.8, .2]))
    weights["y"] = np.array([.5, 1.])
    np.testing.assert_allclose(
        plan.contract_open(tn, output_inds="s", gauges=weights).data, np.eye(2) / 2,
    )
    assert plan.cache_info()["hits"] == 3
    tn.tensor_map[0].modify(data=np.eye(2))
    tn.tensor_map[1].modify(data=np.ones((2, 3, 2)))
    result = plan.contract_open(tn, output_inds="s", gauges=weights)
    np.testing.assert_allclose(result.data, np.ones((3, 3)) / 3)
    assert plan.cache_info()["misses"] == 2


@pytest.mark.parametrize("boundary", ["su", "bp"])
def test_automatic_open_boundaries_match_frozen_inputs(boundary):
    from pepsy.bp import gauge_all_simple

    _, _, tn = _state()
    original = [x.copy() for x in tn.arrays]
    opts = dict(max_iterations=2, tol=0.)
    if boundary == "su":
        plan_opts = dict(su_options=opts)
        frozen, weights, _ = gauge_all_simple(tn, **opts)
        explicit = {"gauges": weights}
    else:
        plan_opts = dict(bp_options={**opts, "diis": False})
        frozen = tn
        explicit = {"messages": two_norm_bp(tn, **opts, diis=False).messages}
    plan = PatchContract.from_sliding_windows(tn, (2, 2), boundary=boundary, **plan_opts)
    ix = tn.site_ind(1, 1)
    automatic = plan.contract_open(tn, output_inds=ix)
    repeated = plan.contract_open(frozen, output_inds=ix, **explicit)
    np.testing.assert_allclose(automatic.data, repeated.data, atol=1e-11)
    for a, b in zip(original, tn.arrays, strict=True):
        np.testing.assert_array_equal(a, b)


def test_eager_jax_matches_numpy_signed_sum():
    jnp = pytest.importorskip("jax.numpy")
    tn = _chain()
    plan = PatchContract([{0, 1}, {1, 2}], boundary="su")
    weights = {ix: np.array([1., .9]) for ix in tn.inner_inds()}
    expected = plan.contract_open(tn, output_inds="s", gauges=weights)
    tn.apply_to_arrays(jnp.asarray)
    actual = plan.contract_open(
        tn, output_inds="s", gauges={ix: jnp.asarray(w) for ix, w in weights.items()},
    )
    assert actual.backend == "jax"
    np.testing.assert_allclose(actual.data, expected.data, atol=1e-6)


def test_directed_messages_use_destination_and_fresh_values():
    core, _, state = _state(2, 2)
    site = (0, 0)
    tid, = core.tag_map[core.site_tag(*site)]
    tensor = state.tensor_map[tid]
    x, y = (ix for ix in tensor.inds if ix != core.site_ind(*site))
    p = core.site_ind(*site)
    t = tensor.transpose(p, x, y).data
    plan = PatchContract([{tid}], boundary="bp")
    messages = {(x, tid): np.array([[1., .35j], [-.35j, 1.]]), (y, tid): np.eye(2)}
    for m in (1., 3.):
        messages[y, tid][0, 0] = m
        expected = np.einsum("pxy,qXY,Xx,Yy->pq", t, t.conj(), messages[x, tid], messages[y, tid])
        actual = plan.contract_open(state, output_inds=[p], messages=messages)
        np.testing.assert_allclose(actual.data, expected / np.trace(expected), atol=1e-12)
    assert plan.cache_info()["hits"] == 1
    assert plan.cache_info()["region_plans"] == 1
    # Finite DIIS iterates can be slightly non-Hermitian. Project the
    # directed cap, without modifying the snapshot passed by the caller.
    messages[x, tid] = messages[x, tid] + 1e-5j * np.eye(2)
    saved = messages[x, tid].copy()
    projected = plan.contract_open(state, output_inds=p, messages=messages)
    np.testing.assert_allclose(projected.data, actual.data, atol=1e-12)
    np.testing.assert_array_equal(messages[x, tid], saved)
    with pytest.raises(ValueError, match="missing directed"):
        plan.contract_open(state, output_inds=p, messages={})


@pytest.mark.parametrize("boundary", ["su", "bp"])
def test_fixed_patch_matches_existing_cluster_and_full_als(boundary):
    core, gauges, physical = _state(3, 2)
    where = ((1, 0), (1, 1))
    if boundary == "su":
        pair = prepare_reduced_bond_pair(core, gauges, where=where, run_bp=False)
    else:
        messages = two_norm_bp(physical, max_iterations=2, tol=0., diis=False).messages
        pair = prepare_reduced_bond_pair(
            physical, where=where, boundary_messages=messages, run_bp=False,
        )
    gate = np.diag(np.exp(1j * np.array([.2, -.2, -.2, .2])))
    for full in (False, True):
        if full:
            region = set(core.tensor_map)
            ref = exact_reduced_update_problem(pair, gate, optimize="greedy")
        else:
            region = {pair.left_tid, pair.right_tid}
            ref = su_cluster_reduced_update_problem(pair, gate, radius=0, optimize="greedy")
        plan = PatchContract([region], boundary=boundary)
        obj = ReducedEnvironmentUpdateProblem.from_patches(pair, gate, plan)
        assert obj.environment.inds == ref.environment.inds
        np.testing.assert_allclose(obj.environment.data, ref.environment.data / ref.target_norm,
                                   atol=1e-11)
        assert obj.target_norm == pytest.approx(1.)
        np.testing.assert_allclose(obj.target, ref.target)
        out = solve_reduced_als(obj, max_bond=2, max_iterations=3, solver="qr")
        assert np.isfinite(out.costs).all()
        assert out.costs[-1] <= out.costs[0] + 1e-10


def test_sliding_pair_matches_independent_normalized_rectangles():
    core, gauges, _ = _state(4, 4)
    pair = prepare_reduced_bond_pair(core, gauges, where=((1, 1), (1, 2)), run_bp=False)
    plan = PatchContract.from_sliding_windows(core, (4, 3), boundary="su")
    env, report = plan.contract_open(pair, psd_project=False, return_report=True)
    assert report.region_counts == (1, 1, -1)
    assert report.regions_contracted == 3
    a, b = plan.patches
    theta = pair.theta_array()

    def normalized(region):
        tids = region - {pair.left_tid, pair.right_tid}
        n = pair._cluster_environment_from_tids(tids, optimize="greedy")[0].data
        return n / np.einsum("abAB,aijb,AijB->", n, theta, theta.conj())

    expected = normalized(a) + normalized(b) - normalized(a & b)
    np.testing.assert_allclose(env.data, expected, atol=1e-11)
    smaller = PatchContract.from_sliding_windows(core, (2, 2), boundary="su")
    _, report = smaller.contract_open(pair, return_report=True)
    assert report.regions_contracted == 17 and sum(report.region_counts) == 1
    assert all({pair.left_tid, pair.right_tid} <= r.tensor_ids for r in report.region_costs)
    _, anchored = smaller.contract_open(
        pair, support=[(x, y) for x in range(3) for y in (1, 2)], return_report=True,
    )
    assert anchored.regions_contracted == 13
    with pytest.raises(ValueError, match="already defines"):
        smaller.contract_open(pair, gauges=gauges)
    with pytest.raises(ValueError, match="SU weights"):
        PatchContract(plan.patches, boundary="bp").contract_open(pair)


def test_open_input_guards_and_scalar_contract_unchanged():
    tn = _chain()
    plan = PatchContract([{0, 1}], boundary="su")
    weights = {ix: np.ones(2) for ix in tn.inner_inds()}
    with pytest.raises(ValueError, match="closed scalar"):
        plan.contract(tn, output_inds=("s",), gauges=weights)
    with pytest.raises(ValueError, match="all output endpoints"):
        plan.contract_open(tn, output_inds="y", gauges=weights)
    with pytest.raises(ValueError, match="explicit SU"):
        plan.contract_open(tn, output_inds="x")
    with pytest.raises(ValueError, match="distinct"):
        plan.contract_open(tn, output_inds=("s", "s"), gauges=weights)
    with pytest.raises(ValueError, match="Unknown output"):
        plan.contract_open(tn, output_inds="missing", gauges=weights)
    with pytest.raises(ValueError, match="boundary='bp'"):
        plan.contract_open(tn, output_inds="s", messages={})
    tn.tensor_map[1].modify(data=np.zeros((2, 2, 2)))
    with pytest.raises(ValueError, match="finite and positive"):
        plan.contract_open(tn, output_inds="s", gauges=weights)


def test_torch_open_patch_tracks_normalization_gradients():
    torch = pytest.importorskip("torch")
    tn = _chain()
    tn.apply_to_arrays(lambda x: torch.tensor(x, dtype=torch.complex128))
    left = tn.tensor_map[0].data.requires_grad_()
    weight = torch.tensor([1., .8], dtype=torch.float64, requires_grad=True)
    weights = {"x": weight, "y": torch.ones_like(weight)}
    plan = PatchContract([{0, 1}], boundary="su")
    result = plan.contract_open(tn, output_inds="s", gauges=weights)
    assert result.data.dtype == torch.complex128
    expected = (left.diagonal().abs() * weight) ** 2
    expected = expected[0] / expected.sum()
    actual = result.data[0, 0].real
    torch.testing.assert_close(actual, expected)
    for got, ref in zip(torch.autograd.grad(actual, (left, weight)),
                        torch.autograd.grad(expected, (left, weight)), strict=True):
        torch.testing.assert_close(got, ref)
