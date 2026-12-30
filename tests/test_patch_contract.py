"""Patch schedules, conditional boundaries and independent region execution."""

from itertools import combinations

import numpy as np
import pytest
import quimb.tensor as qtn

from pepsy.boundary import PatchContract, PatchGeometryCache
from pepsy.bp import CompressionBudgetError, ScalarClusterCache, gauge_all_simple, loop_cluster_expand, one_norm_bp
from pepsy.tensors import build_optimizer


LATTICE_SHAPES = ((4, 5), (4, 3, 2), (3, 3, 3))


@pytest.mark.parametrize("shape", LATTICE_SHAPES)
@pytest.mark.parametrize("bond_dim", (2, 3))
def test_positive_peps_norm_connected_regions_match_elementary_loops(shape, bond_dim):
    rng = np.random.default_rng(17)
    make_peps = qtn.PEPS if len(shape) == 2 else qtn.PEPS3D
    psi = make_peps.rand(*shape, bond_dim=bond_dim, phys_dim=2, seed=17)
    for tensor in psi.tensors:
        data = np.exp(rng.normal(scale=0.7, size=tensor.shape))
        scale = np.sqrt(2 * bond_dim ** (tensor.ndim - 1))
        tensor.modify(data=data / (data.mean() * scale))

    norm = psi.make_norm()
    for site in psi.gen_site_coos():
        norm.contract_tags_(psi.site_tag(*site))
    norm.fuse_multibonds_()
    tids = {site: next(iter(norm.tag_map[psi.site_tag(*site)])) for site in psi.gen_site_coos()}
    plaquettes = []
    for site, tid in tids.items():
        for first, second in combinations(range(len(shape)), 2):
            if site[first] + 1 == shape[first] or site[second] + 1 == shape[second]:
                continue
            shifted = [tuple(c + (i in axes) for i, c in enumerate(site))
                       for axes in ((first,), (second,), (first, second))]
            plaquettes.append((tid, *(tids[other] for other in shifted)))

    bp = one_norm_bp(norm, method="d1bp", tol=1e-12, tol_abs=1e-12)
    assert bp.converged
    bp_value = float(bp.contract())
    # Through three sites, every connected region is a tree on these lattices.
    for cutoff in (1, 3):
        runner = PatchContract.from_connected_regions(norm, cutoff)
        assert runner.contract(norm, messages=bp.messages) == pytest.approx(bp_value, rel=2e-10)

    # At four sites, the surviving loop corrections are the elementary squares.
    runner = PatchContract.from_connected_regions(norm, 4)
    corrected = runner.contract(norm, messages=bp.messages)
    expected = loop_cluster_expand(norm, plaquettes, norm="1norm", messages=bp.messages,
                                   run_bp=False, optimize="greedy").estimate
    assert corrected == pytest.approx(expected, rel=2e-10)
    if len(shape) == 2:
        exact = psi.make_norm().contract(output_inds=(), optimize="greedy")
        assert abs(corrected / exact - 1) < abs(bp_value / exact - 1)


@pytest.mark.parametrize("backend", ("torch", "jax"))
@pytest.mark.parametrize(("shape", "bond_dim"), tuple(zip(LATTICE_SHAPES, (3, 2, 3), strict=True)))
def test_native_exact_lattice_batches_reuse_plans_with_fresh_inputs(backend, shape, bond_dim):
    if backend == "torch":
        array = pytest.importorskip("torch").as_tensor
    else:
        array = pytest.importorskip("jax").numpy.asarray
    rng = np.random.default_rng(42)
    make_grid = qtn.TN2D_from_fill_fn if len(shape) == 2 else qtn.TN3D_from_fill_fn

    def positive(dims):
        return ((0.5 + rng.random(dims)) * bond_dim ** (-len(dims) / 2)).astype(np.float32)

    template = make_grid(positive, *shape, bond_dim)
    active = template.tensors[0]
    slab_axis = max(range(len(shape)), key=shape.__getitem__)
    slabs = tuple(1 if axis == slab_axis else size for axis, size in enumerate(shape))
    runner = PatchContract.from_sliding_windows(template, slabs, boundary="exact", batch_size=3)
    native_template = template.copy()
    for tensor in native_template.tensors:
        tensor.modify(data=array(tensor.data))

    for _ in range(2):
        expected, inputs = [], []
        for _ in range(5):
            value = positive(active.shape)
            reference = template.copy()
            reference.tensors[0].modify(data=value)
            expected.append(reference.contract(output_inds=(), optimize="greedy"))
            network = native_template.copy()
            network.tensors[0].modify(data=array(value))
            inputs.append(network)
        actual, report = runner.contract_batch(inputs, return_report=True)
        np.testing.assert_allclose(np.asarray(actual.data), expected, rtol=2e-6, atol=0)
        assert report.batch_sizes == (3,) * shape[slab_axis] + (2,) * shape[slab_axis]
        assert runner.cache_info()["mapped_kernels"] == shape[slab_axis]


@pytest.mark.parametrize("shape", LATTICE_SHAPES)
@pytest.mark.parametrize("bond_dim", (2, 3))
def test_exact_fermionic_peps_patch_amplitude_matches_native_contraction(shape, bond_dim):
    networks = pytest.importorskip("symmray.networks")
    constructor_name = "PEPS_fermionic_rand" if len(shape) == 2 else "PEPS3D_fermionic_rand"
    constructor = getattr(networks, constructor_name, None)
    if constructor is None:
        pytest.skip(f"Symmray does not provide {constructor_name}")
    peps = constructor("U1", *shape, bond_dim=bond_dim, flat=False, dtype="complex128", seed=17)
    occupation = {peps.site_ind(*site): peps[site].data.charge
                  for site in peps.gen_site_coos()}
    assert set(occupation.values()) == {0, 1}
    amplitude = peps.isel(occupation)
    width = (1, *shape[1:])
    expected = amplitude.contract(output_inds=(), optimize="greedy")
    assert abs(expected) > 1e-12
    runner = PatchContract.from_sliding_windows(amplitude, width, boundary="exact")
    assert runner.contract(amplitude) == pytest.approx(expected, rel=3e-12)


@pytest.mark.parametrize(("symmetry", "flat"), (("U1", False), ("Z2", True)))
def test_exact_fermionic_open_outputs_and_scalar_batch(symmetry, flat):
    networks = pytest.importorskip("symmray.networks")
    peps = networks.PEPS_fermionic_rand(symmetry, 3, 3, 2, flat=flat, dtype="complex128", seed=17)
    outputs = tuple(peps.site_ind(*site) for site in reversed(tuple(peps.gen_site_coos())))
    runner = PatchContract.from_sliding_windows(peps, (3, 1), boundary="exact")
    reference = peps.contract(output_inds=outputs, optimize="greedy")
    actual = runner.contract(peps, output_inds=outputs)
    assert actual.inds == outputs
    assert type(actual.data) is type(reference.data)
    assert actual.data.fermionic
    np.testing.assert_allclose(actual.data.to_dense(), reference.data.to_dense(), rtol=5e-12, atol=1e-13)
    with pytest.raises(ValueError, match="require scalar outputs"):
        runner.contract_batch((peps,), output_inds=outputs)
    conditional = PatchContract.from_sliding_windows(peps, (3, 1), boundary="cmi")
    with pytest.raises(ValueError, match="CMI boundaries require dense tensors"):
        conditional.contract(peps, output_inds=outputs)

    norm = peps.make_norm()
    runner = PatchContract.from_sliding_windows(norm, (3, 1), boundary="exact")
    bp = PatchContract.from_sliding_windows(norm, (3, 1), boundary="bp")
    with pytest.raises(ValueError, match="exact patch boundaries for native fermionic"):
        bp.contract(norm)
    with pytest.raises(ValueError, match="contract_bp.*2norm"):
        bp.contract_bp(norm, norm="1norm")
    expected = norm.contract(output_inds=(), optimize="greedy")
    shifted = norm.copy()
    shifted.tensors[0].modify(data=shifted.tensors[0].data * 0.4)
    shifted.exponent = 1.0
    actual, report = runner.contract_batch((norm, shifted), return_report=True)
    assert actual.inds == ("_patch_batch",)
    np.testing.assert_allclose(actual.data, (expected, 4 * expected), rtol=5e-12, atol=0)
    assert report.batch_sizes == (1,) * 6
    assert report.regions_contracted == 3
    assert report.contractions == report.batches == 6


@pytest.mark.parametrize(("symmetry", "flat"), (("U1", False), ("Z2", True)))
def test_exact_fermionic_patch_keeps_graded_dispatch_after_scalar_frontier(symmetry, flat):
    networks = pytest.importorskip("symmray.networks")
    options = dict(bond_dim=2, flat=flat, dtype="complex128")
    closed = networks.PEPS_fermionic_rand(symmetry, 2, 3, seed=17, **options).make_norm()
    other = networks.PEPS_fermionic_rand(symmetry, 2, 3, seed=42, **options)
    scale = closed.contract(all, output_inds=(), optimize="greedy")
    for block in (other, other.make_norm()):
        shifted = block.reindex({ix: f"other_{ix}" for ix in block.ind_map})
        outputs = tuple(shifted.outer_inds())
        expected = shifted.contract(all, output_inds=outputs, optimize="greedy") * scale
        combined = closed | shifted
        tids = tuple(combined.tensor_map)
        runner = PatchContract((tids[:closed.num_tensors], tids[closed.num_tensors:]))
        actual = runner.contract(combined, output_inds=outputs)
        if outputs:
            assert type(actual.data) is type(expected.data)
            np.testing.assert_allclose(actual.data.to_dense(), expected.data.to_dense(), rtol=3e-12, atol=1e-12)
        else:
            assert actual == pytest.approx(expected, rel=3e-12)


@pytest.mark.parametrize(("symmetry", "flat", "bp_runner"),
                         (("U1", False, "plain"), ("U1", False, "relay"),
                          ("Z2", True, "plain"), ("Z2", True, "relay")))
def test_fermionic_d2bp_accepts_patch_schedule(symmetry, flat, bp_runner):
    networks = pytest.importorskip("symmray.networks")
    peps = networks.PEPS_fermionic_rand(symmetry, 2, 3, 2, flat=flat, dtype="complex128", seed=17)
    cover = PatchContract.from_sliding_windows(peps, (2, 2), boundary="exact")
    result = cover.contract_bp(
        peps, bp_runner=bp_runner, tol=1e-11,
        relay_opts={"memory_first_leg": True, "seed": 37},
    )
    assert result.norm == "2norm"
    assert result.bp_converged
    assert all(message.fermionic for message in result.messages.values())
    if flat:
        assert all(type(message) is type(peps.tensors[0].data)
                   for message in result.messages.values())
    left, right = cover.patches
    weights = tuple(result.bp.get_cluster_norm(region).contract(optimize="greedy")
                    for region in (left, right, left & right))
    assert result.estimate == pytest.approx(weights[0] * weights[1] / weights[2], rel=3e-12)
    expected = peps.make_norm().contract(output_inds=(), optimize="greedy")
    assert result.expand((tuple(peps.tensor_map),), optimize="greedy") == pytest.approx(expected, rel=3e-12)
    reused = cover.contract_bp(peps, messages=result.messages, run_bp=False)
    assert reused.bp_iterations is None
    assert reused.estimate == pytest.approx(result.estimate, rel=3e-12)


@pytest.mark.parametrize("geometry", ("chain", "cyclic_graph"))
@pytest.mark.parametrize(("symmetry", "flat", "bp_runner"),
                         (("U1", False, "relay"), ("Z2", True, "plain")))
def test_fermionic_exact_patches_and_d2bp_on_pairwise_graphs(geometry, symmetry, flat, bp_runner):
    networks = pytest.importorskip("symmray.networks")
    options = dict(bond_dim=2 if flat else 3, flat=flat, dtype="complex128", seed=17)
    if geometry == "chain":
        state = networks.MPS_fermionic_rand(symmetry, 7, **options)
    else:
        edges = ((0, 1), (1, 2), (0, 2), (2, 3), (2, 4), (3, 4), (4, 5))
        state = networks.TN_fermionic_from_edges_rand(symmetry, edges, phys_dim=2, **options)

    cover = PatchContract.from_connected_regions(state, 3)
    exact = PatchContract(reversed(cover.patches))
    outputs = tuple(state.site_ind(site) for site in reversed(state.sites))
    with pytest.raises(ValueError, match=r"Use contract_bp\(state\) for a squared norm"):
        cover.contract(state)
    with pytest.raises(ValueError, match="Use boundary='exact' for open outputs"):
        cover.contract(state, output_inds=outputs)
    expected = state.contract(all, output_inds=outputs, optimize="greedy")
    actual = exact.contract(state, output_inds=outputs)
    assert actual.inds == outputs
    assert type(actual.data) is type(expected.data)
    np.testing.assert_allclose(actual.data.to_dense(), expected.data.to_dense(), rtol=3e-12, atol=1e-13)

    expected_norm = state.make_norm().contract(all, output_inds=(), optimize="greedy")
    result = cover.contract_bp(state, norm="2norm", bp_runner=bp_runner, tol=1e-11)
    assert result.bp_converged
    assert all(message.fermionic for message in result.messages.values())
    full_norm = result.expand((tuple(state.tensor_map),), optimize="greedy")
    assert full_norm == pytest.approx(expected_norm, rel=3e-12)
    if geometry == "chain":
        assert result.estimate == pytest.approx(expected_norm, rel=3e-12)
    else:
        singletons = tuple((tid,) for tid in state.tensor_map)
        bp_norm = result.expand(singletons, optimize="greedy")
        assert abs(result.estimate - expected_norm) < abs(bp_norm - expected_norm)


@pytest.mark.parametrize("wrap", [(True, False), (False, True), (True, True)])
def test_sliding_windows_wrap_selected_axes_and_cache_separately(wrap):
    state = qtn.PEPS.rand(4, 5, 1, seed=18)
    tids = {site: next(iter(state.tag_map[state.site_tag(*site)])) for site in state.gen_site_coos()}
    shapes = ((2, 3), (3, 2))
    plan = PatchContract.from_sliding_windows(state, shapes, periodic=wrap)
    expected = {
        frozenset(tids[(x + i) % 4, (y + j) % 5] for i in range(h) for j in range(w))
        for h, w in shapes
        for x in range(4 if wrap[0] else 5 - h)
        for y in range(5 if wrap[1] else 6 - w)
    }
    assert set(plan.patches) == expected
    assert len(PatchContract.from_sliding_windows(state, shapes).patches) == 17
    assert len(PatchContract.from_sliding_windows(state, (4, 5), periodic=True).patches) == 1
    with pytest.raises(ValueError, match="periodic"):
        PatchContract.from_sliding_windows(state, shapes, periodic=(True,))


def test_overlapping_absorption_preserves_open_indices_and_batches_values():
    tn = qtn.TensorNetwork([
        qtn.Tensor(np.arange(1.0, 5.0).reshape(2, 2), inds=("y", "a")),
        qtn.Tensor(np.array([2.0, 3.0]), inds=("y",)),
        qtn.Tensor(np.arange(3.0, 7.0).reshape(2, 2), inds=("y", "b")),
    ])
    a, b, c = tn.tensor_map
    sweep = PatchContract(((a, b), (b, c), (a, c)))
    output = ("b", "a")
    expected = tn.contract(output_inds=output, optimize="greedy").data
    changed = tn.copy()
    changed.tensor_map[b].modify(data=3 * changed.tensor_map[b].data)
    changed.exponent = 1.0
    assert sweep.contract(tn, output_inds=output).inds == output
    np.testing.assert_allclose(sweep.contract(changed, output_inds=output).data, 30 * expected)
    assert sweep.cache_info()["hits"] > 0
    batch, report = sweep.contract_batch((tn, changed), output_inds=output, return_report=True)
    assert batch.inds == ("_patch_batch", *output)
    np.testing.assert_allclose(batch.data, [expected, 30 * expected])
    assert (report.input_patches, report.regions_contracted, report.contractions) == (3, 2, 2)


def test_vectorized_exact_batch_uses_native_torch_values():
    torch = pytest.importorskip("torch")
    q0 = torch.tensor([1., 2.], requires_grad=True)
    q1 = torch.tensor([4., 5.], requires_grad=True)
    rhs = torch.tensor([1., 3.])
    networks = [qtn.TensorNetwork([qtn.Tensor(left, inds=("x",)),
                                  qtn.Tensor(rhs, inds=("x",))]) for left in (q0, q1)]
    sweep = PatchContract([(tid,) for tid in networks[0].tensor_map])
    actual = sweep.contract_batch(networks).data
    torch.testing.assert_close(actual, torch.stack([(q0 * rhs).sum(), (q1 * rhs).sum()]))
    actual.sum().backward()
    torch.testing.assert_close(q0.grad, rhs)
    torch.testing.assert_close(q1.grad, rhs)

    def contract_input(value):
        network = networks[0].copy()
        network.tensors[0].modify(data=value)
        return sweep.contract(network)

    inputs = torch.stack([q0.detach(), q1.detach()]).requires_grad_()
    vmapped = torch.vmap(contract_input)(inputs)
    torch.testing.assert_close(vmapped, actual.detach())
    vmapped.sum().backward()
    torch.testing.assert_close(inputs.grad, rhs.expand_as(inputs))


def test_torch_batch_applies_fractional_exponents_to_integer_results():
    torch = pytest.importorskip("torch")
    tn = qtn.TensorNetwork([qtn.Tensor(torch.tensor(10), inds=())])
    shifted = tn.copy()
    shifted.exponent = .5
    plan = PatchContract([tuple(tn.tensor_map)])
    networks = (tn, shifted)
    expected = torch.stack([plan.contract(network) for network in networks])
    torch.testing.assert_close(plan.contract_batch(networks).data, expected)


def test_jitted_jax_exact_batches_reuse_kernels_and_preserve_gradients():
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    rhs = jnp.array([[1., 2.], [3., 4.]])
    template = qtn.TensorNetwork((qtn.Tensor(jnp.ones(2), inds=("x",)),
                                  qtn.Tensor(rhs, inds=("x", "y"))))
    active, other = template.tensor_map
    runner = PatchContract(((active,), (other,)), batch_size=2)

    def make_batch(values):
        networks = [template.copy() for _ in range(len(values))]
        for tn, value in zip(networks, values, strict=True):
            tn.tensor_map[active].modify(data=value)
        return networks

    values = jnp.arange(10, dtype=jnp.float32).reshape(5, 2)
    actual, report = runner.contract_batch(make_batch(values), output_inds=("y",), return_report=True)
    np.testing.assert_allclose(actual.data, values @ rhs)
    assert report.regions_contracted == 2
    assert report.batch_sizes == (2, 2, 2, 2, 1, 1)
    cached = runner.cache_info()
    assert cached["mapped_kernels"] == 2

    def run(batch):
        return runner.contract_batch(make_batch(batch), output_inds=("y",)).data

    np.testing.assert_allclose(jax.jit(run)(values + 2), (values + 2) @ rhs)
    np.testing.assert_allclose(jax.grad(lambda x: run(x).sum())(values),
                               jnp.broadcast_to(rhs.sum(axis=1), values.shape))
    reused = runner.cache_info()
    assert reused["mapped_kernels"] == cached["mapped_kernels"]
    assert reused["hits"] > cached["hits"]


@pytest.mark.parametrize("boundary", ("exact", "cmi"))
def test_sliced_optimizer_tree_dispatches_batch_members_separately(boundary):
    torch = pytest.importorskip("torch")
    template = qtn.TensorNetwork((qtn.Tensor(torch.ones(2, 3), inds=("x", "y")),
                                  qtn.Tensor(torch.ones(3, 4), inds=("y", "z")),
                                  qtn.Tensor(torch.ones(4, 2), inds=("z", "x"))))
    tree = template.contraction_tree(output_inds=(), optimize="greedy")
    tree = tree.remove_ind(next(iter(tree.size_dict)))
    runner = PatchContract((tuple(template.tensor_map),), optimize=tree, boundary=boundary)
    changed = template.copy()
    changed.tensors[0].modify(data=2 * changed.tensors[0].data)
    values, report = runner.contract_batch((template, changed), return_report=True)
    torch.testing.assert_close(values.data, torch.tensor([24., 48.]))
    assert report.batch_sizes == (1, 1)
    assert report.peak_memory_log2 == pytest.approx(tree.peak_size(log=2))


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_native_bp_batches_group_independent_regions(backend):
    if backend == "torch":
        array = pytest.importorskip("torch").as_tensor
    else:
        array = pytest.importorskip("jax").numpy.asarray
    rng = np.random.default_rng(82)
    tn = qtn.TN2D_from_fill_fn(lambda shape: .5 + rng.random(shape), 3, 4, 2)
    for tensor in tn.tensors:
        tensor.modify(data=array(tensor.data.astype(np.float32)))
    baseline = PatchContract.from_sliding_windows(tn, (2, 2), batch_size=1)
    runner = PatchContract.from_sliding_windows(tn, (2, 2), batch_size=4)
    expected, serial_report = baseline.contract(tn, return_report=True)
    actual, report = runner.contract(tn, return_report=True)
    assert float(actual) == pytest.approx(float(expected), rel=2e-6)
    assert report.regions_contracted == serial_report.regions_contracted
    assert report.contractions == sum(report.batch_sizes)
    assert report.batches < serial_report.batches
    assert 1 < max(report.batch_sizes) <= 4
    cached = runner.cache_info()
    assert cached["mapped_kernels"] > 0
    updated = tn.copy()
    updated.tensors[0].modify(data=updated.tensors[0].data * 1.1)
    assert float(runner.contract(updated)) == pytest.approx(float(baseline.contract(updated)), rel=2e-6)
    assert runner.cache_info()["mapped_kernels"] == cached["mapped_kernels"]


def test_cmi_chooses_the_cover_conditioned_on_the_correlating_index():
    left = np.array([[.9, .2], [.1, .8]])
    right = np.array([[.7, .3], [.15, .85]])
    density = np.einsum("ac,c,cb->acb", left, [.4, .6], right)
    weight = np.square(np.arange(1., 9.)).reshape(2, 2, 2)
    tn = qtn.TensorNetwork([
        qtn.Tensor(density, inds=("a", "c", "b")),
        qtn.Tensor(weight, inds=("a", "c", "b")),
    ])
    sweep = PatchContract([(tid,) for tid in tn.tensor_map], boundary="cmi", workers=2)
    candidates = {0: [(('a', 'b'), ('b', 'c')), (('a', 'c'), ('c', 'b'))]}
    value, report = sweep.contract(tn, boundary_groups=candidates, return_report=True)
    assert value == pytest.approx(np.sum(density * weight))
    assert report.regions_contracted == 2
    assert [region.contractions for region in report.region_costs] == [4, 1]
    assert sweep.contract(tn, boundary_groups={0: candidates[0][:1]}) != pytest.approx(np.sum(density * weight))


@pytest.mark.parametrize("backend", ("numpy", "torch", "jax"))
def test_cmi_peak_budget_checks_dispatches_and_mapped_lanes(backend):
    if backend == "torch":
        convert = pytest.importorskip("torch").as_tensor
    elif backend == "jax":
        convert = pytest.importorskip("jax").numpy.asarray
    else:
        convert = np.asarray
    tn = qtn.TensorNetwork([
        qtn.Tensor(convert(np.ones((2, 3, 4), dtype=np.float32)), inds=("a", "b", "c")),
        qtn.Tensor(convert(np.arange(1, 25, dtype=np.float32).reshape(2, 3, 4)), inds=("a", "b", "c")),
    ])
    patches = [(tid,) for tid in tn.tensor_map]
    baseline = PatchContract(patches, boundary="cmi")
    value, report = baseline.contract(tn, return_report=True)
    peak = max(region.peak_entries for region in report.region_costs)
    limited = PatchContract(patches, boundary="cmi", max_peak_entries=peak)
    assert float(limited.contract(tn)) == pytest.approx(float(value))
    with pytest.raises(CompressionBudgetError, match="max_peak_entries"):
        limited.contract_batch((tn, tn))
    chunked = PatchContract(patches, boundary="cmi", batch_size=1, max_peak_entries=peak)
    np.testing.assert_allclose(np.asarray(chunked.contract_batch((tn, tn)).data), [float(value)] * 2)


def test_cmi_support_preserves_shared_marginal_and_accepts_auxiliary_indices():
    aa, cc, bb = np.indices((2, 2, 2))
    mask = (aa ^ cc ^ bb) == 0
    density = mask * np.where(cc == 0, .2, .3)
    test = np.arange(1., 9.).reshape(2, 2, 2)
    tn = qtn.TensorNetwork([
        qtn.Tensor(density, inds=("a", "c", "b")), qtn.Tensor(test, inds=("a", "c", "b")),
    ])
    prefix = qtn.Tensor(np.eye(2)[aa[..., 0] ^ cc[..., 0]], inds=("a", "c", "aux"))
    suffix = qtn.Tensor(np.eye(2), inds=("aux", "b"))
    sweep = PatchContract([(tid,) for tid in tn.tensor_map], boundary="cmi")
    result, report = sweep.contract(tn, boundary_groups={0: [(('a', 'c'), ('c', 'b'))]},
                                    boundary_support={0: (prefix, suffix)}, return_report=True)
    assert result == pytest.approx(np.sum(density * test))
    assert [region.contractions for region in report.region_costs] == [3, 1]

    weights, tail = np.array([.6, 1.2]), np.array([.9, 1.1])
    colliding = qtn.TensorNetwork([
        tn.tensors[0],
        qtn.Tensor(test[..., None] * weights, inds=("a", "c", "b", "aux")),
        qtn.Tensor(tail, inds=("aux",)),
    ])
    first, second, third = colliding.tensor_map
    plan = PatchContract(((first,), (second, third)), boundary="cmi")
    batched = plan.contract_batch((colliding, colliding),
                                  boundary_groups={0: [(('a', 'c'), ('c', 'b'))]},
                                  boundary_support={0: (prefix, suffix)})
    np.testing.assert_allclose(batched.data, result * (weights @ tail), rtol=1e-12)
    signed = qtn.Tensor(np.array([[2., -1.], [-1., 2.]]), inds=("a", "b"))
    with pytest.raises(ValueError, match="finite nonnegative real tensors"):
        plan.contract_batch((colliding,), boundary_support={0: (signed,)})


@pytest.mark.parametrize("backend", ("numpy", "torch", "jax"))
def test_cmi_batch_preserves_open_outputs_support_and_lane_exponents(backend):
    if backend == "torch":
        array = pytest.importorskip("torch").as_tensor
    elif backend == "jax":
        array = pytest.importorskip("jax").numpy.asarray
    else:
        array = np.asarray
    rng = np.random.default_rng(19)
    shape = (2, 3, 2, 2)
    rhs = qtn.Tensor(array(rng.uniform(.2, 1., shape[:3]).astype("float32")), inds=("a", "b", "c"))
    networks = [qtn.TensorNetwork([
        qtn.Tensor(array(rng.uniform(.2, 1., shape).astype("float32")), inds=("a", "b", "c", "u")),
        rhs,
    ]) for _ in range(5)]
    networks[-1].exponent = 0.5
    runner = PatchContract([(tid,) for tid in networks[0].tensor_map], boundary="cmi", batch_size=2)
    groups = {0: [(("a", "b", "u"), ("b", "c", "u"))]}
    support = {0: (qtn.Tensor(array(np.array([[1., .5], [.25, 1.]], dtype="float32")),
                              inds=("a", "c")),)}
    options = dict(output_inds=("u",), boundary_groups=groups, boundary_support=support)
    actual, report = runner.contract_batch(networks, return_report=True, **options)
    expected = [runner.contract(tn, **options).data for tn in networks]
    assert actual.inds == ("_patch_batch", "u")
    np.testing.assert_allclose(actual.data, expected, rtol=2e-6)
    assert tuple(report.batch_sizes) == (2,) * 8 + (1,) * 4
    if backend != "numpy":
        assert runner.cache_info()["mapped_kernels"] == 4
    invalid = networks[0].copy()
    invalid.tensors[0].modify(data=-invalid.tensors[0].data)
    with pytest.raises(ValueError, match="finite nonnegative"):
        runner.contract_batch((networks[0], invalid), **options)


def test_fixed_cmi_jax_jit_vmap_and_gradients():
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    rng = np.random.default_rng(70)
    rhs = qtn.Tensor(jnp.asarray(rng.uniform(.3, 1., (2, 2, 2))), inds=("a", "b", "c"))
    template = qtn.TensorNetwork([
        qtn.Tensor(jnp.ones((2, 2, 2)), inds=rhs.inds), rhs,
    ])
    runner = PatchContract([(tid,) for tid in template.tensor_map], boundary="cmi", batch_size=2, workers=2)

    def network(data):
        tn = template.copy()
        tn.tensors[0].modify(data=data)
        return tn

    def batch(values):
        return runner.contract_batch(tuple(map(network, values)), validate_cmi=False).data

    values = jnp.asarray(rng.uniform(.2, 1., (3, 2, 2, 2)), dtype=jnp.float32)
    expected = jnp.stack([runner.contract(network(row)) for row in values])
    compiled = jax.jit(batch)
    np.testing.assert_allclose(compiled(values), expected, rtol=2e-6)
    kernels = runner.cache_info()["mapped_kernels"]
    assert kernels == 3
    mapped = jax.jit(jax.vmap(lambda row: runner.contract(network(row), validate_cmi=False)))
    changed = values.at[:, 0, 1, 0].multiply(0.5)
    np.testing.assert_allclose(compiled(changed), mapped(changed), rtol=2e-6)
    np.testing.assert_allclose(jax.grad(lambda a: compiled(a).sum())(values),
                               jax.grad(lambda a: mapped(a).sum())(values), rtol=3e-6)
    assert runner.cache_info()["mapped_kernels"] == kernels
    with pytest.raises(ValueError, match="validate_cmi=False"):
        jax.jit(lambda row: runner.contract(network(row)))(values[0])


@pytest.mark.parametrize("backend", ("numpy", "jax"))
def test_cmi_batch_keeps_separate_lanes_across_multiple_cuts(backend):
    array = np.asarray if backend == "numpy" else pytest.importorskip("jax").numpy.asarray
    rng = np.random.default_rng(36)
    first = qtn.TN2D_from_fill_fn(lambda shape: array(rng.uniform(.2, 1., shape)), 3, 4, 2)
    second = first.copy()
    for tensor in second.tensors:
        tensor.modify(data=array(rng.uniform(.3, 1., tensor.shape)))
    plan = PatchContract.from_sliding_windows(first, (3, 1), boundary="cmi")
    expected = [float(plan.contract(tn)) for tn in (first, second)]
    actual, report = plan.contract_batch((first, second), return_report=True)
    np.testing.assert_allclose(actual.data, expected, rtol=4e-6)
    assert report.regions_contracted == 4
    assert report.batch_sizes == (2,) * 7


@pytest.mark.parametrize("backend", ("numpy", "torch", "jax"))
def test_adaptive_cmi_batch_selects_a_cover_per_input(backend):
    if backend == "torch":
        array = pytest.importorskip("torch").as_tensor
    elif backend == "jax":
        array = pytest.importorskip("jax").numpy.asarray
    else:
        array = np.asarray
    left = np.array([[.9, .2], [.1, .8]])
    right = np.array([[.7, .3], [.15, .85]])
    density = np.einsum("ac,c,cb->acb", left, [.4, .6], right)
    weight = np.square(np.arange(1., 9.)).reshape(2, 2, 2)
    extension, tail = np.array([.8, 1.3]), np.array([.6, .2])
    densities = (density, density.swapaxes(0, 1)) * 2
    networks = [qtn.TensorNetwork([
        qtn.Tensor(array(data), inds=("a", "c", "b")),
        qtn.Tensor(array((lane + 1) * weight[..., None] * extension), inds=("a", "c", "b", "z")),
        qtn.Tensor(array(tail), inds=("z",)),
    ]) for lane, data in enumerate(densities)]
    plan = PatchContract([(tid,) for tid in networks[0].tensor_map], boundary="cmi")
    groups = {0: [(("a", "b"), ("a", "c")), (("a", "c"), ("c", "b"))]}
    expected = [(lane + 1) * np.sum(data * weight) * (extension @ tail) for lane, data in enumerate(densities)]
    values, report = plan.contract_batch(networks, boundary_groups=groups, return_report=True)
    np.testing.assert_allclose(values.data, expected, rtol=3e-6)
    assert report.batch_sizes == (4, 4, 2, 2, 2, 2, 2, 2, 4)
    for tn, correct, wrong in zip(networks, expected, (0, 1) * 2, strict=True):
        assert plan.contract(tn, boundary_groups={0: [groups[0][wrong]]}) != pytest.approx(correct)


def test_cmi_preserves_a_shared_hyperedge_when_absorbing_a_patch():
    rng = np.random.default_rng(17)
    density = (rng.random((2, 2))[:, :, None] * rng.random((2, 2))[:, None, :])
    tn = qtn.TensorNetwork([
        qtn.Tensor(density, inds=("x", "a", "b")),
        qtn.Tensor(rng.uniform(.6, 1.4, (2, 2, 2)), inds=("a", "x", "u")),
        qtn.Tensor(rng.uniform(.6, 1.4, (2, 2, 2)), inds=("b", "x", "v")),
        qtn.Tensor(rng.uniform(.6, 1.4, (2, 2, 2)), inds=("x", "u", "v")),
    ])
    a, b, c, d = tn.tensor_map
    plan = PatchContract(((a,), (b, c), (d,)), boundary="cmi")
    changed = tn.copy()
    changed.tensors[1].modify(data=tn.tensors[1].data * np.array([.8, 1.3]))
    cover = {0: [(('a', 'x'), ('x', 'b'))]}
    references = [network.contract(output_inds=(), optimize="greedy") for network in (tn, changed)]
    actual = [plan.contract(network, boundary_groups=cover) for network in (tn, changed)]
    np.testing.assert_allclose(actual, references, rtol=1e-12)
    batch = plan.contract_batch((tn, changed), boundary_groups=cover)
    np.testing.assert_allclose(batch.data, references, rtol=1e-12)


@pytest.mark.parametrize("backend", ("numpy", "torch", "jax"))
def test_complex_cmi_selects_phase_sensitive_covers_per_lane(backend):
    if backend == "torch":
        array = pytest.importorskip("torch").as_tensor
    elif backend == "jax":
        array = pytest.importorskip("jax").numpy.asarray
    else:
        array = np.asarray
    left = np.array([[1, -2j], [-1, 2j]], dtype="complex64")
    right = np.array([[1j, -1j], [1 + 2j, 1 - 2j]], dtype="complex64")
    amplitude = left[:, :, None] * right[None, :, :]
    weight = np.arange(1, 9, dtype="float32").reshape(2, 2, 2)
    values = (amplitude, amplitude.swapaxes(0, 1))
    networks = [qtn.TensorNetwork([
        qtn.Tensor(array(data), inds=("a", "c", "b")),
        qtn.Tensor(array(weight), inds=("a", "c", "b")),
    ]) for data in values]
    plan = PatchContract([(tid,) for tid in networks[0].tensor_map], boundary="cmi")
    covers = [(('a', 'c'), ('c', 'b')), (('a', 'c'), ('a', 'b'))]
    expected = [np.sum(data * weight) for data in values]
    result, report = plan.contract_batch(networks, boundary_groups={0: covers}, return_report=True)
    np.testing.assert_allclose(result.data, expected, rtol=2e-6, atol=2e-6)
    assert report.batch_sizes == (2, 2, 1, 1, 1, 1)
    for lane, network in enumerate(networks):
        single = plan.contract(network, boundary_groups={0: covers})
        wrong = plan.contract(network, boundary_groups={0: [covers[1 - lane]]})
        np.testing.assert_allclose(single, expected[lane], rtol=2e-6, atol=2e-6)
        assert abs(complex(wrong) - expected[lane]) > 1e-2


@pytest.mark.parametrize("backend", ("numpy", "torch", "jax"))
def test_complex_cmi_keeps_small_rank_one_slices(backend):
    if backend == "torch":
        array = pytest.importorskip("torch").as_tensor
    elif backend == "jax":
        array = pytest.importorskip("jax").numpy.asarray
    else:
        array = np.asarray
    # Both slices contribute one. Squaring the small amplitude before
    # conditioning on s loses its Schmidt vector in single precision.
    a = np.zeros((2, 2, 2), dtype="complex64")
    a[0, :, 0] = (1, 1e-25j)
    b = np.zeros_like(a)
    b[0, :, 0] = (1, -1e25j)
    tn = qtn.TensorNetwork([qtn.Tensor(array(x), inds=("l", "s", "r")) for x in (a, b)])
    plan = PatchContract([(0,), (1,)], boundary="cmi")
    np.testing.assert_allclose(plan.contract(tn), 2, rtol=2e-6)
    np.testing.assert_allclose(plan.contract_batch((tn, tn)).data, [2, 2], rtol=2e-6)


def test_complex_cmi_cover_scores_restore_slice_weights():
    # The two covers rank in opposite orders under uniform and physical weights.
    real, imag = np.random.default_rng(13).normal(size=(2, 2, 2, 2))
    a = real + 1j * imag
    a[:, 1] *= 10
    covers = [(("a", "b"), ("a", "c")), (("a", "b"), ("b", "c"))]
    estimates, scores = [], []
    for axis in (0, 1):
        u, s, vh = np.linalg.svd(np.moveaxis(a, axis, 0))
        mass = (s**2).sum(axis=1)
        p = s**2 / mass[:, None]
        scores.append(np.average(-(p * np.log(p)).sum(axis=1), weights=mass))
        estimates.append(np.sum(u[:, :, :1] * s[:, :1, None] * vh[:, :1]))
    tn = qtn.TensorNetwork([qtn.Tensor(x, inds=("a", "b", "c")) for x in (a, np.ones_like(a))])
    plan = PatchContract([(0,), (1,)], boundary="cmi")
    expected = estimates[np.argmin(scores)]
    np.testing.assert_allclose(plan.contract(tn, boundary_groups={0: covers}), expected)
    np.testing.assert_allclose(plan.contract_batch((tn, tn), boundary_groups={0: covers}).data,
                               [expected, expected])


def test_complex_cmi_matches_conditional_svd_and_caps_gram():
    rng = np.random.default_rng(85)
    amplitudes = rng.normal(size=(2, 3, 2)) + 1j * rng.normal(size=(2, 3, 2))
    amplitudes[1] = 0
    weights = rng.normal(size=(3, 2)) + 1j * rng.normal(size=(3, 2))
    tn = qtn.TensorNetwork([qtn.Tensor(amplitudes, inds=("c", "a", "b")),
                            qtn.Tensor(weights, inds=("a", "b"))])
    patches = [(tid,) for tid in tn.tensor_map]
    plan = PatchContract(patches, boundary="cmi")
    u, s, vh = np.linalg.svd(amplitudes, full_matrices=False)
    approximation = u[..., :, :1] * s[..., :1, None] * vh[..., :1, :]
    expected = np.sum(approximation * weights, axis=(1, 2))
    np.testing.assert_allclose(plan.contract(tn, output_inds=("c",)).data, expected, atol=1e-12)

    scaled = tn.copy()
    scaled.tensors[0].modify(data=amplitudes.astype("complex64") * np.float32(1e20))
    scaled.tensors[1].modify(data=weights.astype("complex64") * np.float32(1e-20))
    with np.errstate(over="raise", invalid="raise"):
        np.testing.assert_allclose(plan.contract(scaled, output_inds=("c",)).data, expected,
                                   rtol=2e-6, atol=2e-6)

    real = tn.copy()
    real.tensors[0].modify(data=np.abs(amplitudes))
    real.tensors[1].modify(data=np.abs(weights))
    mixed = plan.contract_batch((real, tn), output_inds=("c",))
    np.testing.assert_allclose(mixed.data, [plan.contract(real, output_inds=("c",)).data, expected], atol=1e-12)

    limited = PatchContract(patches, boundary="cmi", max_frontier_entries=6)
    with pytest.raises(ValueError, match="8 frontier entries"):
        limited.contract(tn, output_inds=("c",))
    invalid = tn.copy()
    invalid.tensors[0].modify(data=np.full_like(amplitudes, complex(0., np.inf)))
    with pytest.raises(ValueError, match="finite complex amplitudes"):
        plan.contract(invalid, output_inds=("c",))


def test_complex_cmi_support_preserves_retained_squared_norm():
    u, v = np.array([1, 2j]), np.array([1j, -1])
    amplitude = np.outer(u, v)
    weights = np.array([[1., 2.], [3., 4.]])
    support = qtn.Tensor(np.eye(2), inds=("a", "b"))
    tn = qtn.TensorNetwork([qtn.Tensor(amplitude, inds=("a", "b")),
                            qtn.Tensor(weights, inds=("a", "b"))])
    plan = PatchContract([(tid,) for tid in tn.tensor_map], boundary="cmi")
    restricted = amplitude * support.data
    expected = np.sum(restricted * weights) * np.linalg.norm(amplitude) / np.linalg.norm(restricted)
    np.testing.assert_allclose(plan.contract(tn, boundary_support={0: [support]}), expected, atol=1e-12)
    empty = qtn.Tensor(np.zeros((2, 2)), inds=("a", "b"))
    with pytest.raises(ValueError, match="removed a positive shared squared norm"):
        plan.contract(tn, boundary_support={0: [empty]})


@pytest.mark.parametrize("backend", ("torch", "jax"))
def test_fixed_complex_cmi_gradients(backend):
    if backend == "torch":
        torch = pytest.importorskip("torch")
        array = torch.as_tensor
    else:
        jax = pytest.importorskip("jax")
        array = jax.numpy.asarray
    base = np.array([[1 + .2j, .1 + 2j], [-.7j, 1 + .2j]], dtype="complex64")
    direction = np.array([[.3j, -.11], [.7, -.4j]], dtype="complex64")
    weights = np.array([[1., 2.], [.7, -.5]], dtype="float32")
    tn = qtn.TensorNetwork([qtn.Tensor(array(base), inds=("a", "b")),
                            qtn.Tensor(array(weights), inds=("a", "b"))])
    plan = PatchContract([(tid,) for tid in tn.tensor_map], boundary="cmi")

    def loss(theta):
        changed = tn.copy()
        changed.tensors[0].modify(data=array(base) + theta * array(direction))
        return abs(plan.contract(changed, validate_cmi=False)) ** 2

    def reference(theta):
        u, s, vh = np.linalg.svd(base + theta * direction, full_matrices=False)
        return abs(np.sum(np.outer(u[:, 0] * s[0], vh[0, :]) * weights)) ** 2

    delta = 0.002
    expected = (reference(delta) - reference(-delta)) / (2 * delta)
    if backend == "torch":
        theta = torch.tensor(0., requires_grad=True)
        gradient, = torch.autograd.grad(loss(theta), theta)
    else:
        gradient = jax.jit(jax.grad(loss))(0.)
    assert float(gradient) == pytest.approx(expected, rel=3e-3, abs=3e-3)


def test_graph_sliding_windows_support_cmi_and_exact_batches(monkeypatch):
    edges = ((0, 1), (1, 2), (1, 3), (2, 3), (3, 4), (4, 5), (4, 6),
             (5, 6), (6, 7), (7, 8), (8, 9), (7, 9))
    rng = np.random.default_rng(14)
    site_inds = [tuple(f"e{i}" for i, edge in enumerate(edges) if site in edge)
                 for site in rng.permutation(10)]
    tn = qtn.TensorNetwork([
        qtn.Tensor(rng.uniform(.8, 1.2, (2,) * len(inds)), inds=inds) for inds in site_inds
    ])
    plan = PatchContract.from_sliding_windows(tn, 4, boundary="cmi", batch_size=2,
                                              max_frontier_entries=64)
    assert len(plan.patches) == 7
    assert all(len(region) == 4 for region in plan.patches)
    assert all(len(first & second) == 3 for first, second in zip(plan.patches, plan.patches[1:]))
    assert frozenset().union(*plan.patches) == tn.tensor_map.keys()
    reversed_ids = tuple(reversed(tn.tensor_map))
    supplied = PatchContract.from_sliding_windows(tn, 4, tensor_order=reversed_ids, stride=3)
    assert supplied.patches[0] == frozenset(reversed_ids[:4])
    assert supplied.patches[-1] == frozenset(reversed_ids[-4:])

    changed = tn.copy()
    changed.tensors[0].modify(data=tn.tensors[0].data * np.array([.7, 1.2]))
    networks = (tn, changed, tn)
    expected = [plan.contract(network) for network in networks]
    values, report = plan.contract_batch(networks, return_report=True)
    np.testing.assert_allclose(values.data, expected, rtol=1e-12)
    assert report.regions_contracted == len(plan.patches)
    assert set(report.batch_sizes) == {1, 2}

    exact = PatchContract.from_sliding_windows(tn, 4, boundary="exact", batch_size=2)
    references = [network.contract(output_inds=(), optimize="greedy") for network in networks]
    np.testing.assert_allclose(exact.contract_batch(networks).data, references, rtol=1e-12)

    def forbidden(*args, **kwargs):
        pytest.fail("The frontier limit must be checked before contracting any patch")

    monkeypatch.setattr(PatchContract, "_marginals", forbidden)
    limited = PatchContract.from_sliding_windows(tn, 4, boundary="cmi", max_frontier_entries=1)
    with pytest.raises(ValueError, match="max_frontier_entries=1"):
        limited.contract(tn)
    with pytest.raises(ValueError, match="max_frontier_entries=1"):
        limited.contract_batch(networks)


def test_all_connected_regions_and_parallel_gray_product():
    ring = qtn.TensorNetwork([
        qtn.Tensor(np.array([[1.0, .3], [.4, .8]]), inds=(f"x{i}", f"x{(i+1)%4}"))
        for i in range(4)
    ])
    sweep = PatchContract.from_connected_regions(ring, 3, workers=2, bp_options={"tol": 1e-5})
    assert [len(set(r for r in sweep.patches if len(r) == n)) for n in (1, 2, 3)] == [4, 4, 4]
    expected = loop_cluster_expand(ring, sweep.patches, norm="1norm", optimize="greedy").estimate
    assert sweep.contract(ring) == pytest.approx(expected)
    assert sweep.contract(ring) == pytest.approx(expected)
    result = sweep.contract_bp(ring, norm="1norm", tol=1e-11)
    assert result.bp_converged and result.bp_max_mdiff <= 1e-11
    assert result.estimate == pytest.approx(expected)
    messages = dict(result.messages)
    warm = sweep.contract_bp(ring, norm="1norm", messages=messages, tol=1e-11)
    assert warm.bp_converged
    assert warm.estimate == pytest.approx(result.estimate)
    assert all(messages[key] is value for key, value in result.messages.items())
    assert sweep.bp_options == {"tol": 1e-5}
    value, report = sweep.contract(ring, messages=messages, return_report=True)
    assert value == pytest.approx(result.estimate)
    assert report.contractions > 0
    assert sweep.cache_info()["hits"] > 0
    assert sweep.cache_info()["region_plans"] == 1
    exact = PatchContract.from_connected_regions(ring, 3, boundary="exact")
    assert exact.patches == sweep.patches
    assert exact.contract(ring) == pytest.approx(ring.contract(all, optimize="greedy"))
    wrong_plan = PatchContract(((max(ring.tensor_map) + 1,),))
    with pytest.raises(ValueError, match="unknown tensor ids"):
        wrong_plan.contract_bp(ring, norm="1norm")
    with pytest.raises(ValueError, match="max_regions"):
        PatchContract.from_connected_regions(ring, 3, max_regions=3)


def test_connected_region_plan_checks_shared_index_incidence():
    tn = qtn.TensorNetwork([
        qtn.Tensor(np.array([[1., .3], [.4, .8]]), inds=inds)
        for inds in (("a", "d"), ("a", "b"), ("b", "c"), ("c", "d"))
    ])
    plan = PatchContract.from_connected_regions(tn, 2, boundary="exact")
    relabelled = tn.reindex({"a": "new_a"})
    assert plan.contract(relabelled) == pytest.approx(plan.contract(tn))
    rewired = tn.copy()
    rewired.tensors[1].reindex_({"a": "c"})
    rewired.tensors[3].reindex_({"c": "a"})
    for contract in (plan.contract, plan.contract_bp):
        with pytest.raises(ValueError, match="connectivity changed"):
            contract(rewired)
    with pytest.raises(ValueError, match="connectivity changed"):
        plan.contract_batch((rewired,))
    rebuilt = PatchContract.from_connected_regions(rewired, 2, boundary="exact")
    assert rebuilt.patches != plan.patches
    assert rebuilt.contract(rewired) == pytest.approx(rewired.contract(output_inds=()))
    assert PatchContract(plan.patches).contract(rewired) == pytest.approx(rebuilt.contract(rewired))


def test_geometry_cache_extends_connected_levels_and_remaps_tensor_ids(monkeypatch):
    from pepsy.boundary import _patch_geometry

    tn = qtn.TensorNetwork([
        qtn.Tensor(np.full((2,) * len(inds), i + 1.), inds=inds)
        for i, inds in enumerate((("h", "a"), ("h", "b"), ("h", "a"), ("b",), ()))
    ])
    remapped = qtn.TensorNetwork(())
    for i, tensor in enumerate(tn.tensors):
        tensor = tensor.reindex({ix: f"new-{ix}" for ix in tensor.inds})
        if i == 0:
            tensor.modify(data=tensor.data * 1.5)
        remapped.add_tensor(tensor, tid=i + 20)

    generated = []
    original = _patch_geometry._connected_level

    def record(count, neighbors, previous, remaining):
        generated.append(1 + (len(previous[0]) if previous else 0))
        return original(count, neighbors, previous, remaining)

    monkeypatch.setattr(_patch_geometry, "_connected_level", record)
    geometry = PatchGeometryCache()
    short = PatchContract.from_connected_regions(tn, 2, geometry_cache=geometry)
    long = PatchContract.from_connected_regions(tn, 4, geometry_cache=geometry, boundary="exact")
    assert generated == [1, 2, 3, 4]
    assert long.patches[:len(short.patches)] == short.patches

    moved = PatchContract.from_connected_regions(remapped, 4, geometry_cache=geometry, boundary="exact")
    translation = dict(zip(tn.tensor_map, remapped.tensor_map, strict=True))
    assert moved.patches == tuple(frozenset(translation[tid] for tid in patch) for patch in long.patches)
    assert moved.contract(remapped) == pytest.approx(remapped.contract(output_inds=()))
    assert moved.contract(remapped) == pytest.approx(1.5 * long.contract(tn))
    assert generated == [1, 2, 3, 4]
    with pytest.raises(ValueError, match="max_regions"):
        geometry.connected_regions(remapped, 4, max_regions=len(long.patches) - 1)
    assert geometry.connected_regions(tn, 2, max_regions=len(short.patches)) == short.patches
    assert generated == [1, 2, 3, 4]


def test_geometry_cache_reuses_windows_and_checks_coverage_by_topology():
    tn = qtn.TensorNetwork([
        qtn.Tensor(np.ones((2,) * len(inds)), inds=inds)
        for inds in (("a",), ("a", "b"), ("b", "c"), ("c", "d"), ("d", "e"), ("e",))
    ])
    geometry = PatchGeometryCache()
    options = dict(geometry_cache=geometry, cover_region_size=2, max_regions=11)
    first = PatchContract.from_sliding_windows(tn, 3, **options)
    cold = geometry.cache_info()
    renamed = tn.reindex({ix: f"new-{ix}" for ix in tn.ind_map})
    assert PatchContract.from_sliding_windows(renamed, 3, **options).patches == first.patches
    warm = geometry.cache_info()
    assert warm["misses"] == cold["misses"]
    assert warm["hits"] == cold["hits"] + 3
    with pytest.raises(ValueError, match="max_regions"):
        geometry.sliding_windows(tn, 3, cover_region_size=2, max_regions=10)

    resized = tn.copy()
    for tid in resized.ind_map["a"]:
        tensor = resized.tensor_map[tid]
        tensor.modify(data=np.repeat(tensor.data, 2, axis=tensor.inds.index("a")))
    resized_windows = geometry.sliding_windows(resized, 3)
    assert resized_windows == PatchGeometryCache(max_entries=0).sliding_windows(resized, 3)
    assert resized_windows != first.patches

    coords = {tid: (i,) for i, tid in enumerate(tn.tensor_map)}
    lattice = PatchContract.from_sliding_windows(tn, 3, coordinates=coords, **options)
    rewired = tn.copy()
    for tensor in (rewired.tensors[0], rewired.tensors[-1]):
        tensor.modify(data=tensor.data[..., None], inds=(*tensor.inds, "new-long-bond"))
    with pytest.raises(ValueError, match="connectivity changed"):
        lattice.contract(rewired)
    with pytest.raises(ValueError, match="connected region uncovered"):
        geometry.sliding_windows(rewired, 3, coordinates=coords, cover_region_size=2)


def test_geometry_cache_bounds_retained_memberships():
    tn = qtn.TensorNetwork([
        qtn.Tensor(np.ones((1,) * len(inds)), inds=inds)
        for inds in (("a",), ("a", "b"), ("b", "c"), ("c",))
    ])
    geometry = PatchGeometryCache(max_entries=2, max_cached_memberships=20)
    first = geometry.connected_regions(tn, 2)
    assert len(geometry.connected_regions(tn, 4)) == 10
    # The larger answer is usable even though it exceeds the cache budget.
    assert geometry.cache_info()["cached_memberships"] == 16
    assert geometry.connected_regions(tn, 2) == first
    coords = {tid: (i,) for i, tid in enumerate(tn.tensor_map)}
    assert len(geometry.sliding_windows(tn, 2, coordinates=coords)) == 3
    assert geometry.cache_info()["cached_memberships"] == 10
    assert geometry.cache_info()["entries"] == 1
    geometry.clear()
    assert geometry.cache_info() == {"entries": 0, "cached_memberships": 0, "hits": 0, "misses": 0}


def test_irregular_scalar_regions_reuse_paths_and_refresh_boundary_reductions():
    edges = ((0, 1), (0, 2), (1, 2), (1, 3), (2, 4), (3, 4), (4, 5),
             (4, 6), (5, 6), (6, 7), (6, 8), (7, 8), (8, 9), (9, 10))
    rng = np.random.default_rng(38)
    indices = [tuple(f"e{n}" for n, edge in enumerate(edges) if site in edge) for site in range(11)]
    tn = qtn.TensorNetwork([
        qtn.Tensor(rng.uniform(.8, 1.2, (2,) * len(inds)), inds=inds) for inds in indices
    ])
    messages = {(ix, tid): rng.uniform(.7, 1.3, 2) for ix, tids in tn.ind_map.items() for tid in tids}
    plan = PatchContract.from_connected_regions(tn, 3, workers=2)

    def reference(network, boundary):
        return loop_cluster_expand(network, plan.patches, norm="1norm", messages=boundary,
                                   run_bp=False, optimize="greedy").estimate

    first, report = plan.contract(tn, messages=messages, return_report=True)
    assert first == pytest.approx(reference(tn, messages), rel=1e-12)
    cold = plan.cache_info()
    assert cold["plans"] < report.contractions

    changed = tn.copy()
    changed.tensors[4].modify(data=changed.tensors[4].data * np.array([1.2, .9]))
    key = next(iter(messages))
    updated = {**messages, key: messages[key][::-1].copy()}
    second = plan.contract(changed, messages=updated)
    assert second == pytest.approx(reference(changed, updated), rel=1e-12)
    assert second != pytest.approx(first, rel=1e-5)
    warm = plan.cache_info()
    assert warm["region_plans"] == cold["region_plans"] == 1
    assert warm["misses"] == cold["misses"]
    assert warm["hits"] - cold["hits"] == report.contractions

    ix, _ = key
    for tid in changed.ind_map[ix]:
        tensor = changed.tensor_map[tid]
        tensor.modify(data=np.repeat(tensor.data, 2, axis=tensor.inds.index(ix)))
        updated[ix, tid] = np.repeat(updated[ix, tid], 2)
    resized = plan.contract(changed, messages=updated)
    assert resized == pytest.approx(reference(changed, updated), rel=1e-12)
    assert plan.cache_info()["region_plans"] == 1
    assert plan.cache_info()["misses"] > warm["misses"]


def test_bp_pruned_tree_keeps_normalized_sum_contribution():
    tn = qtn.TensorNetwork([
        qtn.Tensor(np.array([1., 2.]), inds=("a",)),
        qtn.Tensor(np.array([[3., 1.], [1., 3.]]), inds=("a", "b")),
        qtn.Tensor(np.array([3., 1.]), inds=("b",)),
    ])
    plan = PatchContract.from_connected_regions(tn, 3)
    result = plan.contract_bp(tn, norm="1norm", combine="sum", autoreduce=True, tol=1e-12)
    assert result.bp_converged
    assert result.estimate == pytest.approx(22)
    value, exponent = result.expand(plan.patches, autoreduce=True, strip_exponent=True)
    assert value * 10**exponent == pytest.approx(22)
    # The product formula still skips the entire normalized tree.
    plan = PatchContract(plan.patches, boundary="bp", bp_options={"autoreduce": True})
    value, report = plan.contract(tn, return_report=True)
    assert value == pytest.approx(22)
    assert report.regions_contracted == 0


def test_bp_pruned_intersection_keeps_negative_count():
    # Two triangles meet at site 0, whose singleton region has weight -1.
    rng = np.random.default_rng(7)
    tn = qtn.TensorNetwork([
        qtn.Tensor(rng.uniform(.5, 1.5, (2,) * len(inds)), inds=tuple(inds))
        for inds in ("acdf", "ab", "bc", "de", "ef")
    ])
    plan = PatchContract([(0, 1, 2), (0, 3, 4)], boundary="bp")
    result = plan.contract_bp(tn, norm="1norm", combine="sum", autoreduce=False, tol=1e-12)
    assert result.bp_converged
    assert (frozenset({0}), -1) in result.region_counts
    assert result.expand(plan.patches, autoreduce=True) == pytest.approx(result.estimate, rel=1e-11)


@pytest.mark.filterwarnings("ignore:Belief propagation did not converge after 1 iterations:UserWarning")
@pytest.mark.parametrize("boundary", ("uniform", "bp-one-step", "frozen", "unconverged"))
def test_bp_pruning_requires_confirmed_convergence(boundary):
    tn = qtn.TensorNetwork([
        qtn.Tensor(np.array([1., 2.]), inds=("a",)),
        qtn.Tensor(np.array([[3., 1.], [1., 3.]]), inds=("a", "b")),
        qtn.Tensor(np.array([[4., 1.], [2., 1.]]), inds=("b", "c")),
        qtn.Tensor(np.array([3., 1.]), inds=("c",)),
    ])
    patches = [tuple(tn.tensor_map)]
    if boundary in ("uniform", "bp-one-step"):
        plan = PatchContract(patches, boundary=boundary, bp_options={"autoreduce": True})
        value, report = plan.contract(tn, return_report=True)
        assert report.regions_contracted == 1
        assert value == pytest.approx(114)
    else:
        plan = PatchContract(patches, boundary="bp")
        messages = {(ix, tid): np.ones(2) for ix, tids in tn.ind_map.items() for tid in tids}
        result = plan.contract_bp(tn, norm="1norm", messages=messages, autoreduce=True,
                                  run_bp=boundary == "unconverged", update="parallel",
                                  max_iterations=1, require_fixed_point=False)
        assert not result.bp_converged
        assert result.estimate == pytest.approx(114)
        assert result.expand(patches, autoreduce=True) == pytest.approx(114)


@pytest.mark.parametrize("schedule", ["sequential", "parallel", "batched"])
def test_su_windows_refresh_gauges_and_match_frozen_expansion(monkeypatch, schedule):
    from quimb.tensor.belief_propagation import D1BP

    def forbidden(*args, **kwargs):
        pytest.fail("SU boundaries must not run a BP solve")

    monkeypatch.setattr(D1BP, "run", forbidden)
    rng = np.random.default_rng(388)
    tn = qtn.TN2D_from_fill_fn(lambda shape: rng.uniform(.2, 1., shape), 3, 4, 2)
    su_options = dict(max_iterations=2, schedule=schedule)
    if schedule == "parallel":
        su_options["max_workers"] = 2
    plan = PatchContract.from_sliding_windows(
        tn, (2, 2), boundary="su", su_options=su_options, bp_options={"autoreduce": True},
    )
    for _ in range(2):
        tn.tensors[0].modify(data=rng.uniform(.2, 1., tn.tensors[0].shape))
        before = [t.data.copy() for t in tn.tensors]
        core, weights, info = gauge_all_simple(tn, **su_options)
        assert info["iterations"] == 2 and not info["bp_checks"]
        reference = plan.contract_bp(core, norm="1norm", gauges=weights, run_bp=False)
        actual, report = plan.contract(tn, return_report=True)
        assert actual == pytest.approx(reference.estimate, rel=1e-11)
        assert report.regions_contracted == len(reference.region_counts)
        for old, tensor in zip(before, tn.tensors, strict=True):
            np.testing.assert_array_equal(tensor.data, old)
    full = PatchContract.from_sliding_windows(tn, (3, 4), boundary="su", su_options=su_options)
    assert full.contract(tn) == pytest.approx(tn.contract(all, optimize="greedy"), rel=1e-11)


def test_su_boundary_defaults_and_conflicts(monkeypatch):
    rng = np.random.default_rng(988)
    tn = qtn.TN2D_from_fill_fn(lambda shape: rng.uniform(.2, 1., shape), 2, 3, 2)
    plan = PatchContract.from_connected_regions(tn, 3, boundary="su")
    core, gauges, _ = gauge_all_simple(tn, max_iterations=2)
    expected = plan.contract_bp(core, norm="1norm", gauges=gauges, run_bp=False).estimate
    assert plan.contract(tn) == pytest.approx(expected)
    monkeypatch.setattr("pepsy.boundary.patches.gauge_all_simple", lambda *a, **kw: pytest.fail("regauged"))
    assert plan.contract(core, gauges=gauges) == pytest.approx(expected)
    with pytest.raises(ValueError, match="Explicit gauges"):
        PatchContract(plan.patches).contract(core, gauges=gauges)
    with pytest.raises(ValueError, match="explicit messages"):
        plan.contract(tn, messages={})
    with pytest.raises(ValueError, match="BP solve"):
        PatchContract(plan.patches, boundary="su", bp_options={"run_bp": True}).contract(tn)
    with pytest.raises(ValueError, match="closed scalar"):
        plan.contract(qtn.PEPS.rand(2, 3, 2, seed=5))
    with pytest.raises(ValueError, match="su_options"):
        PatchContract(plan.patches, boundary="bp", su_options={})
    with pytest.raises(ValueError, match="su_options"):
        PatchContract(plan.patches, boundary="su", su_options={"inplace": True})


@pytest.mark.filterwarnings("ignore:Sequential SU encountered a numerical failure:RuntimeWarning")
@pytest.mark.parametrize("magnitude", [0., 1.e-180])
def test_automatic_su_handles_zero_and_underflowing_pair_norms(magnitude):
    tn = qtn.TensorNetwork([
        qtn.Tensor(np.array([1., 0.]), inds=("x",)),
        qtn.Tensor(np.array([magnitude, 1.]), inds=("x",)),
    ])
    plan = PatchContract([(0, 1)], boundary="su")
    with np.errstate(invalid="raise", divide="raise"):
        actual = plan.contract(tn)
    assert actual == pytest.approx(magnitude, rel=1e-12, abs=0)
    assert np.array_equal(tn.tensors[1].data, [magnitude, 1.])


def test_su_retry_respects_explicit_schedule(monkeypatch):
    def fail_sequential(tn, **opts):
        if opts.get("schedule") != "batched":
            raise np.linalg.LinAlgError("singular pair")
        return gauge_all_simple(tn, **opts)

    monkeypatch.setattr("pepsy.boundary.patches.gauge_all_simple", fail_sequential)
    tn = qtn.TN2D_from_fill_fn(lambda shape: np.ones(shape), 2, 2, 2)
    with pytest.warns(RuntimeWarning, match="Retrying"):
        assert PatchContract([(0, 1, 2, 3)], boundary="su").contract(tn) == pytest.approx(16)
    explicit = PatchContract([(0, 1, 2, 3)], boundary="su", su_options={"schedule": "sequential"})
    with pytest.raises(np.linalg.LinAlgError, match="singular pair"):
        explicit.contract(tn)


def test_su_full_window_carries_large_exponent_through_the_tree():
    rng = np.random.default_rng(374)
    tn = qtn.TN2D_from_fill_fn(lambda shape: rng.uniform(.3, 1., shape), 5, 5, 2)
    tn.exponent = 4.5
    ref = tn.contract(all, optimize="greedy")
    core, weights, _ = gauge_all_simple(tn, schedule="batched", max_iterations=4, equalize_norms=True)
    assert core.exponent > 320
    plan = PatchContract.from_sliding_windows(core, (5, 5), boundary="su")
    assert plan.contract(core, gauges=weights) == pytest.approx(ref, rel=2e-11)
    core.exponent += 500
    plan = PatchContract.from_sliding_windows(
        core, (5, 5), boundary="su", bp_options={"strip_exponent": True},
    )
    phase, exponent = plan.contract(core, gauges=weights)
    assert phase == pytest.approx(1.)
    assert exponent == pytest.approx(500 + np.log10(ref), abs=1e-11)


@pytest.mark.parametrize("scale", [1e180, 1e-200])
def test_batched_su_scales_before_reduced_product(scale):
    tn = qtn.TensorNetwork([qtn.Tensor(np.full(2, scale), inds=("x",)) for _ in range(2)])
    tn.exponent = -2 * np.log10(scale)
    plan = PatchContract([(0, 1)], boundary="su",
                         su_options={"schedule": "batched", "equalize_norms": True})
    assert plan.contract(tn) == pytest.approx(2., rel=1e-12)


@pytest.mark.parametrize("combine", ["prod", "sum"])
def test_su_signed_windows_are_invariant_to_core_rescaling(combine):
    rng = np.random.default_rng(374)
    tn = qtn.TN2D_from_fill_fn(lambda shape: rng.uniform(.3, 1., shape), 3, 4, 2)
    core, weights, _ = gauge_all_simple(tn, schedule="batched", max_iterations=2)
    plan = PatchContract.from_sliding_windows(
        core, (2, 2), boundary="su", bp_options={"combine": combine}, workers=2,
    )
    ref = plan.contract(core, gauges=weights)
    core.multiply_each_(1e-100)
    core.exponent += 100 * core.num_tensors
    assert plan.contract(core, gauges=weights) == pytest.approx(ref, rel=2e-11)


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_su_mapped_regions_keep_their_own_exponents_and_zeros(backend):
    if backend == "torch":
        array = pytest.importorskip("torch").as_tensor
    else:
        array = pytest.importorskip("jax").numpy.asarray
    tn = qtn.TensorNetwork([
        qtn.Tensor(array(np.full(2, scale, dtype=np.float32)), inds=(ix,))
        for ix, scale in (("a", 1e-24), ("a", 1e-24), ("b", 1e24), ("b", 1e24))
    ])
    runner = PatchContract([(0, 1), (2, 3)], boundary="su", batch_size=4)
    value, report = runner.contract(tn, gauges={}, return_report=True)
    assert report.batch_sizes == (2,)
    assert float(value) == pytest.approx(4., rel=5e-5)
    tn.tensors[0].modify(data=tn.arrays[0] * 0.)
    assert float(runner.contract(tn, gauges={})) == 0.


@pytest.mark.parametrize("options", [{}, {"backend": "numpy"}, {"autojit": False}])
def test_su_sliced_tree_combines_scaled_slices(options):
    tn = qtn.TensorNetwork([
        qtn.Tensor(np.full((2, 2), 1e-150), inds=inds)
        for inds in (("x", "y"), ("y", "z"), ("z", "x"))
    ])
    tn.exponent = 450.
    tree = tn.contraction_tree(output_inds=(), optimize="greedy")
    sliced = tree.remove_ind(next(iter(tree.size_dict)))
    plan = PatchContract(
        [(0, 1, 2)], boundary="su", optimize=sliced, bp_options={"contract_opts": options},
    )
    assert plan.contract(tn, gauges={}) == pytest.approx(8., rel=1e-12)


@pytest.mark.parametrize("dtype", ["float64", "complex128"])
def test_su_orthogonal_overlap_keeps_its_scaled_torch_gradient(dtype):
    torch = pytest.importorskip("torch")
    x = torch.tensor([1., 0.], dtype=getattr(torch, dtype), requires_grad=True)
    y = torch.tensor([0., 2.], dtype=x.dtype)
    tn = qtn.TensorNetwork([qtn.Tensor(v, inds=("a",)) for v in (x, y)])
    tn.exponent = 1.
    plan = PatchContract([(0, 1)], boundary="su")
    value = plan.contract(tn, gauges={})
    assert value.item() == 0.
    torch.testing.assert_close(torch.autograd.grad(value.real, x)[0], 10 * y)
    tn.exponent = 500.
    assert plan.contract(tn, gauges={}).item() == 0.


@pytest.mark.parametrize("equalize", [False, True])
def test_su_full_window_preserves_torch_derivatives(equalize):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(721)
    tn = qtn.TN2D_from_fill_fn(
        lambda shape: torch.as_tensor(rng.uniform(.2, 1., shape)).requires_grad_(), 2, 3, 2,
    )
    plan = PatchContract.from_sliding_windows(
        tn, (2, 3), boundary="su", su_options={"schedule": "batched", "equalize_norms": equalize},
    )
    actual = torch.autograd.grad(plan.contract(tn), tn.arrays)
    expected = torch.autograd.grad(tn.contract(all, optimize="greedy"), tn.arrays)
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)


def test_jitted_su_stops_on_device_and_differentiates_through_scale():
    jax = pytest.importorskip("jax")
    rng = np.random.default_rng(887)
    tn = qtn.TN2D_from_fill_fn(
        lambda shape: jax.numpy.asarray(rng.uniform(.3, 1., shape)), 2, 2, 2,
    )
    opts = dict(max_iterations=6, tol=1e-3, schedule="batched", equalize_norms=True)
    plan = PatchContract.from_sliding_windows(tn, (2, 2), boundary="su")

    def evaluate(x):
        work = tn.copy()
        work.tensors[0].modify(data=x)
        core, gauges, info = gauge_all_simple(work, **opts)
        return plan.contract(core, gauges=gauges), (info["iterations"], info["max_sdiff"])

    def exact(x):
        work = tn.copy()
        work.tensors[0].modify(data=x)
        return work.contract(all, optimize="greedy")

    compiled = jax.jit(jax.value_and_grad(evaluate, has_aux=True))
    for x in (tn.arrays[0], 1.1 * tn.arrays[0]):
        (value, (count, residual)), grad = compiled(x)
        assert 1 < int(count) < opts["max_iterations"] and float(residual) <= opts["tol"]
        expected, expected_grad = jax.value_and_grad(exact)(x)
        np.testing.assert_allclose(value, expected, rtol=2e-5)
        np.testing.assert_allclose(grad, expected_grad, rtol=3e-4)


@pytest.mark.parametrize("backend", ["torch", "cuda", "jax"])
def test_su_complex_windows_on_dense_backends(backend):
    if backend == "jax":
        array = pytest.importorskip("jax").numpy.asarray
    else:
        torch = pytest.importorskip("torch")
        if backend == "cuda" and not torch.cuda.is_available():
            pytest.skip("CUDA unavailable")
        device = "cuda" if backend == "cuda" else "cpu"

        def array(x):
            return torch.as_tensor(x, device=device)

    rng = np.random.default_rng(87)
    tn = qtn.TN2D_from_fill_fn(
        lambda shape: array((rng.random(shape) + 1j * rng.random(shape)).astype("complex64")), 2, 3, 2,
    )
    plan = PatchContract.from_sliding_windows(tn, (2, 2), boundary="su", su_options={"schedule": "batched"})
    value = plan.contract(tn)
    if backend != "jax":
        assert value.device.type == device
    assert np.isfinite(complex(value))
    full = PatchContract.from_sliding_windows(tn, (2, 3), boundary="su", su_options={"schedule": "batched"})
    assert complex(full.contract(tn)) == pytest.approx(complex(tn.contract(all, optimize="greedy")), rel=2e-5)
    zero = qtn.TensorNetwork([
        qtn.Tensor(array(row), inds=("x",)) for row in np.eye(2, dtype="complex64")
    ])
    result = PatchContract([(0, 1)], boundary="su", su_options={"schedule": "batched"}).contract(zero)
    assert result.dtype == zero.tensors[0].dtype and complex(result) == 0
    if backend != "jax":
        assert result.device.type == device


@pytest.mark.parametrize("boundary", ("uniform", "bp-one-step"))
def test_fixed_scalar_patch_boundaries_match_frozen_messages(boundary):
    rng = np.random.default_rng(17)
    tn = qtn.TN2D_from_fill_fn(lambda shape: .2 + rng.random(shape), 3, 4, 3)
    plan = PatchContract.from_sliding_windows(tn, (2, 2), boundary=boundary)
    baseline = PatchContract(plan.patches, boundary="bp")

    for scale in (1.0, 2.5):
        tensor = tn[tn.site_tag(1, 2)]
        data = tensor.data.copy()
        data[0, ...] *= scale
        tensor.modify(data=data)
        messages = {}
        for ix, (a, b) in tn.ind_map.items():
            for source, target in ((a, b), (b, a)):
                sender = tn.tensor_map[source]
                axes = tuple(i for i, ind in enumerate(sender.inds) if ind != ix)
                messages[ix, target] = (np.ones(tn.ind_size(ix)) if boundary == "uniform"
                                        else sender.data.sum(axis=axes))

        expected, expected_report = baseline.contract(tn, messages=messages, return_report=True)
        actual, report = plan.contract(tn, return_report=True)
        assert actual == pytest.approx(expected, rel=5e-12)
        assert report == expected_report
        assert plan.contract(tn) == pytest.approx(expected, rel=5e-12)

    assert plan.cache_info()["region_plans"] == 1
    with pytest.raises(ValueError, match="Use boundary='bp' for explicit messages"):
        plan.contract(tn, messages=messages)


def test_one_step_boundary_keeps_uniform_messages_on_singular_bonds():
    tn = qtn.TensorNetwork([
        qtn.Tensor(np.array([[1., -1.], [3., -3.]]), inds=("a", "b")),
        qtn.Tensor(np.array([[1., 2.], [3., 5.]]), inds=("b", "c")),
        qtn.Tensor(np.array([[2., 1.], [1., 4.]]), inds=("c", "d")),
        qtn.Tensor(np.array([[2., 2.], [5., 5.]]), inds=("d", "a")),
    ])
    a, b, c, d = tn.tensor_map
    patches = ((a, b), (b, c), (c, d), (d, a))
    messages = {}
    for ix, (source, target) in tn.ind_map.items():
        for left, right in ((source, target), (target, source)):
            sender = tn.tensor_map[left]
            messages[ix, right] = (np.ones(2) if ix == "a"
                                   else sender.data.sum(axis=1 - sender.inds.index(ix)))
    expected = PatchContract(patches, boundary="bp").contract(tn, messages=messages)
    assert expected != 0
    plan = PatchContract(patches, boundary="bp-one-step")
    with np.errstate(all="raise"):
        assert plan.contract(tn) == pytest.approx(expected)


def test_sliding_3d_windows_cover_connected_triples_with_fewer_terms():
    tn = qtn.TN3D_with_value(1.0, 4, 4, 4, 1)
    windows = PatchContract.from_sliding_windows(tn, 3, cover_region_size=3, workers=2)
    connected = PatchContract.from_connected_regions(tn, 3)
    counts = ScalarClusterCache().regions_for(tn, windows.patches)
    assert [sum(len(patch) == n for patch in connected.patches) for n in (1, 2, 3)] == [64, 144, 528]
    assert len(windows.patches) == 8
    assert all(len(patch) == 27 for patch in windows.patches)
    assert len(counts) == 27
    value, report = windows.contract(tn, return_report=True)
    assert value == pytest.approx(1.0)
    assert (report.input_patches, report.regions_contracted, report.contractions) == (8, 27, 27)
    assert {cost.tensor_ids for cost in report.region_costs} == {region for region, _ in counts}
    assert report.flops_log10 == pytest.approx(np.log10(sum(cost.flops for cost in report.region_costs)))
    assert report.peak_memory_log2 == pytest.approx(np.log2(max(cost.peak_entries for cost in report.region_costs)))


def test_report_uses_the_executed_tree_from_pepsy_optimizer():
    tn = qtn.TensorNetwork([
        qtn.Tensor(np.ones((2, 3)), inds=("a", "b")),
        qtn.Tensor(np.ones((3, 4)), inds=("b", "c")),
        qtn.Tensor(np.ones((4, 2)), inds=("c", "a")),
    ])
    optimizer = build_optimizer(optlib="sbplx", max_repeats=2, parallel=False, progbar=False)
    runner = PatchContract((tuple(tn.tensor_map),), optimize=optimizer)
    value, report = runner.contract(tn, return_report=True)
    tree = tn.contraction_tree(output_inds=(), optimize=optimizer)
    assert value == pytest.approx(24.0)
    assert report.contractions == 1
    assert report.flops_log10 == pytest.approx(tree.total_flops(log=10))
    assert report.peak_memory_log2 == pytest.approx(tree.peak_size(log=2))
    _, reused_report = runner.contract(tn, return_report=True)
    assert reused_report == report
    assert runner.cache_info()["hits"] >= 1


def test_single_tensor_report_uses_pepsy_zero_flop_convention():
    tn = qtn.TensorNetwork([qtn.Tensor(np.array(2.0), inds=())])
    runner = PatchContract((tuple(tn.tensor_map),))
    value, report = runner.contract(tn, return_report=True)
    assert value == 2.0
    assert report.contractions == 1
    assert report.region_costs[0].flops == 0
    assert report.flops_log10 == report.region_costs[0].flops_log10 == 0


def test_rectangular_3d_window_size_is_independent_of_connected_size():
    tn = qtn.TN3D_with_value(1.0, 4, 4, 4, 1)
    windows = PatchContract.from_sliding_windows(tn, (3, 3, 2), cover_region_size=2)
    assert len(windows.patches) == 12
    assert all(len(patch) == 18 for patch in windows.patches)
    with pytest.raises(ValueError, match="connected region uncovered"):
        PatchContract.from_sliding_windows(tn, (3, 3, 2), cover_region_size=3)


def test_sliding_windows_flush_the_final_edge_and_contract_open_outputs():
    rng = np.random.default_rng(24)
    lattice = qtn.TN2D_from_fill_fn(rng.random, 4, 5, 2)
    tn = qtn.TensorNetwork(lattice.tensors)
    coords = {next(iter(tn.tag_map[lattice.site_tag(*site)])): site
              for site in lattice.gen_site_coos()}
    output = next(iter(tn.ind_map))
    windows = PatchContract.from_sliding_windows(
        tn, (2, 3), stride=(1, 3), coordinates=coords,
        cover_region_size=2, boundary="exact",
    )
    assert len(windows.patches) == 6
    assert {coords[tid] for tid in windows.patches[-1]} == {
        (2, 2), (2, 3), (2, 4), (3, 2), (3, 3), (3, 4),
    }
    expected = tn.contract(output_inds=(output,), optimize="greedy")
    np.testing.assert_allclose(windows.contract(tn, output_inds=(output,)).data, expected.data)


def test_sliding_windows_check_site_and_connected_region_coverage():
    tn = qtn.TN2D_with_value(1.0, 4, 5, 1)
    with pytest.raises(ValueError, match="tensors uncovered"):
        PatchContract.from_sliding_windows(tn, (1, 2), stride=(2, 1))
    with pytest.raises(ValueError, match="connected region uncovered"):
        PatchContract.from_sliding_windows(tn, (2, 2), stride=(1, 2), cover_region_size=2)


def test_mixed_sliding_windows_share_coverage_and_cross_orientation_counts():
    tn = qtn.TN2D_with_value(1.0, 4, 4, 1)
    geometry = PatchGeometryCache()
    for shape in ((2, 3), (3, 2)):
        with pytest.raises(ValueError, match="connected region uncovered"):
            geometry.sliding_windows(tn, shape, cover_region_size=3)
    # Only the union covers every straight triple. Repeating an orientation
    # must preserve the order of first occurrences without doubling a weight.
    shapes = [(2, 3), (3, 2), (2, 3)]
    plan = PatchContract.from_sliding_windows(
        tn, shapes, cover_region_size=3, geometry_cache=geometry,
    )
    assert plan.patches == (geometry.sliding_windows(tn, (2, 3)) +
                            geometry.sliding_windows(tn, (3, 2)))
    assert len(plan.patches) == 12
    assert geometry.sliding_windows(tn, iter(shapes[:2]), cover_region_size=3) == plan.patches
    # Enumerate all subsets independently of the region graph recursion.
    expected = {}
    for k in range(1, len(plan.patches) + 1):
        for subset in combinations(plan.patches, k):
            overlap = frozenset.intersection(*subset)
            if overlap:
                expected[overlap] = expected.get(overlap, 0) + (-1)**(k + 1)
    counts = dict(ScalarClusterCache().regions_for(tn, plan.patches))
    assert counts == {r: c for r, c in expected.items() if c}
    assert len(counts) == 45 and min(counts.values()) == -3 and max(counts.values()) == 2
    with pytest.raises(ValueError, match="single window_shape"):
        geometry.sliding_windows(tn, shapes, block_shape=(2, 3))
    with pytest.raises(ValueError, match="lattice extent"):
        geometry.sliding_windows(tn, ((2, 3), (5, 3)))


def test_scalar_patch_counts_include_a_strict_three_way_intersection(monkeypatch):
    tn = qtn.TensorNetwork([
        qtn.Tensor(np.ones((2, 2)), inds=(f"x{i}", f"x{(i+1)%5}")) for i in range(5)
    ])
    a, b, c, d, e = tn.tensor_map
    patches = ((a, b, c, d), (a, b, c, e), (a, b, d, e))
    cache = ScalarClusterCache()
    counts = dict(cache.regions_for(tn, patches))
    np.testing.assert_array_equal([counts[frozenset(r)] for r in patches], [1, 1, 1])
    for site in (c, d, e):
        assert counts[frozenset((a, b, site))] == -1
    assert counts[frozenset((a, b))] == 1
    assert dict(cache.regions_for(tn, patches, max_region_terms=12)) == counts
    assert len(cache.counted_regions) == 1
    with pytest.raises(ValueError, match="max_region_terms"):
        cache.regions_for(tn, patches, max_region_terms=11)

    def forbidden(*args, **kwargs):
        pytest.fail("The region budget must be checked before BP runs")

    monkeypatch.setattr("pepsy.bp.cluster._run_plain_bp", forbidden)
    plan = PatchContract(patches, boundary="bp", bp_options={"max_region_terms": 11})
    with pytest.raises(ValueError, match="max_region_terms"):
        plan.contract(tn)
