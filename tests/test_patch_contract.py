"""Patch schedules, conditional boundaries and independent region execution."""

import numpy as np
import pytest
import quimb.tensor as qtn

from pepsy.boundary import PatchContract
from pepsy.bp import ScalarClusterCache, loop_cluster_expand
from pepsy.tensors import build_optimizer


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


def test_sliced_optimizer_tree_dispatches_batch_members_separately():
    torch = pytest.importorskip("torch")
    template = qtn.TensorNetwork((qtn.Tensor(torch.ones(2, 3), inds=("x", "y")),
                                  qtn.Tensor(torch.ones(3, 4), inds=("y", "z")),
                                  qtn.Tensor(torch.ones(4, 2), inds=("z", "x"))))
    tree = template.contraction_tree(output_inds=(), optimize="greedy")
    tree = tree.remove_ind(next(iter(tree.size_dict)))
    runner = PatchContract((tuple(template.tensor_map),), optimize=tree)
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


def test_all_connected_regions_and_parallel_gray_product():
    ring = qtn.TensorNetwork([
        qtn.Tensor(np.array([[1.0, .3], [.4, .8]]), inds=(f"x{i}", f"x{(i+1)%4}"))
        for i in range(4)
    ])
    sweep = PatchContract.from_connected_regions(ring, 3, workers=2)
    assert [len(set(r for r in sweep.patches if len(r) == n)) for n in (1, 2, 3)] == [4, 4, 4]
    expected = loop_cluster_expand(ring, sweep.patches, norm="1norm", optimize="greedy").estimate
    assert sweep.contract(ring) == pytest.approx(expected)
    assert sweep.contract(ring) == pytest.approx(expected)
    assert sweep.cache_info()["hits"] > 0
    assert sweep.cache_info()["region_plans"] == 1
    with pytest.raises(ValueError, match="max_regions"):
        PatchContract.from_connected_regions(ring, 3, max_regions=3)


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


def test_scalar_patch_counts_include_a_strict_three_way_intersection():
    tn = qtn.TensorNetwork([
        qtn.Tensor(np.ones((2, 2)), inds=(f"x{i}", f"x{(i+1)%5}")) for i in range(5)
    ])
    a, b, c, d, e = tn.tensor_map
    patches = ((a, b, c, d), (a, b, c, e), (a, b, d, e))
    counts = dict(ScalarClusterCache().regions_for(tn, patches))
    np.testing.assert_array_equal([counts[frozenset(r)] for r in patches], [1, 1, 1])
    for site in (c, d, e):
        assert counts[frozenset((a, b, site))] == -1
    assert counts[frozenset((a, b))] == 1
