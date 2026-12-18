"""Patch schedules, conditional boundaries and independent region execution."""

import numpy as np
import pytest
import quimb.tensor as qtn

from pepsy.boundary import PatchContract
from pepsy.bp import ScalarClusterCache, loop_cluster_expand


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
    batch = sweep.contract_batch((tn, changed), output_inds=output)
    assert batch.inds == ("_patch_batch", *output)
    np.testing.assert_allclose(batch.data, [expected, 30 * expected])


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
    assert sweep.contract(tn, boundary_groups=candidates) == pytest.approx(np.sum(density * weight))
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
    result = sweep.contract(tn, boundary_groups={0: [(('a', 'c'), ('c', 'b'))]},
                            boundary_support={0: (prefix, suffix)})
    assert result == pytest.approx(np.sum(density * test))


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
