"""Sparse patch contraction, resampling, and Cotengra sweep ordering."""

from math import log

import numpy as np
import pytest
import quimb.tensor as qtn

from pepsy.boundary import FrontierStats, PatchContract, PatchContractionReport
from pepsy.tensors import build_optimizer


def runner(patches, k, **options):
    return PatchContract(patches, boundary="frontier",
                         frontier_options={"max_states": k, **options})


def test_pruning_only_at_patch_end_and_unique_absorption():
    # The largest first prefix cannot finish. Absorbing B before pruning saves it.
    tn = qtn.TensorNetwork([
        qtn.Tensor(np.array([9., 1.]), inds=("a",)),
        qtn.Tensor(np.array([[0., 0.], [0., 1.]]), inds=("a", "b")),
        qtn.Tensor(np.ones(2), inds=("b",)),
    ])
    assert runner([(0,), (1,), (2,)], 1).contract(tn) == 0.
    pc = runner([(0, 1), (0,), (1, 2), (2,)], 1)
    value, report = pc.contract(tn, return_report=True)
    assert value == pytest.approx(1.)
    assert isinstance(report, PatchContractionReport)
    assert (report.input_patches, report.regions_contracted) == (4, 2)
    assert [s.step for s in report.frontier_steps] == [0, 2]
    assert [s.width for s in report.frontier_steps] == [1, 0]
    assert all(isinstance(s, FrontierStats) and s.retained <= 1 for s in report.frontier_steps)
    assert report.region_costs[0].flops > 0
    assert pc.cache_info()["sweeps"] == 1
    assert pc.contract(tn) == value
    assert pc.cache_info()["hits"] > 0


def test_global_ranking_merge_and_reweighting(monkeypatch):
    # Binary fractions let us integrate the systematic offset exactly.
    tn = qtn.TensorNetwork([
        qtn.Tensor(np.array([.5, .25, .125, .125]), inds=("a",)),
        qtn.Tensor(np.array([1., 2., 3., 4.]), inds=("a",)),
    ])
    patches = [(0,), (1,)]
    lower, report = runner(patches, 2).contract(tn, return_report=True)
    assert lower == pytest.approx(1.)
    first, last = report.frontier_steps
    assert (first.width, first.branches, first.candidates, first.retained) == (1, 4, 4, 2)
    assert first.sampled == 0 and first.retained_weight_fraction == pytest.approx(.75)
    assert last.candidates == 1 and last.branches == 2
    pc = runner(patches, 2, selection="reweighted", seed=23)
    assert pc.contract(tn, return_report=True) == pc.contract(tn, return_report=True)

    def offset(_self, stop):
        # Use the midpoint of each equal-probability quarter of the stride.
        return (2 * ticket + 1) * stop // 8

    monkeypatch.setattr("pepsy.boundary.frontier.Random.randrange", offset)
    samples = []
    for ticket in range(4):
        value, report = pc.contract(tn, return_report=True)
        samples.append(value)
        assert report.frontier_steps[0].sampled == 1
    assert samples == pytest.approx([1.5, 1.5, 2., 2.5])
    assert np.mean(samples) == pytest.approx(tn.contract(all))


@pytest.mark.parametrize("mode", ["reweighted", "topk"])
def test_sparse_64_leg_boundary(mode):
    tn = qtn.TN2D_with_value(1., 2, 64, 2)
    opts = {"seed": 45} if mode == "reweighted" else {}
    pc = runner([(i,) for i in tn.tensor_map], 64, selection=mode, **opts)
    z, report = pc.contract(tn, return_report=True)
    assert max(s.width for s in report.frontier_steps) == 64
    assert max(s.retained for s in report.frontier_steps) == 64
    assert max(s.candidates for s in report.frontier_steps) <= 256
    if mode == "reweighted":
        assert log(z) == pytest.approx(190 * log(2), abs=2e-12)
    else:
        assert 0 < z < 2.**190


def test_merged_hyperindices_and_patch_paths():
    rng = np.random.default_rng(17)
    arrays = [rng.random(shape) for shape in [(2, 3), (3, 4), (2, 3, 4), (2, 3)]]
    tn = qtn.TensorNetwork([qtn.Tensor(a, inds=tuple(s))
                            for a, s in zip(arrays, ("ab", "bc", "abc", "ab"), strict=True)])
    tn.exponent = -2.
    expected = np.einsum("ab,bc,abc,ab->", *arrays) * .01
    pc = runner([(0,), (0, 1, 2), (2, 3)], 6)
    z, report = pc.contract(tn, return_report=True)
    assert z == pytest.approx(expected)
    assert [s.width for s in report.frontier_steps] == [2, 2, 0]
    assert [s.candidates for s in report.frontier_steps] == [6, 6, 1]
    assert report.region_costs[1].contractions == 6
    assert tn.exponent == -2.
    for a, t in zip(arrays, tn.tensors, strict=True):
        np.testing.assert_array_equal(a, t.data)
    changed = tn.copy()
    changed.tensors[1].modify(data=3 * changed.tensors[1].data)
    assert pc.contract(changed) == pytest.approx(expected * 3)
    assert pc.cache_info()["sweeps"] == 1


@pytest.mark.parametrize("patches", [[(0,), (1,)], [(0, 1)]])
def test_small_prefix_can_have_large_continuation(patches):
    tn = qtn.TensorNetwork([
        qtn.Tensor(np.array([1.e200, 1.e-200]), inds=("x",)),
        qtn.Tensor(np.array([1.e-200, 1.e200]), inds=("x",)),
    ])
    assert runner(patches, 2).contract(tn) == pytest.approx(2.)


def test_disconnected_scaled_components_and_local_traces():
    tn = qtn.TensorNetwork([
        qtn.Tensor(np.array(1.e200), inds=()), qtn.Tensor(np.eye(2), inds=("a", "a")),
        qtn.Tensor(np.array(1.e200), inds=()),
    ])
    tn.exponent = -400.
    assert runner([(0,), (1,), (2,)], 1).contract(tn) == pytest.approx(2.)
    tn.tensors[0].modify(data=np.array(0.))
    assert runner([(0, 1, 2)], 1).contract(tn) == 0.


def test_sliding_dense_and_sweep_order():
    rng = np.random.default_rng(53)
    tn = qtn.TN2D_from_fill_fn(lambda shape: rng.random(shape).astype("float32"), 3, 3, 2)
    exact = tn.contract(all, optimize="greedy")
    pc = PatchContract.from_sliding_windows(
        tn, (2, 2), boundary="frontier", frontier_options={"max_states": 512},
    )
    assert pc.contract(tn) == pytest.approx(float(exact), rel=2e-6)
    assert pc.contract(tn).dtype == np.dtype("float32")
    for optimizer in (None, build_optimizer(max_repeats=2, parallel=False)):
        ordered = PatchContract.from_frontier_order(
            tn, frontier_options={"max_states": 512}, optimize=optimizer, max_repeats=3)
        assert set(ordered.patches) == {frozenset((i,)) for i in tn.tensor_map}
        assert ordered.contract(tn) == pytest.approx(float(exact), rel=2e-6)


def test_cotengra_order_preserves_nonconsecutive_ids():
    tn = qtn.TensorNetwork([])
    for tid in (42, 7, 93, 11):
        tn.add_tensor(qtn.Tensor(np.array([1., 2.]), inds=("x",)), tid=tid)
    pc = PatchContract.from_frontier_order(tn, frontier_options={"max_states": 2}, max_repeats=3)
    assert set(pc.patches) == {frozenset((i,)) for i in (42, 7, 93, 11)}
    assert pc.contract(tn) == pytest.approx(17.)


def test_ising_basis_change_halves_peak_support():
    # Transform both ends of every bond. Only the even-parity sector survives.
    tn = qtn.TN2D_classical_ising_partition_function(6, 6, beta=.44)
    expected = tn.contract(all, optimize="greedy")
    patches = [(tid,) for tid in tn.tensor_map]
    z, report = runner(patches, 128).contract(tn, return_report=True)
    assert z == pytest.approx(expected, rel=1e-12)
    assert max(s.candidates for s in report.frontier_steps) == 128
    h = np.array([[1., 1.], [1., -1.]]) / np.sqrt(2.)
    for tensor in tn.tensors:
        data = tensor.data
        for i in range(data.ndim):
            data = np.moveaxis(np.tensordot(h, data, axes=(1, i)), 0, i)
        odd = np.indices(data.shape).sum(axis=0) % 2 == 1
        np.testing.assert_allclose(data[odd], 0., atol=1e-14)
        tensor.modify(data=np.where(odd, 0., data))
    z, report = runner(patches, 64).contract(tn, return_report=True)
    assert z == pytest.approx(expected, rel=1e-12)
    assert max(s.candidates for s in report.frontier_steps) == 64


def test_reweighted_extinction_and_tiny_tail(monkeypatch):
    tn = qtn.TensorNetwork([
        qtn.Tensor(np.array([1.e200, 1.e-200]), inds=("x",)),
        qtn.Tensor(np.array([0., 1.]), inds=("x",)),
    ])
    pc = runner([(0,), (1,)], 1, selection="reweighted", seed=1)
    assert pc.contract(tn) == 0.
    # This nonzero tail is too small for its float64 inclusion probability.
    monkeypatch.setattr("pepsy.boundary.frontier.Random.randrange", lambda _, stop: stop - 1)
    assert pc.contract(tn) == pytest.approx(1.e200, rel=1e-12)


def test_lookahead_uses_joint_support_on_a_shared_leg():
    # At x=0 the next two factors demand different y values. Each factor
    # individually has nonzero row sum, but their product is zero.
    tn = qtn.TensorNetwork([
        qtn.Tensor(np.array([9., 1.]), inds=("x",)),
        qtn.Tensor(np.array([[1., 0.], [1., 0.]]), inds=("x", "y")),
        qtn.Tensor(np.array([[0., 1.], [1., 0.]]).T, inds=("y", "x")),
    ])
    patches = [(0,), (1, 2)]
    assert runner(patches, 1).contract(tn) == 0.
    assert runner(patches, 1, lookahead=.8).contract(tn) == pytest.approx(1.)
    assert runner(patches, 1, selection="reweighted", lookahead=.8, seed=42).contract(tn) == pytest.approx(1.)


def test_lookahead_corrects_mass_instead_of_score():
    # The full continuation is known here, so importance sampling has zero variance.
    tn = qtn.TensorNetwork([
        qtn.Tensor(np.array([1., 2.]), inds=("x",)),
        qtn.Tensor(np.array([8., 1.]), inds=("x",)),
    ])
    patches = [(0,), (1,)]
    assert runner(patches, 1, lookahead=1).contract(tn) == pytest.approx(8.)
    for seed in range(15):
        value = runner(patches, 1, selection="reweighted", lookahead=1, seed=seed).contract(tn)
        assert value == pytest.approx(10.)


@pytest.mark.parametrize("opts,error", [
    (None, ValueError), ({}, ValueError), ({"max_states": 0}, ValueError),
    ({"max_states": True}, TypeError), ({"max_states": 1.5}, TypeError),
    ({"max_states": 1, "selection": "random"}, ValueError),
    ({"max_states": 1, "seed": 7}, ValueError), ({"max_states": 3, "typo": 1}, ValueError),
    ({"max_states": 2, "seed": True, "selection": "reweighted"}, TypeError),
    ({"max_states": 2, "lookahead": np.nan}, ValueError),
    ({"max_states": 2, "lookahead": 2}, ValueError),
    ({"max_states": 2, "lookahead": False}, ValueError),
])
def test_bad_options(opts, error):
    with pytest.raises(error):
        PatchContract([(0,)], boundary="frontier", frontier_options=opts)


def test_scope_and_input_validation():
    tn = qtn.TensorNetwork([qtn.Tensor(np.ones(2), inds=("x",)) for _ in range(2)])
    pc = runner([(0,), (1,)], 2)
    with pytest.raises(ValueError, match="frontier_options"):
        PatchContract([(0,)], frontier_options={"max_states": 1})
    for limit in ("max_frontier_entries", "max_peak_entries"):
        with pytest.raises(ValueError, match=limit):
            PatchContract([(0,)], boundary="frontier", frontier_options={"max_states": 1},
                          **{limit: 3})
    with pytest.raises(ValueError, match="scalar"):
        pc.contract(tn, output_inds=("x",))
    with pytest.raises(ValueError, match="closed"):
        runner([(0,)], 1).contract(qtn.TensorNetwork([tn.tensors[0]]))
    with pytest.raises(ValueError, match="require boundary='exact'"):
        pc.contract_batch([tn])
    for x in (-1., np.inf, np.nan):
        tn.tensors[1].modify(data=np.array([1., x]))
        with pytest.raises(ValueError, match="nonnegative"):
            pc.contract(tn)
    tn.tensors[1].modify(data=np.array([1., 2.j]))
    with pytest.raises(TypeError, match="real NumPy"):
        pc.contract(tn)


def test_no_implicit_detach():
    torch = pytest.importorskip("torch")
    tn = qtn.TensorNetwork([qtn.Tensor(torch.ones(2, requires_grad=True), inds=("x",))
                            for _ in range(2)])
    with pytest.raises(TypeError, match="real NumPy"):
        runner([(0,), (1,)], 2).contract(tn)
