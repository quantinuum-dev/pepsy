"""BP-basis Frontier through public patch plans, including local PEPS fusion."""

import numpy as np
import pytest
import quimb.tensor as qtn

from pepsy.boundary import FrontierTrial, PatchContract
from pepsy.bp import one_norm_bp


def _plan(tn, k, *, basis="bp", bp_options=None, **options):
    return PatchContract([(i,) for i in tn.tensor_map], boundary="frontier", bp_options=bp_options,
                         frontier_options=dict(basis=basis, max_states=k, **options))


def _grid(seed=24, d=2):
    return qtn.TN2D_from_fill_fn(np.random.default_rng(seed).random, 3, 3, d)


def _unit_caps(tn):
    return {(ix, tid): np.eye(tn.ind_size(ix))[0] for ix, tids in tn.ind_map.items() for tid in tids}


def test_joint_environment_after_signed_merge():
    # At step 1, the two paths of size 10 cancel. The last label has
    # smaller amplitude than the preceding one and a much larger suffix.
    tn = qtn.TensorNetwork([
        qtn.Tensor(np.array([1., -1.]), inds=("a",)),
        qtn.Tensor(np.array([[1., 10., 2., 1j], [0., 10., 0., 0.]]).reshape(2, 2, 2),
                   inds=("a", "b", "c")),
        qtn.Tensor(np.diag([1., -4j]), inds=("b", "c")),
    ])
    caps = _unit_caps(tn)
    value, report = _plan(tn, 2).contract(tn, messages=caps, return_report=True)
    assert value == pytest.approx(5.)
    step = report.frontier_steps[1]
    assert (step.branches, step.candidates, step.retained) == (8, 3, 2)
    assert step.retained_weight_fraction == pytest.approx(.5)
    assert step.trials[0].loss == 0.
    assert report.frontier_bp_iterations is None
    assert report.frontier_reverse_branches > 0
    for kwargs in (dict(alpha=0.), dict(ranking="magnitude"), dict(env_k=1)):
        z, report = _plan(tn, 2, **kwargs).contract(tn, messages=caps, return_report=True)
        assert z == pytest.approx(1.)
        assert bool(report.frontier_reverse_branches) == ("env_k" in kwargs)


def test_vacuum_survives_ranking_and_zero_is_valid():
    tn = qtn.TensorNetwork([qtn.Tensor(np.array([1., 50.]), inds=("x",)),
                            qtn.Tensor(np.array([-50., 1.]), inds=("x",))])
    caps = _unit_caps(tn)
    assert _plan(tn, 1).contract(tn, messages=caps) == pytest.approx(-50.)
    assert _plan(tn, 2).contract(tn, messages=caps) == pytest.approx(0.)
    tn.tensors[0].modify(data=np.array([0., -2.]))
    assert _plan(tn, 2).contract(tn, messages=caps) == pytest.approx(-2.)


def test_ties_follow_declared_virtual_index_order():
    tn = qtn.TensorNetwork([qtn.Tensor(np.ones((2, 2)), inds=("x", "y")),
                            qtn.Tensor(np.array([[1., 2.], [3., 0.]]), inds=("x", "y"))])
    caps = _unit_caps(tn)
    for order, value in [(("x", "y"), 3.), (("y", "x"), 4.)]:
        pc = _plan(tn, 2, ranking="magnitude", tie_order=order)
        assert pc.contract(tn, messages=caps) == pytest.approx(value)
    with pytest.raises(ValueError, match="tie_order"):
        _plan(tn, 2, tie_order=("y", "y")).contract(tn)


@pytest.mark.parametrize("basis", ["bp", "gram"])
def test_vacuum_matches_bp_and_full_capacity_matches_exact(basis):
    tn = _grid(d=3)
    b = one_norm_bp(tn, method="d1bp", tol=1.e-10, diis=False)
    assert b.converged
    messages = b.messages
    saved = {k: v.copy() for k, v in messages.items()}
    reference = tn.contract(all, optimize="greedy")
    tn.exponent = -2.
    for k, target in ((1, b.contract()), (81, reference)):
        runner = _plan(tn, k, basis=basis, window=4, env_k=3)
        assert runner.contract(tn, messages=messages) == pytest.approx(target * .01, rel=1.e-11)
        z, report = runner.contract(tn, return_report=True)
        assert z == pytest.approx(target * .01, rel=1.e-11)
        assert report.frontier_bp_iterations > 0
        assert report.frontier_bp_max_mdiff <= 1.e-10
        assert max(s.retained for s in report.frontier_steps) <= k
    warm = _plan(tn, 81, basis=basis, bp_options={"run_bp": True})
    z, report = warm.contract(tn, messages=messages, return_report=True)
    assert report.frontier_bp_iterations is not None
    assert z == pytest.approx(reference * .01)
    for key in saved:
        np.testing.assert_array_equal(messages[key], saved[key])


def test_overlapping_blocks_and_repeated_use():
    tn = _grid()
    pc = PatchContract([(0, 1), (1, 2), (2,), (3, 4), (5,), (6, 7, 8)], boundary="frontier",
                       frontier_options=dict(basis="gram", max_states=256, window=4))
    for factor in (1., 2.):
        tn.tensors[0].modify(data=tn.tensors[0].data * factor)
        v, report = pc.contract(tn, return_report=True)
        assert v == pytest.approx(tn.contract(all, optimize="greedy"), rel=1.e-12)
        assert sorted(s.step for s in report.frontier_steps) == [0, 1, 3, 4, 5]
        assert sorted(tid for region in report.region_costs for tid in region.tensor_ids) == list(range(9))
        assert report.region_costs[0].flops > 0
    assert pc.cache_info()["sweeps"] == 1
    assert pc.cache_info()["hits"] > 0
    sliding = PatchContract.from_sliding_windows(
        tn, (2, 2), boundary="frontier", frontier_options=dict(basis="bp", max_states=256))
    assert sliding.contract(tn) == pytest.approx(v, rel=1.e-12)


def test_adaptive_order_and_cost_report():
    tn = _grid()
    pc = _plan(tn, 2, window=4, cost_weight=.001)
    z, report = pc.contract(tn, return_report=True)
    assert pc.contract(tn, return_report=True) == (z, report)
    order = [s.step for s in report.frontier_steps]
    assert order != sorted(order) and sorted(order) == list(range(9))
    assert order[0] == 0
    for step in report.frontier_steps:
        assert step.step == step.trials[0].step
        assert step.trials[0].objective == min(t.objective for t in step.trials)
        for t in step.trials:
            assert isinstance(t, FrontierTrial) and t.width <= 4
            assert 0. <= t.loss <= 1.
            assert t.objective == pytest.approx(t.loss + .001*t.branches/max(
                other.branches for other in step.trials))


def _ket(n, d, dtype, seed=0):
    rng = np.random.default_rng(seed)
    graph = qtn.TN2D_from_fill_fn(np.ones, n, n, d)
    sites = []
    for i, t in graph.tensor_map.items():
        a = rng.random((*t.shape, 2))
        if np.issubdtype(dtype, np.complexfloating):
            a = a + 1j * rng.random(a.shape)
        sites.append(qtn.Tensor(a.astype(dtype), inds=(*t.inds, f"p{i}"), tags=t.tags))
    return qtn.TensorNetwork(sites)


@pytest.mark.parametrize("basis,dtype", [
    ("bp", np.complex64), ("gram", np.complex128), ("parity", np.float64), ("gram", np.float32),
])
def test_fused_norm_and_order_search(basis, dtype):
    ket = _ket(2, 3, dtype)
    ket.exponent = -1.
    saved = [(t.data.copy(), t.inds, tuple(t.tags)) for t in ket.tensors]
    vector = ket.contract(all, optimize="greedy").data
    pc = PatchContract.from_frontier_order(
        ket, frontier_options=dict(basis=basis, norm="2norm", max_states=81), optimize="greedy")
    z = pc.contract(ket)
    assert z.dtype == np.dtype(dtype)
    tol = 2.e-6 if dtype in (np.float32, np.complex64) else 2.e-12
    assert z == pytest.approx(np.vdot(vector, vector), rel=tol)
    assert ket.exponent == -1.
    for t, (data, inds, tags) in zip(ket.tensors, saved, strict=True):
        np.testing.assert_array_equal(t.data, data)
        assert t.inds == inds and tuple(t.tags) == tags


def test_gram_concentrates_plaquette_weight_on_reference_peps():
    ket = _ket(4, 3, np.float64)
    # Form the full state independently of the local squared-norm construction.
    vector = ket.contract(all, optimize="greedy").data
    exact = np.vdot(vector, vector)
    errors = [abs(_plan(ket, 256, basis=b, norm="2norm").contract(ket) / exact - 1.)
              for b in ("bp", "gram")]
    assert errors[0] == pytest.approx(3.46093961e-5, rel=1.e-5)
    assert errors[1] == pytest.approx(4.49366043e-7, rel=1.e-5)


def test_signed_complex_and_unequal_bonds():
    rng = np.random.default_rng(82)
    tensors = []
    for i, (a, b) in enumerate(((2, 3), (3, 1), (1, 2))):
        x = rng.normal(size=(a, b)) + 1j*rng.normal(size=(a, b))
        tensors.append(qtn.Tensor(x, inds=(f"x{i}", f"x{(i+1)%3}")))
    tn = qtn.TensorNetwork(tensors)
    messages = {k: rng.normal(size=v.shape) + 1j*rng.normal(size=v.shape)
                for k, v in _unit_caps(tn).items()}
    for basis in ("bp", "gram"):
        for caps in (messages, _unit_caps(tn)):
            z = _plan(tn, 16, basis=basis).contract(tn, messages=caps)
            assert z == pytest.approx(tn.contract(all, optimize="greedy"), rel=1.e-12)


@pytest.mark.parametrize("options", [
    {"basis": "bad"}, {"selection": "topk"}, {"lookahead": .4}, {"seed": 2},
    {"window": 0}, {"env_k": False}, {"alpha": -1}, {"alpha": 1.01},
    {"ranking": "bad"}, {"norm": "bad"}, {"cost_weight": np.inf},
])
def test_options_fail_closed(options):
    with pytest.raises((TypeError, ValueError)):
        _plan(_grid(), 2, **options)


def test_input_and_message_guards():
    tn = _grid()
    with pytest.raises(RuntimeError, match="failed to converge"):
        _plan(tn, 2, bp_options={"max_iterations": 1}).contract(tn)
    with pytest.raises(ValueError, match="run_bp"):
        _plan(tn, 2, bp_options={"run_bp": False}).contract(tn)
    with pytest.raises(ValueError, match="incoming"):
        _plan(tn, 2).contract(tn, messages={})
    caps = _unit_caps(tn)
    caps[next(iter(caps))] = np.zeros(2)
    with pytest.raises(ValueError, match="Degenerate"):
        _plan(tn, 2).contract(tn, messages=caps)
    with pytest.raises(ValueError, match="dangling"):
        _plan(tn, 2, norm="2norm").contract(tn)
    with pytest.raises(ValueError, match="square"):
        _plan(tn, 2, basis="parity").contract(tn)
    ket = _ket(2, 2, np.complex128)
    with pytest.raises(ValueError, match="closed"):
        _plan(ket, 2).contract(ket)
    with pytest.raises(TypeError, match="real"):
        _plan(ket, 2, basis="parity", norm="2norm").contract(ket)
    hyper = qtn.TensorNetwork([qtn.Tensor(np.ones(2), inds=("a",)) for _ in range(3)])
    with pytest.raises(ValueError, match="exactly two"):
        _plan(hyper, 2).contract(hyper)


def test_real_peps_with_signed_entries_and_physical_index_first():
    ket = qtn.PEPS.rand(2, 2, bond_dim=2, seed=10)
    for t in ket.tensors:
        t.transpose_(*reversed(t.inds))
    state = ket.contract(all, optimize="greedy").data
    for basis in ("bp", "gram", "parity"):
        pc = PatchContract.from_sliding_windows(
            ket, (1, 1), boundary="frontier",
            frontier_options=dict(basis=basis, norm="2norm", max_states=16))
        assert pc.contract(ket) == pytest.approx(np.vdot(state, state), rel=1.e-11)


def test_no_implicit_fermionic_densification():
    networks = pytest.importorskip("symmray.networks")
    ket = networks.PEPS_fermionic_rand("U1", 2, 2, 2, flat=False, dtype="complex128", seed=17)
    with pytest.raises(TypeError, match="NumPy"):
        _plan(ket, 3, norm="2norm").contract(ket)


def test_no_implicit_torch_conversion():
    torch = pytest.importorskip("torch")
    tn = _grid()
    tn.tensors[0].modify(data=torch.tensor(tn.tensors[0].data, requires_grad=True))
    with pytest.raises(TypeError, match="NumPy"):
        _plan(tn, 3).contract(tn)
