from itertools import product

import cotengra as ctg
import numpy as np
import pytest
import quimb.tensor as qtn

from pepsy.bp import CompressionBudgetError, PNESeamProjector, sliding_partitioned_expand


def _layered_network(complex_data=False):
    rng = np.random.default_rng(17)
    seams = tuple((f"a{i}", f"b{i}") for i in range(1, 4))
    indices = ((), *seams, ())
    tensors = []
    for left, right in zip(indices[:-1], indices[1:], strict=True):
        shape = (2, 3) * (bool(left) + bool(right))
        values = rng.uniform(0.2, 1, shape)
        if complex_data:
            values = values + 0.2j * rng.normal(size=shape)
        tensors.append(qtn.Tensor(values, inds=left + right))
    tn = qtn.TensorNetwork(tensors)
    layers = tuple((tid,) for tid in tn.tensor_map)
    return tn, layers, seams


def _projectors(seams, complex_data):
    rng = np.random.default_rng(83)
    caps = {}
    operators = []
    for i, seam in enumerate(seams, 1):
        sides = []
        for _ in range(2):
            arrays = [rng.uniform(0.2, 1, size=(2, d)) for d in (2, 3)]
            if complex_data:
                arrays = [a + 0.3j * rng.normal(size=a.shape) for a in arrays]
            sides.append(arrays)
        left, right = sides
        caps[i] = PNESeamProjector(
            dict(zip(seam, left, strict=True)), dict(zip(seam, right, strict=True))
        )
        a, b = (
            np.stack(tuple(np.kron(x, y) for x, y in zip(*side, strict=True))) for side in sides
        )
        operators.append(a.T @ np.linalg.solve(b @ a.T, b))
    return caps, operators


def _explicit_expansion(tn, layers, seams, operators):
    terms = []
    for selected in product((True, False), repeat=len(seams)):
        work = tn.copy()
        run = longest = 0
        for i, (use_p, seam, p) in enumerate(zip(selected, seams, operators, strict=True), 1):
            fresh = tuple(f"split_{ix}" for ix in seam)
            work.tensor_map[layers[i][0]].reindex_(dict(zip(seam, fresh, strict=True)))
            operator = p if use_p else np.eye(6) - p
            work.add_tensor(qtn.Tensor(operator.reshape(2, 3, 2, 3), inds=seam + fresh))
            run = 0 if use_p else run + 1
            longest = max(longest, run)
        terms.append((longest, work.contract(optimize="greedy")))
    return [
        sum(value for run, value in terms if run < width) for width in range(1, len(layers) + 1)
    ]


@pytest.mark.parametrize("complex_data", [False, True])
def test_sliding_pne_matches_all_explicit_truncations(complex_data):
    tn, layers, seams = _layered_network(complex_data)
    caps, operators = _projectors(seams, complex_data)
    result = sliding_partitioned_expand(
        tn, layers, max_width=4, projectors=caps, sweep_orders=(tuple(reversed(tn.tensor_map)),)
    )
    assert result.exact
    assert [row.width for row in result.levels] == [1, 2, 3, 4]
    np.testing.assert_allclose(
        [row.estimate for row in result.levels],
        _explicit_expansion(tn, layers, seams, operators),
        rtol=2e-12,
    )
    np.testing.assert_allclose(result.estimate, tn.contract(optimize="greedy"), rtol=2e-13)
    assert result.levels[-1].contractions > result.levels[0].contractions


def test_sliding_pne_stops_at_peak_budget_with_completed_widths():
    tn, layers, _ = _layered_network()
    baseline = sliding_partitioned_expand(tn, layers, max_width=4)
    budget = baseline.levels[0].peak_entries
    assert budget < baseline.levels[-1].peak_entries
    limited = sliding_partitioned_expand(tn, layers, max_width=4, max_peak_entries=budget)
    assert not limited.exact
    assert limited.blocked_width == len(limited.levels) + 1
    assert limited.blocked_peak_entries > budget
    assert limited.levels == baseline.levels[: len(limited.levels)]
    merged = (layers[0] + layers[1], *layers[2:])
    with pytest.raises(CompressionBudgetError, match="max_peak_entries"):
        sliding_partitioned_expand(tn, merged, max_width=1, max_peak_entries=budget)


def test_sliding_pne_validates_geometry_and_projector_modes():
    tn, layers, seams = _layered_network()
    with pytest.raises(ValueError, match="partition"):
        sliding_partitioned_expand(tn, (*layers, layers[0]), max_width=1)
    with pytest.raises(ValueError, match="skips a layer"):
        sliding_partitioned_expand(tn, (layers[0], layers[2], layers[1], layers[3]), max_width=1)
    duplicate = {ix: np.ones((2, d)) for ix, d in zip(seams[0], (2, 3), strict=True)}
    with pytest.raises(ValueError, match="singular overlap"):
        sliding_partitioned_expand(
            tn, layers, max_width=1, projectors={1: PNESeamProjector(duplicate, duplicate)}
        )


def test_sliding_pne_strips_exponents_on_disconnected_and_zero_networks():
    tensors = [qtn.Tensor(np.array(1e100), inds=()) for _ in range(8)]
    tn = qtn.TensorNetwork(tensors)
    tn.exponent = 20
    layers = tuple((tid,) for tid in tn.tensor_map)
    result = sliding_partitioned_expand(tn, layers, max_width=2, strip_exponent=True)
    assert result.estimate == pytest.approx((1, 820))
    with pytest.raises(FloatingPointError, match="strip_exponent=True"):
        sliding_partitioned_expand(tn, layers, max_width=2)
    tn.tensor_map[layers[-1][0]].modify(data=np.array(0.0))
    assert sliding_partitioned_expand(tn, layers, max_width=2, strip_exponent=True).estimate == (
        0,
        0,
    )


def test_sliding_pne_scaled_slices_include_zero_terms():
    class SlicedGreedy(ctg.GreedyOptimizer):
        def search(self, inputs, output, size_dict, **kwargs):
            tree = super().search(inputs, output, size_dict, **kwargs)
            if size_dict:
                tree.remove_ind_(next(iter(size_dict)))
            return tree

    tn = qtn.TensorNetwork([
        qtn.Tensor(np.array([[0.0, 0.0], [2.0, 3.0]]), inds=("a", "b")),
        qtn.Tensor(np.array([[1.0, 1.0], [4.0, 5.0]]), inds=("a", "b")),
    ])
    layers = tuple((tid,) for tid in tn.tensor_map)
    result = sliding_partitioned_expand(tn, layers, max_width=2, optimize=SlicedGreedy())
    assert result.estimate == pytest.approx(23.0)
