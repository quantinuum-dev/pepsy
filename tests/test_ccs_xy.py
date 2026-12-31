"""Check the response against a spin Hamiltonian without Majorana or MPS algebra."""

from functools import reduce

import numpy as np
import pytest
from scipy.linalg import expm

from pepsy.optimizers import XYResponseResult, xy_response


def test_six_site_ground_state_and_both_response_branches():
    n = 6
    x, y, z = np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])

    def local(gate, i):
        return reduce(np.kron, (gate if j == i else np.eye(2) for j in range(n)))

    zz = [local(z, i) for i in range(n)]
    bonds = [
        local(x, i) @ local(x, i + 1) + 0.5 * local(y, i) @ local(y, i + 1) for i in range(n - 1)
    ]
    field, even, odd = 0.6 * sum(zz), sum(bonds[1::2]), sum(bonds[::2])
    _, vecs = np.linalg.eigh(field + even + odd)
    f, e, o = [expm(-0.025j * h) for h in (field, even, 2 * odd)]
    step = f @ e @ o @ e @ f
    result = xy_response(n, probes=range(n), steps=6, chi=8, tail=0)
    for branch, key in enumerate(("unperturbed", "perturbed")):
        state = expm(-branch * 0.25j * np.pi * zz[3]) @ vecs[:, 0]
        trajectory = []
        for _ in range(7):
            trajectory.append([np.vdot(state, op @ state).real for op in zz])
            state = step @ state
        np.testing.assert_allclose(result[key], trajectory, atol=1e-12, rtol=0)
        np.testing.assert_allclose(result["exact_branches"][branch], trajectory, atol=1e-12, rtol=0)


def test_core_cut_policy_and_validation():
    full = xy_response(10, chi=2, core=(0, 10), steps=4, tail=1e-12, preparation_rank=32)
    uniform = xy_response(10, chi=2, core=(0, 0), steps=4)
    assert uniform["peak_bond"] == 2 < full["peak_bond"]
    assert max(full["max_error"]) < 1e-5 < max(uniform["max_error"])
    for options in ({"chi": 0}, {"tail": np.nan}, {"core": (0, 11)}, {"probes": (1, 1)}):
        with pytest.raises(ValueError):
            xy_response(10, **options)


def test_zero_time_keeps_probe_order_and_reports_undefined_relative_error():
    out = xy_response(6, steps=0, probes=iter([5, 0]))
    assert out.keys() == XYResponseResult.__required_keys__
    assert out["probes"] == (5, 0)
    assert out["time"].tolist() == [0.0]
    assert out["response"].shape == (1, 2)
    assert out["exact_branches"].shape == (2, 1, 2)
    assert np.isnan(out["relative_rms"]).all()
    with pytest.raises(ValueError, match="core"):
        xy_response(6, core=(0, 1, 3))
