"""Dense references for exact Ising circuit RDM targets."""

from functools import reduce

import numpy as np
import pytest
import quimb.tensor as qtn

from pepsy.operators import IsingLightCone

pytestmark = pytest.mark.mps


@pytest.mark.parametrize("x_angle,zz_angle", [(.37, -.23), (-.19, 0.)])
def test_ising_lightcone_matches_dense_mixed_state(x_angle, zz_angle):
    length = 6
    edges = ((0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (0, 5), (2, 5))
    patches = ((5, 0), (3,), (3, 0, 2), tuple(range(length)))
    plan = IsingLightCone(length, edges, patches, x_angle=x_angle, zz_angle=zz_angle)
    rng = np.random.default_rng(32)
    x = np.array([[0, 1], [1, 0]])
    rx = np.cos(x_angle) * np.eye(2) - 1j * np.sin(x_angle) * x
    rotations = reduce(np.kron, (rx,) * length)
    z = 1 - 2 * ((np.arange(2**length)[:, None] >> np.arange(length - 1, -1, -1)) & 1)
    phase = np.exp(-1j * zz_angle * sum(z[:, i] * z[:, j] for i, j in edges))
    step = rotations @ (phase[:, None] * rotations)
    for _ in range(2):
        sample = rng.normal(size=(2**length, 3)) + 1j * rng.normal(size=(2**length, 3))
        matrix = sample @ sample.conj().T
        state = qtn.MatrixProductOperator.from_dense(matrix, dims=[2] * length, cutoff=0.)
        state.exponent = .37
        result = plan(state)
        assert tuple(result) == patches
        exact = step @ matrix @ step.conj().T / np.trace(matrix)
        for patch in patches:
            rest = tuple(site for site in range(length) if site not in patch)
            order = patch + rest
            d, n = 2 ** len(patch), 2 ** len(rest)
            block = exact.reshape((2,) * (2 * length)).transpose(order + tuple(i + length for i in order))
            expected = np.trace(block.reshape(d, n, d, n), axis1=1, axis2=3)
            np.testing.assert_allclose(result[patch], expected, atol=3e-13, rtol=0.)


def test_ising_lightcone_reuses_paths_and_refreshes_mpo_intermediates():
    patches = ((0, 2), (2, 3))
    edges = ((0, 1), (1, 2), (2, 3), (3, 0))
    plan = IsingLightCone(4, edges, patches, x_angle=0., zz_angle=.27)
    zero, one = np.diag([1., 0.]), np.diag([0., 1.])
    source = qtn.MPO_product_operator([zero.copy() for _ in range(4)])
    first = plan(source)
    initial = plan.contraction_cache_info()
    assert initial.misses > 0

    source[0].data[...] = one
    updated = plan(source)
    cached = plan.contraction_cache_info()
    assert cached.misses == initial.misses
    assert cached.hits - initial.hits == len(patches)
    np.testing.assert_allclose(first[(0, 2)], np.kron(zero, zero), atol=1e-13)
    np.testing.assert_allclose(updated[(0, 2)], np.kron(one, zero), atol=1e-13)
    np.testing.assert_allclose(updated[(2, 3)], np.kron(zero, zero), atol=1e-13)

    larger = .5 * source + .5 * qtn.MPO_product_operator([one] * 4)
    result = plan(larger)
    changed_layout = plan.contraction_cache_info()
    assert changed_layout.misses > cached.misses
    np.testing.assert_allclose(result[(0, 2)], .5 * np.kron(one, zero) + .5 * np.kron(one, one), atol=1e-13)
    np.testing.assert_allclose(plan(source)[(0, 2)], updated[(0, 2)], atol=1e-13)
    assert plan.contraction_cache_info().misses == changed_layout.misses


def test_ising_lightcone_rejects_repeated_edges():
    with pytest.raises(ValueError, match="repeated Ising edge"):
        IsingLightCone(2, [(0, 1), (1, 0)], [(0,)], x_angle=.2, zz_angle=.3)
