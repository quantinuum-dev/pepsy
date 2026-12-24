"""Check the factorized PNE, the blocked models and the Gram variational rule."""

import numpy as np
import pytest
import quimb.tensor as qtn
from bp_basis import solve
from evenbly import Figure13, _blocked_tensor, _bulk_message, blocked_grid, gram_concentration, random_template

from pepsy.boundary import PatchContract
from pepsy.boundary._frontier_basis import rotated_arrays
from pepsy.bp import partitioned_expand


def test_seven_terms_against_public_pne_and_full_residue():
    grid = random_template((5, 4), 3)
    rng = np.random.default_rng(301)
    for t in grid.tensors:
        t.modify(data=rng.uniform(-.1, 1.2, t.shape))
    bp = solve(grid)
    benchmark = Figure13(grid)
    assert len(set(benchmark.cuts)) == 7
    approx = partitioned_expand(grid, benchmark.cuts, norm="1norm", messages=bp.messages,
                                run_bp=False, optimize="greedy")
    full = partitioned_expand(grid, benchmark.cuts, norm="1norm", messages=bp.messages,
                              run_bp=False, include_residue=True, optimize="greedy")
    z = benchmark.exact(grid)
    values = np.array(list(benchmark.terms(grid, bp.messages)))
    # Public term values share an overall BP scale. Compare the contributions
    # relative to the total before checking the restored absolute estimate.
    terms = np.array(list(approx.term_values.values()))
    np.testing.assert_allclose(values/z, terms/terms.sum() * approx.estimate/z, atol=1.e-14, rtol=1.e-11)
    assert sum(values) == pytest.approx(approx.estimate, rel=1.e-12)
    assert z == pytest.approx(full.estimate, rel=1.e-12)
    assert z == pytest.approx(grid.contract(all, optimize="greedy"), rel=1.e-12)


def test_truncated_slabs_against_explicit_reconstruction():
    d = 3
    tn = random_template((5, 4), d)
    rng = np.random.default_rng(28)
    for t in tn.tensors:
        t.modify(data=rng.normal(size=t.shape))
    operands = [tn[2, j] for j in range(4)]
    for row, outside in ((1, 0), (3, 4)):
        slab = qtn.TensorNetwork([tn[i, j] for i in (row, outside) for j in range(4)])
        ix = tuple(tn.bond((row, j), (2, j)) for j in range(4))
        data = slab.contract(all, output_inds=ix, optimize="greedy").data
        u, s, vh = np.linalg.svd(data.reshape(d*d, d*d))
        matrix = (u[:, :d]*s[:d]) @ vh[:d]
        operands.append(qtn.Tensor(matrix.reshape((d,)*4), inds=ix))
    expected = qtn.TensorNetwork(operands).contract(all, optimize="greedy")
    assert Figure13(tn).svd(tn) == pytest.approx(expected, rel=1.e-12)


@pytest.mark.parametrize("family", ["ising", "aklt"])
def test_blocked_environment_is_fixed_on_every_face(family):
    data = _blocked_tensor(family)
    m = _bulk_message(data, family)
    for axis in range(4):
        y = np.einsum("abcd,b,c,d->a", np.moveaxis(data, axis, 0), m, m, m)
        np.testing.assert_allclose(y/np.linalg.norm(y), m, atol=1.e-12)
    tn = blocked_grid(random_template((5, 4), 16), family)
    for t in tn.tensors:
        for axis in range(t.ndim):
            y = np.moveaxis(t.data, axis, 0)
            for _ in range(t.ndim - 1):
                y = y @ m
            np.testing.assert_allclose(y/np.linalg.norm(y), m, atol=1.e-12)


@pytest.mark.parametrize("complex_data", [False, True])
def test_gram_orders_joint_local_energy_and_preserves_scalar(complex_data):
    t = random_template((2, 2), 4)
    rng = np.random.default_rng(17)
    for site in t.tensors:
        x = rng.random(site.shape)
        if complex_data:
            x = x + 1j * rng.random(site.shape)
        site.modify(data=x)
    caps = solve(t).messages
    original, _ = rotated_arrays(t, "bp", caps, {})
    rotated, _ = rotated_arrays(t, "gram", caps, {})
    fractions = []
    for ix, pair in t.ind_map.items():
        def gram(arrays):
            rows = []
            for tid in pair:
                x = arrays[tid]
                axis = t.tensor_map[tid].inds.index(ix)
                rows.append(np.moveaxis(x, axis, 0)[1:].reshape(3, -1) / x.flat[0])
            a, b = rows
            return a.conj() @ a.T + b @ b.conj().T

        # Other incident rotations are unitary and do not change this Gram.
        eigs = np.linalg.eigvalsh(gram(original))[::-1]
        fractions.append(eigs.cumsum()/eigs.sum())
        np.testing.assert_allclose(gram(rotated), np.diag(eigs), atol=1.e-12)
    np.testing.assert_allclose(gram_concentration(t, caps), np.mean(fractions, axis=0), atol=1.e-12)
    p = PatchContract([(tid,) for tid in t.tensor_map], boundary="frontier",
                      frontier_options=dict(max_states=16, basis="gram"))
    assert p.contract(t, messages=caps) == pytest.approx(t.contract(all, optimize="greedy"), rel=1.e-11)
