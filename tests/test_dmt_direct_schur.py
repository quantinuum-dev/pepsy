"""Certified single-SVD completion in canonical density coordinates."""

import numpy as np
import pytest

from pepsy.operators import PauliMPO, _dmt_refine, _pauli_dmt as kernel, compress_mpo_dmt
from pepsy.operators.pauli_mpo import _host_array
from test_dmt_refinement import fixed_border_oracle


def _solve(m, lv, rv, **overrides):
    options = dict(max_bond=7, cutoff=1e-12, variant="density", absorb="right", bond=1,
                   diagnostics=True, truncation="optimized", max_refinement_sweeps=0)
    return kernel._split_scaled(m, lv, rv, **{**options, **overrides})


@pytest.fixture
def svds(monkeypatch):
    shapes = []
    split = kernel.array_split

    def record(x, **kwargs):
        if kwargs["method"] == "svd":
            shapes.append(tuple(x.shape))
        return split(x, **kwargs)

    monkeypatch.setattr(kernel, "array_split", record)
    return shapes


@pytest.mark.parametrize("backend", ["numpy", "torch"])
@pytest.mark.parametrize("p,q,absorb", [(1, 3, "left"), (3, 1, "right"), (2, 2, "left")])
@pytest.mark.parametrize("complex_data", [False, True])
def test_one_large_svd_matches_independent_completion(svds, backend, p, q, absorb, complex_data):
    rng = np.random.default_rng(51)
    m = rng.normal(size=(12, 12))
    if complex_data:
        m = m + 1j * rng.normal(size=m.shape)
    m[0, 0] += 10
    eye = np.eye(len(m), dtype=m.dtype)
    args = m, eye[:, :p], eye[:, :q]
    if backend == "torch":
        torch = pytest.importorskip("torch")
        args = tuple(torch.from_numpy(x) for x in args)
    l, r, report = _solve(*args, absorb=absorb, reserve_rank=2)
    assert svds.count(m.shape) == 1
    assert report.truncation_method == "schur" and report.refinement_sweeps == 0
    assert report.protected_rank_cost == max(p, q)
    assert report.residual_rank_budget == 7 - max(p, q)
    expected = fixed_border_oracle(m, p, q, 7)
    np.testing.assert_allclose(_host_array(l @ r), expected, atol=2e-12, rtol=0)
    assert report.discarded_weight == pytest.approx(np.linalg.norm(m - expected), abs=2e-12)
    assert report.constraint_error < 2e-12
    iso = _host_array(l) if absorb == "right" else _host_array(r).conj().T
    np.testing.assert_allclose(iso.conj().T @ iso, np.eye(7), atol=2e-13)


@pytest.mark.parametrize("case", ["cutoff", "tie", "small-pivot", "reserve", "float32", "basis", "norm",
                                  "absolute", "operator", "rectangular", "refinement"])
def test_uncertified_cuts_reuse_established_solver(monkeypatch, case):
    opts = {}
    m = np.diag([1., .8, .7, .6, .5, .4, .3, .2, .1])
    if case == "cutoff":
        opts["cutoff"] = .8
    elif case == "tie":
        m[7, 7] = m[6, 6]
    elif case == "small-pivot":
        m[1, 1] = 1e-10
    elif case == "reserve":
        opts["reserve_rank"] = 4
    elif case == "norm":
        opts["norm_limit"] = 1.7
    elif case == "float32":
        m = m.astype(np.float32)
    elif case == "absolute":
        opts["cutoff_mode"] = "abs"
    elif case == "operator":
        opts["variant"] = "operator"
    elif case == "rectangular":
        m = m[:, :-1]
    elif case == "refinement":
        # This threshold actually frees channels for alternating refinement.
        opts.update(cutoff=.8, max_refinement_sweeps=2)
    lv, rv = (np.eye(size, dtype=m.dtype)[:, :2] for size in m.shape)
    if case == "basis":
        lv[:, 1] *= 2 * len(m) * np.finfo(float).eps
    calls = []
    factors = kernel._schmidt_factors

    def record(matrix):
        calls.append(matrix.shape)
        return factors(matrix)

    monkeypatch.setattr(kernel, "_schmidt_factors", record)
    l, r, report = _solve(m, lv, rv, **opts)
    assert calls == [m.shape]
    if case == "refinement":
        assert report.refinement_sweeps > 0
    monkeypatch.setattr(kernel, "_try_direct_schur", lambda *a, **kw: None)
    a, b, reference = _solve(m, lv, rv, **opts)
    assert reference == report
    np.testing.assert_allclose(l @ r, a @ b, atol=1e-14)


@pytest.mark.parametrize("case", ["basis", "row", "column", "boundary"])
def test_sensitive_subspaces_keep_the_schmidt_solution(monkeypatch, case):
    # A tiny but nonzero direction can decide which order-one component
    # survives. Equal trace and Frobenius errors alone cannot detect that.
    rng = np.random.default_rng(41)
    u, v = (np.linalg.qr(rng.normal(size=(12, 12)))[0] for _ in range(2))
    m = np.diag([1., .97, .95, .85, .75, .65, .55, .45, .35, .25, .15, .05])
    lv, rv = u[:, :1], v[:, :1]
    delta = 1e-12
    if case == "basis":
        lv = np.column_stack((u[:, 0], u[:, 0] + delta * u[:, 7]))
    elif case == "boundary":
        m[5, 5] = m[4, 4] - delta
    else:
        m[0, 5] = .3
        m[1] = .5 * m[0]
        m[1, 7] = delta
        lv = u[:, :2]
        if case == "column":
            m, u, v, lv, rv = m.T, v, u, rv, lv
    target = u @ m @ v.T
    opts = dict(max_bond=5, max_refinement_sweeps=8)
    l, r, report = _solve(target, lv, rv, **opts)
    monkeypatch.setattr(kernel, "_try_direct_schur", lambda *a, **kw: None)
    x, y, reference = _solve(target, lv, rv, **opts)
    np.testing.assert_allclose(l @ r, x @ y, atol=2e-13, rtol=0)
    assert report.protected_rank_cost == reference.protected_rank_cost
    assert report.constraint_error < 2e-13


@pytest.mark.parametrize("failure", ["free", "trace", "convergence"])
def test_retry_after_failed_direct_factorization(monkeypatch, failure):
    refactor = _dmt_refine._refactor
    calls = []

    def perturb(left, right, absorb):
        calls.append(1)
        if len(calls) == 1 and failure == "convergence":
            raise np.linalg.LinAlgError("failed to converge")
        left, right, error = refactor(left, right, absorb)
        if len(calls) == 1:
            right = right.copy()
            if failure == "free":
                # Every protected observable still passes.
                right[-1, -1] += .1
            else:
                # Normwise roundoff, but large relative to the trace.
                right[0, 0] += 1e-14
        return left, right, error

    monkeypatch.setattr(_dmt_refine, "_refactor", perturb)
    m = np.diag(np.arange(10., 0., -1))
    if failure == "trace":
        m[0, 0] = 1e-5
    v = np.eye(10)[:, :1]
    l, r, _ = _solve(m, v, v)
    assert len(calls) == 2
    np.testing.assert_allclose(l @ r, np.diag([m[0, 0], 9, 8, 7, 6, 5, 4, 0, 0, 0]), atol=1e-13)


def test_trainable_torch_uses_existing_decompositions(svds):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    m = torch.tensor(rng.normal(size=(10, 10)), requires_grad=True)
    v = torch.eye(10, dtype=m.dtype)[:, :1]
    l, r, _ = _solve(m, v, v)
    assert svds.count(m.shape) == 3
    (l @ r).square().sum().backward()
    assert torch.isfinite(m.grad).all()


def test_ordinary_and_pauli_density_match_schmidt_reference(svds, monkeypatch):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(16, 16)) + 1j * rng.normal(size=(16, 16))
    rho = x @ x.conj().T
    state = PauliMPO.from_dense(rho / np.trace(rho)).compress_pauli(cutoff=0.)
    opts = dict(max_bond=10, truncation="optimized", max_refinement_sweeps=0, cutoff=0.)
    pauli = state.compress_dmt(**opts)
    ordinary = compress_mpo_dmt(state.to_mpo(), **opts)
    assert svds.count((16, 16)) == 2
    monkeypatch.setattr(kernel, "_try_direct_schur", lambda *a, **kw: None)
    reference = state.compress_dmt(**opts).to_dense()
    assert svds.count((16, 16)) == 5
    for result in (pauli, ordinary):
        np.testing.assert_allclose(result.to_dense(), reference, atol=2e-13, rtol=0)


@pytest.mark.parametrize("ordinary", [False, True])
def test_explicit_regions_use_direct_completion_by_default(svds, monkeypatch, ordinary):
    rng = np.random.default_rng(72)
    x = rng.normal(size=(16, 16)) + 1j * rng.normal(size=(16, 16))
    rho = x @ x.conj().T
    state = PauliMPO.from_dense(rho / np.trace(rho)).compress_pauli(cutoff=0.)
    mpo = state.to_mpo()

    def compress():
        opts = dict(max_bond=10, regions=[(0, 1, 2), (1, 2, 3)], return_report=True)
        if ordinary:
            return compress_mpo_dmt(mpo, **opts)
        return state.compress_dmt(**opts)

    # Leave truncation, cutoff and the refinement limit at the public defaults.
    actual, report = compress()
    assert svds.count((16, 16)) == 1
    middle, = (r for r in report.bond_reports if r.bond == 1)
    assert middle.truncation_method == "schur" and middle.refinement_sweeps == 0
    monkeypatch.setattr(kernel, "_try_direct_schur", lambda *a, **kw: None)
    reference, _ = compress()
    np.testing.assert_allclose(actual.to_dense(), reference.to_dense(), atol=2e-13, rtol=0)
