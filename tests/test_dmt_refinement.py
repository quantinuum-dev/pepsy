"""Fixed-border objectives and independently contracted physical regions."""

from itertools import product

import numpy as np
import pytest

from _dmt_test_helpers import fixed_square_regions
from pepsy.operators import compress_mpo_dmt
from pepsy.operators._pauli_dmt import _PauliDMTWorkspace, _region_pattern, _split, _split_scaled
from pepsy.operators.pauli_mpo import _host_array
from pepsy.optimizers import MpoOptimizer, PauliDMT
from test_mpo_dmt_replay import dense, embed, marginal, mixture
from test_pauli_dmt import _density
from test_pauli_dmt_large import product_mixture


def split(m, lv, rv, cap, *, sweeps=None, variant='density'):
    l, r, report = _split_scaled(
        m, lv, rv, max_bond=cap, cutoff=0., variant=variant, absorb='right',
        bond=0, diagnostics=True, truncation='paper' if sweeps is None else 'optimized',
        max_refinement_sweeps=sweeps or 0,
    )
    a = _host_array(l @ r)
    target = _host_array(m)
    np.testing.assert_allclose(_host_array(lv).conj().T @ (a - target), 0., atol=2e-11)
    np.testing.assert_allclose((a - target) @ _host_array(rv), 0., atol=2e-11)
    assert l.shape[1] <= cap
    np.testing.assert_allclose(_host_array(l).conj().T@_host_array(l), np.eye(l.shape[1]), atol=2e-12)
    assert np.linalg.svd(a, compute_uv=False)[cap:].max(initial=0.) < 2e-11
    return a, report


def test_closed_form_beats_conservative_budget_and_handles_smaller_cap():
    m, v = np.diag([1., .3, .1]), np.eye(3)[:, :1]
    paper, _ = split(m, v, v, 2)
    best, report = split(m, v, v, 2, sweeps=0)
    np.testing.assert_allclose(best, np.diag([1., .3, 0.]), atol=1e-14)
    assert np.linalg.norm(best - m)**2 < np.linalg.norm(paper - m)**2 / 9
    assert report.truncation_method == 'schur'
    # The old p+q bound is conservative, not an infeasibility theorem.
    smaller, _ = split(m, v, v, 1, sweeps=0)
    np.testing.assert_allclose(smaller, np.diag([1., 0., 0.]), atol=1e-14)


def test_rotated_weak_pivot_preserves_both_borders_under_truncation():
    # A resolved small singular value mixes the two protected directions
    # during inversion. Both projections must survive the rank-three split.
    rng = np.random.default_rng(4)
    q = np.eye(6)[:, :2]
    u, v = (np.linalg.qr(rng.normal(size=(2, 2)))[0] for _ in range(2))
    m = 0.1 * rng.normal(size=(6, 6))
    m[:2, :2] = u @ np.diag([1.0, 1.e-6]) @ v.T
    m[2:, :2] *= 1.e-6

    result, report = split(m, q, q, 3, sweeps=0)
    assert report.protected_rank_cost == 2
    assert np.linalg.norm(result - m) > 1.e-3
    np.testing.assert_allclose(q.T @ (result - m), 0., atol=1.e-13)
    np.testing.assert_allclose((result - m) @ q, 0., atol=1.e-13)


def test_density_norm_guard_rejects_a_norm_growing_schur_completion(monkeypatch):
    from pepsy.operators import _dmt_relax, _pauli_dmt

    target = np.array([[.01, .2, 0.], [.2, .4, 0.], [0., 0., .01]])
    trace_direction = np.eye(3)[:, :1]
    options = dict(max_bond=1, cutoff=0., variant="density", absorb="right", bond=0,
                   diagnostics=True, truncation="optimized", monitor_trace=True)
    left, right, report = _split(target, trace_direction, trace_direction, **options)
    assert report.truncation_method == "schur"
    assert np.linalg.norm(left @ right) > 4

    with pytest.raises(FloatingPointError, match="Frobenius norm bound"):
        _split(target, trace_direction, trace_direction, density_norm_limit=1., **options)
    svd = _pauli_dmt._svd
    shapes = []

    def count(matrix, **kwargs):
        shapes.append(matrix.shape)
        return svd(matrix, **kwargs)

    monkeypatch.setattr(_pauli_dmt, "_svd", count)
    monkeypatch.setattr(_dmt_relax, "_svd", count)
    left, right, report = _split(target, trace_direction, trace_direction, density_norm_limit=1.,
                                 constraint_mode="relaxed", **options)
    result = left @ right
    assert report.constraints_relaxed and report.density_norm_fallback
    assert left.shape[1] == right.shape[0] == 1
    assert np.linalg.norm(result) <= 1
    assert result[0, 0] == pytest.approx(target[0, 0], abs=1e-14)
    # The retry reuses the exact support and slices its diagonal spectrum.
    assert shapes == [target.shape]


def test_post_qr_preservation_failure_retains_the_feasible_paper_seed(monkeypatch):
    from pepsy.operators import _dmt_refine

    real_refactor = _dmt_refine._refactor

    def failed_refactor(left, right, absorb):
        left, right, error = real_refactor(left, right, absorb)
        right = right.copy()
        right[0, 0] += .01
        return left, right, error

    monkeypatch.setattr(_dmt_refine, "_refactor", failed_refactor)
    m, v = np.diag([1., .3, .1]), np.eye(3)[:, :1]
    paper, _ = split(m, v, v, 2)
    candidate, report = split(m, v, v, 2, sweeps=0)
    np.testing.assert_allclose(candidate, paper, atol=2e-13)
    assert report.truncation_method == 'paper'


@pytest.mark.parametrize('variant', ['density', 'operator'])
def test_incompatible_border_has_a_rank_three_completion(variant):
    m = np.diag([1., 0., .2, .5, .3])
    m[1, 2], m[2, 1] = .7, .6
    v = np.eye(5)[:, :2]
    with pytest.raises(ValueError, match='protected budget'):
        split(m, v, v, 3, variant=variant)
    with pytest.raises(ValueError, match='protected budget of 3'):
        split(m, v, v, 2, sweeps=0, variant=variant)
    candidate, report = split(m, v, v, 3, sweeps=0, variant=variant)
    expected = m.copy()
    expected[3:, 3:] = 0.
    np.testing.assert_allclose(candidate, expected, atol=2e-13)
    assert report.truncation_method == 'schur'
    assert np.linalg.norm(candidate - m)**2 == pytest.approx(.34)


def fixed_border_oracle(m, p, q, cap):
    """Dense oracle using full orthogonal complements of the two off-diagonal pivots."""
    a, b, c, d = m[:p, :q], m[:p, q:], m[p:, :q], m[p:, q:]
    inv = np.linalg.pinv(a)
    b0, c0 = b - a @ inv @ b, c - c @ inv @ a
    uc, sc, _ = np.linalg.svd(c0)
    _, sb, vb = np.linalg.svd(b0)
    c_rank, b_rank = np.count_nonzero(sc > 1e-12), np.count_nonzero(sb > 1e-12)
    left, right = uc[:, c_rank:], vb[b_rank:].conj().T
    remainder = left.conj().T @ (d - c @ inv @ b) @ right
    u, s, vh = np.linalg.svd(remainder, full_matrices=False)
    retained = cap - np.linalg.matrix_rank(a) - c_rank - b_rank
    expected = m.copy()
    expected[p:, q:] -= left @ ((u[:, retained:] * s[retained:]) @ vh[retained:]) @ right.conj().T
    return expected


@pytest.mark.parametrize('p,q,compatible', [(2, 2, True), (2, 3, False), (2, 2, False)])
def test_complex_fixed_border_and_monotone_refinement(p, q, compatible):
    rng = np.random.default_rng(50 + q)
    m = rng.normal(size=(12, 12)) + 1j * rng.normal(size=(12, 12))
    m[0, 0] += 10
    if not compatible and p == q:
        m[:2, :2] = [[10., 0.], [0., 0.]]
    # Independent complex rotations exercise both covectors and right vectors.
    ul = np.linalg.qr(rng.normal(size=m.shape) + 1j*rng.normal(size=m.shape))[0]
    ur = np.linalg.qr(rng.normal(size=m.shape) + 1j*rng.normal(size=m.shape))[0]
    lv, rv = ul[:, :p], ur[:, :q]
    original = ul @ m @ ur.conj().T
    paper, _ = split(original, lv, rv, 7)
    seed, _ = split(original, lv, rv, 7, sweeps=0)
    best, report = split(original, lv, rv, 7, sweeps=8)
    assert np.linalg.norm(best-original) <= np.linalg.norm(seed-original) + 2e-12
    assert np.linalg.norm(seed-original) <= np.linalg.norm(paper-original) + 2e-12
    assert np.linalg.norm(best-original) < .95*np.linalg.norm(paper-original)
    assert report.truncation_method == 'schur'
    assert report.refinement_sweeps == 0
    expected = fixed_border_oracle(m, p, q, 7)
    np.testing.assert_allclose(seed, ul @ expected @ ur.conj().T, atol=2e-11)
    np.testing.assert_allclose(best, seed, atol=2e-11)


def test_rectangular_corner_with_and_without_off_diagonal_pivots():
    rng = np.random.default_rng(9)
    p = np.array([[2., 0., 0.], [0., 0., 0.]])
    b = np.vstack([rng.normal(size=6), np.zeros(6)])
    c = np.column_stack([rng.normal(size=7), np.zeros((7, 2))])
    m = np.block([[p, b], [c, rng.normal(size=(7, 6))]])
    lv, rv = np.eye(9)[:, :2], np.eye(9)[:, :3]
    _, report = split(m, lv, rv, 4, sweeps=0, variant='operator')
    assert report.truncation_method == 'schur'
    m[1, 4] = 1.
    # Incompatible border: a naive pseudoinverse would corrupt this entry.
    candidate, report = split(m, lv, rv, 6, sweeps=4, variant='operator')
    assert report.truncation_method == 'schur'
    np.testing.assert_allclose(candidate, fixed_border_oracle(m, 2, 3, 6), atol=2e-12)


def test_unresolved_corner_uses_safe_seed_and_zero_corner_can_share_rank():
    rng = np.random.default_rng(7)
    m = rng.normal(size=(8,8))
    m[:2,:2] = [[10.,0.], [0.,1e-12]]
    v = np.eye(8)[:, :2]
    _, report = split(m, v, v, 5, sweeps=2)
    assert 'schur' not in report.truncation_method
    # A zero corner with zero borders is compatible even for a traceless
    # operator. Its protected directions need not consume any actual rank.
    m = np.diag([0.,3.,2.])
    v = np.eye(3)[:, :1]
    a, report = split(m, v, v, 1, sweeps=0, variant='operator')
    np.testing.assert_allclose(a, np.diag([0.,3.,0.]), atol=1e-13)
    assert report.truncation_method == 'schur'


def test_unresolved_corner_distinguishes_rank_lower_bound_from_unsafe_completion():
    # A rank-two completion needs a free entry of order 1e9. Neither
    # the unstable inverse nor a guessed rank rejection is justified.
    m = np.diag([1., 1e-10, .3, .2, .1])
    m[1, 2], m[2, 1] = .6, .4
    v = np.eye(5)[:, :2]
    with pytest.raises(FloatingPointError, match="unresolved"):
        split(m, v, v, 2, sweeps=0)
    # Both independent protected rows must fit even without a pivot inverse.
    with pytest.raises(ValueError, match="protected budget of 2"):
        split(m, v, v, 1, sweeps=0)
    result, report = split(m, v, v, 3, sweeps=0)
    assert report.truncation_method == 'border-svd' and report.protected_rank_cost == 3
    np.testing.assert_allclose(result[2:, 2:], 0., atol=1e-13)


@pytest.mark.parametrize("backend", ["numpy", "torch", "jax"])
def test_border_svd_keeps_small_complex_pivot_below_user_cutoff(backend):
    rng = np.random.default_rng(29309)
    x, y = (np.linalg.qr(rng.normal(size=(9, 9)) + 1j*rng.normal(size=(9, 9)))[0] for _ in range(2))
    s = np.array([1., 1e-10, .33, .27, .15, .09, .05, .01, .001])
    m, lv, rv = (x*s) @ y.conj().T, x[:, :2], y[:, :2]
    if backend == "torch":
        torch = pytest.importorskip("torch")
        m, lv, rv = map(torch.as_tensor, (m, lv, rv))
    elif backend == "jax":
        jax = pytest.importorskip("jax")
        jax.config.update("jax_enable_x64", True)
        m, lv, rv = map(jax.numpy.asarray, (m, lv, rv))

    # One residual channel remains. The cutoff applies to the free block
    # only, even though the small protected singular value lies below it.
    left, right, report = _split_scaled(
        m, lv, rv, max_bond=3, cutoff=.1, variant="density", absorb="left", bond=0,
        diagnostics=True, truncation="optimized", max_refinement_sweeps=0, reserve_rank=1,
    )
    assert report.truncation_method == "border-svd" and report.protected_rank_cost == 2
    assert report.residual_rank_budget == 1
    assert left.dtype == right.dtype == m.dtype
    if backend != "numpy":
        assert left.device == right.device == m.device
    expected = (x[:, :3]*s[:3]) @ y[:, :3].conj().T
    np.testing.assert_allclose(_host_array(left @ right), expected, atol=2e-13, rtol=0.)


def test_cover_is_complete_minimal_and_deterministic():
    regions = [(0, 3, 4), (1, 3, 4), (0, 1, 3)]
    left, right = _region_pattern(regions, 2, 2, selection='min_cover')
    assert (left, right) == _region_pattern(reversed(regions), 2, 2, selection='min_cover')
    # Enumerate every observable on each region, including identity factors.
    for region in regions:
        for labels in product(range(2), repeat=len(region)):
            ls = tuple((s, p) for s, p in zip(region, labels) if s <= 2 and p)
            rs = tuple((s, p) for s, p in zip(region, labels) if s > 2 and p)
            assert ls in left or rs in right
    # For this binary example the graph is small enough for exhaustive cover.
    all_l, all_r, edges = set(), set(), set()
    for region in regions:
        for labels in product(range(2), repeat=len(region)):
            l = tuple((s,p) for s,p in zip(region,labels) if s <= 2 and p)
            r = tuple((s,p) for s,p in zip(region,labels) if s > 2 and p)
            if l and r:
                all_l.add(l); all_r.add(r); edges.add((l,r))
    vertices = [('l',s) for s in sorted(all_l)] + [('r',s) for s in sorted(all_r)]
    optimum = len(vertices)
    for bits in product([False, True], repeat=len(vertices)):
        chosen = {v for v, bit in zip(vertices, bits) if bit}
        if all(('l',l) in chosen or ('r',r) in chosen for l,r in edges):
            optimum = min(optimum, len(chosen))
    assert len(left) + len(right) - 2 == optimum


@pytest.mark.parametrize('n', [3, 6, 8])
def test_square_cover_never_uses_more_strings(n):
    regions = fixed_square_regions(n, n)
    old, new = [], []
    for bond in range(n*n-1):
        old.append(sum(map(len, _region_pattern(regions, bond))))
        new.append(sum(map(len, _region_pattern(regions, bond, selection='min_cover'))))
    assert all(a <= b for a,b in zip(new, old))
    assert sum(new) < sum(old)


@pytest.mark.parametrize('ordinary', [False, True])
def test_full_sweep_preserves_noncontiguous_2d_marginals(ordinary):
    rho = _density()
    regions = fixed_square_regions(3, 2)
    original = rho.to_mpo() if ordinary else rho
    before = dense(original) if ordinary else original.to_dense()
    options = dict(max_bond=20, regions=regions,
                   region_selection='min_cover', max_refinement_sweeps=3, return_report=True)
    out, report = compress_mpo_dmt(original, **options) if ordinary else original.compress_dmt(**options)
    after = dense(out) if ordinary else out.to_dense()
    assert np.linalg.norm(after-before) > 1e-7
    assert max(report.final_bond_dimensions) <= 20
    assert any(bond.truncation_method == 'schur' for bond in report.bond_reports)
    for region in regions:
        np.testing.assert_allclose(marginal(after, 6, region), marginal(before, 6, region), atol=2e-12)


def test_each_square_split_improves_same_target_and_preserves_regions():
    rho, _, _ = product_mixture(9, rank=40, strength=.5)
    regions = fixed_square_regions(3, 3)
    workspace = _PauliDMTWorkspace(rho, max_bond=30, regions=regions,
                                  truncation='optimized', region_selection='min_cover',
                                  max_refinement_sweeps=3)
    for bond in range(8):
        from pepsy.operators import PauliMPO
        target = PauliMPO.from_pauli_cores(workspace.cores).to_dense()
        paper = _PauliDMTWorkspace(
            PauliMPO.from_pauli_cores(workspace.cores), max_bond=30, regions=regions,
            region_selection='min_cover', truncation='paper',
        )
        paper.split_pair(bond)
        paper_matrix = PauliMPO.from_pauli_cores(paper.cores).to_dense()
        workspace.split_pair(bond)
        candidate = PauliMPO.from_pauli_cores(workspace.cores).to_dense()
        assert np.linalg.norm(candidate-target) <= np.linalg.norm(paper_matrix-target) + 2e-12
        for region in regions:
            np.testing.assert_allclose(marginal(candidate, 9, region), marginal(target, 9, region), atol=2e-12)


@pytest.mark.parametrize('backend,dtype', [('numpy','complex128'), ('torch','complex128'),
                                         ('jax','complex128'), ('numpy','complex64')])
def test_native_backend_preservation(backend, dtype):
    rng = np.random.default_rng(8)
    m = (rng.normal(size=(9,9)) + 1j*rng.normal(size=(9,9))).astype(dtype)
    m[:2, :2] = [[10., 0.], [0., 0.]]
    v = np.eye(9, dtype=dtype)[:, :2]
    if backend == 'torch':
        torch = pytest.importorskip('torch')
        m, v = torch.tensor(m), torch.tensor(v)
    elif backend == 'jax':
        jax = pytest.importorskip('jax')
        jax.config.update('jax_enable_x64', True)
        m, v = jax.numpy.asarray(m), jax.numpy.asarray(v)
    l, r, _ = _split_scaled(m, v, v, max_bond=6, cutoff=0., variant='density',
                            absorb='left', bond=0, diagnostics=True, truncation='optimized',
                            max_refinement_sweeps=2)
    assert l.dtype == m.dtype and r.dtype == m.dtype
    np.testing.assert_allclose(_host_array(r)@_host_array(r).conj().T,
                               np.eye(r.shape[0]), atol=2e-6 if dtype=='complex64' else 2e-12)
    if backend != 'numpy':
        assert l.device == m.device and r.device == m.device
    defect = _host_array(l@r-m)
    np.testing.assert_allclose(_host_array(v).conj().T@defect, 0., atol=2e-4 if dtype=='complex64' else 2e-11)


def test_optimizer_replay_and_persistent_pauli_driver():
    mpo, _, _ = mixture(6, rank=24)
    gate = np.diag(np.exp(1j*np.array([.1,.2,-.3,.1])))
    queue = [(gate,(2,3)), (gate,(1,4))]
    reference, checked = dense(mpo), []

    def check(candidate):
        nonlocal reference
        payload, where = queue[len(checked)]
        full = embed(payload, where, 6)
        target = full @ reference @ full.conj().T
        reference = dense(candidate)
        for i in range(4):
            sites = tuple(range(i,i+3))
            np.testing.assert_allclose(marginal(reference,6,sites), marginal(target,6,sites), atol=2e-12)
        checked.append(1)
        return True

    opt = MpoOptimizer(mpo, queue, chi=20, mode='dmt', contraction_opt='greedy')
    with pytest.warns(RuntimeWarning, match='finite_check'):
        opt.run(dmt_truncation='optimized', dmt_region_selection='min_cover',
                dmt_max_refinement_sweeps=2, dmt_diagnostics=True, fidelity_samples=0,
                finite_check=check)
    assert len(checked) == 2
    assert opt.p.max_bond() <= 20
    _, report = opt.compress_dmt(truncation='optimized', region_selection='min_cover', return_report=True)
    assert report.max_constraint_error < 1e-12
    pauli = _density()
    target = pauli.apply_gate(gate, (2,3), mode='conjugate')
    driver = PauliDMT(pauli, max_bond=12, truncation='optimized', max_refinement_sweeps=2)
    driver.apply_gate(gate, (2,3))
    for i in range(4):
        sites = tuple(range(i,i+3))
        np.testing.assert_allclose(driver.state.partial_trace(sites, keep=True).to_dense(),
                                   target.partial_trace(sites, keep=True).to_dense(), atol=2e-12)


def test_mapped_mpo_replay_shares_cache_with_an_explicit_optimized_seed():
    mpo, _, _ = mixture(6, rank=24)
    regions = fixed_square_regions(3, 2, kind='triples')
    gate = np.diag(np.exp(1j * np.array([.1, .2, -.3, .1])))
    opt = MpoOptimizer(mpo, [(gate, (2, 3))], chi=20, mode='dmt', contraction_opt='greedy')
    opt.compress_dmt(
        regions=regions, truncation='optimized', cutoff=0., check_regions=False,
        max_refinement_sweeps=0, return_report=True,
    )
    result = opt.run(dmt_regions=regions, dmt_diagnostics=True, cutoff=0.)
    report, = opt.get_dmt_reports()
    assert len(report.bond_reports) == 1
    assert opt._dmt_canonical_cache.workspace.truncation == 'optimized'
    assert result.max_bond() <= 20


def test_torch_refined_protected_observable_gradient():
    torch = pytest.importorskip('torch')
    from pepsy.backends import TorchLinalgConfig

    rng = np.random.default_rng(2)
    matrix = rng.normal(size=(10,10)) + 1j*rng.normal(size=(10,10))
    matrix[:2,:2] = [[10.,0.], [0.,0.]]
    m = torch.tensor(matrix, dtype=torch.complex128, requires_grad=True)
    v = torch.eye(10, dtype=torch.complex128)[:, :2]
    with TorchLinalgConfig(stabilized=True).activated():
        l, r, _ = _split_scaled(m, v, v, max_bond=6, cutoff=0., variant='density',
                                absorb='right', bond=0, diagnostics=True,
                                truncation='optimized', max_refinement_sweeps=2)
        (l@r)[0].real.sum().backward()
    expected = np.zeros((10,10), dtype=complex)
    expected[0] = 1.
    np.testing.assert_allclose(m.grad.detach().numpy(), expected, atol=2e-9)


def test_torch_als_stays_native(monkeypatch):
    torch = pytest.importorskip('torch')
    from pepsy.backends import TorchLinalgConfig, linalg_torch

    generator = torch.Generator().manual_seed(2)
    m = torch.randn((10, 10), dtype=torch.complex128, generator=generator)
    m[:2, :2] = torch.diag(torch.tensor([10., 2.], dtype=m.dtype))
    v = torch.eye(10, dtype=m.dtype)[:, :2]

    def reject_fallback(*args, **kwargs):
        pytest.fail('Torch ALS left the native backend')

    as_tensor = torch.as_tensor

    def native_as_tensor(value, *args, **kwargs):
        if isinstance(value, np.ndarray):
            reject_fallback()
        return as_tensor(value, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, 'numpy', reject_fallback)
    monkeypatch.setattr(torch, 'from_numpy', reject_fallback)
    monkeypatch.setattr(torch, 'as_tensor', native_as_tensor)
    monkeypatch.setattr(linalg_torch, '_scipy_svd', reject_fallback)
    policy = TorchLinalgConfig(svd_fallback='none', quimb_split_drivers=True, qr_rank_policy='native')
    with policy.activated():
        l, r, report = _split_scaled(
            m, v, v, max_bond=6, cutoff=.8, cutoff_mode='rel', variant='density',
            absorb='right', bond=0, diagnostics=True, truncation='optimized', max_refinement_sweeps=2,
        )
    assert report.refinement_sweeps > 0
    assert l.shape[1] <= 6
    assert l.device == r.device == m.device
    assert l.dtype == r.dtype == m.dtype
    defect = l @ r - m
    torch.testing.assert_close(v.mH @ defect, torch.zeros_like(m[:2]), atol=2e-12, rtol=0)
    torch.testing.assert_close(defect @ v, torch.zeros_like(m[:, :2]), atol=2e-12, rtol=0)


def test_torch_pinv_failure_keeps_the_validated_refinement_seed(monkeypatch):
    torch = pytest.importorskip('torch')
    from pepsy.operators import _dmt_refine

    rng = torch.Generator().manual_seed(2)
    matrix = torch.randn((10, 10), dtype=torch.complex128, generator=rng)
    matrix[:2, :2] = torch.diag(torch.tensor([10., 2.], dtype=matrix.dtype))
    basis = torch.eye(10, dtype=matrix.dtype)[:, :2]
    options = dict(max_bond=6, cutoff=.8, cutoff_mode='rel', variant='density',
                   absorb='right', bond=0, diagnostics=True, truncation='optimized')
    seed_l, seed_r, _ = _split_scaled(matrix, basis, basis, max_refinement_sweeps=0, **options)
    dispatch = _dmt_refine.ar.do

    def fail_pinv(operation, *args, **kwargs):
        if operation == "linalg.pinv":
            raise torch.linalg.LinAlgError("Injected native pseudoinverse convergence failure")
        return dispatch(operation, *args, **kwargs)

    monkeypatch.setattr(_dmt_refine.ar, "do", fail_pinv)
    with pytest.warns(RuntimeWarning, match="Keeping the best accepted split"):
        left, right, report = _split_scaled(matrix, basis, basis, max_refinement_sweeps=2, **options)
    torch.testing.assert_close(left @ right, seed_l @ seed_r, atol=2e-12, rtol=0)
    assert report.refinement_sweeps == 0


@pytest.mark.parametrize('options', [{'truncation':'wrong'}, {'max_refinement_sweeps':-1},
                                    {'max_refinement_sweeps':True}, {'region_selection':'wrong'}])
def test_options_fail_transactionally(options):
    rho = _density()
    before = rho.to_dense()
    with pytest.raises(ValueError):
        rho.compress_dmt(max_bond=12, inplace=True, **options)
    np.testing.assert_array_equal(rho.to_dense(), before)
