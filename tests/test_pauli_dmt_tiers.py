"""Physical monitoring, tier selection and repeated lattice planning."""

from itertools import combinations, product

import numpy as np
import pytest
from scipy.linalg import expm

from pepsy.operators import PauliDMTSample, PauliDMTSummary, PauliMPO, square_lattice_dmt_regions
from pepsy.operators import _pauli_dmt as kernel
from pepsy.optimizers import PauliDMT
from test_pauli_dmt import _density
from test_pauli_dmt_lattice import dense_marginal


def _groups():
    return tuple(square_lattice_dmt_regions(2, 3, region_size=k) for k in (2, 3, 4))


def _setup(alpha, backend="numpy"):
    rho = _density()
    cores = [a * np.array([1., alpha, alpha, alpha]) for a in rho.to_pauli_cores()]
    if backend == "torch":
        torch = pytest.importorskip("torch")
        cores = [torch.as_tensor(x.real.copy()) for x in cores]
    gate = expm(-.3j * np.fliplr(np.eye(4)))
    u = np.kron(np.kron(np.eye(4), gate), np.eye(4))
    return PauliMPO.from_pauli_cores(cores), gate, u @ rho.to_dense() @ u.conj().T


@pytest.mark.parametrize("alpha", [1., .375])
@pytest.mark.parametrize("cap,level", [(10, 0), (14, 1), (24, 2)])
def test_strongest_fitting_tier_protects_dense_marginals(alpha, cap, level):
    groups = _groups()
    state, gate, target = _setup(alpha)
    options = dict(max_bond=cap, region_selection="min_cover", check_regions=True,
                   diagnostics=True, track_overlap=True, pauli_weight=alpha)
    run = PauliDMT(state, regions=groups[0], region_tiers=groups[1:], rdm_check_every=1,
                   diagnostic_regions=sum(groups, ()), **options)
    bond = run.apply_gate(gate, (2, 3))
    assert bond.protection_tier == level and not bond.constraints_relaxed
    assert len(run.report.bond_reports) == 1
    assert bond.hs_error_sum == bond.global_hs_error
    assert run.report.pauli_weight == alpha
    sample, = run.report.rdm_samples
    assert isinstance(sample, PauliDMTSample) and sample is bond.rdm_sample
    assert sample.gate == 1 and sample.pauli_weight == alpha
    actual = run.physical_state.to_dense()
    assert np.linalg.norm(actual-target) > 1e-5
    assert sample.trace == pytest.approx(np.trace(actual), abs=1e-12)
    assert sample.purity == pytest.approx(np.trace(actual @ actual), abs=1e-12)
    for r, error, eig in zip(sample.regions, sample.rdm_errors, sample.min_eigenvalues, strict=True):
        a, b = (dense_marginal(m, 6, r) for m in (target, actual))
        assert eig == pytest.approx(np.linalg.eigvalsh(b)[0], abs=1e-12)
        assert error == pytest.approx(np.linalg.norm(a-b), abs=1e-12)
        if len(r) <= level + 2:
            assert error < 1e-12
    if level < 2:
        assert sample.max_rdm_error > 1e-5
    # Rejected attempts must not consume bond rank, diagnostics or state.
    direct = PauliDMT(state, regions=groups[level], **options)
    plain = direct.apply_gate(gate, (2, 3))
    assert plain.protection_tier is None and plain.rdm_sample is None
    np.testing.assert_allclose(direct.state.to_dense(), run.state.to_dense(), atol=1e-13)
    assert plain.hs_overlap_product == pytest.approx(bond.hs_overlap_product)


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_weighted_gates_and_physical_observables(backend):
    state, gate, target = _setup(.375, backend)
    pairs, triples, fours = _groups()
    op = PauliMPO.from_terms(6, [(.7, "YZXIYY"), (.12, "IXXYYI"), (.9, "YXXYZZ"), (.4, "YIYXIX")])
    run = PauliDMT(state, max_bond=14, regions=pairs, region_tiers=(triples, fours),
                   region_selection="min_cover", protected_observables=[op],
                   pauli_weight=.375, rdm_check_every=1, diagnostic_regions=fours)
    bond = run.apply_gate(gate, (2, 3))
    physical = np.asarray(run.physical_state.to_dense())
    assert np.linalg.norm(physical-target) > 1e-5
    np.testing.assert_allclose(np.trace(physical @ op.to_dense()), np.trace(target @ op.to_dense()), atol=2e-13)
    assert bond.rdm_sample.purity == pytest.approx(np.linalg.norm(physical)**2, abs=1e-12)
    assert bond.rdm_sample.min_eigenvalue == pytest.approx(
        min(np.linalg.eigvalsh(dense_marginal(physical, 6, r))[0] for r in fours), abs=1e-12)


def test_interval_sampling_counts_successful_gates_and_keeps_full_target():
    state, gate, _ = _setup(.375)
    pairs, triples, fours = _groups()
    run = PauliDMT(state, max_bond=14, regions=pairs, region_tiers=(triples, fours),
                   pauli_weight=.375, rdm_check_every=2, diagnostic_regions=fours,
                   region_selection="min_cover", check_regions=True)
    ident = np.eye(4, dtype=state.to_pauli_cores()[0].dtype)[None, None]
    first = run.apply_transfer_mpo(0, [ident])
    assert not first.rdm_samples
    assert (first.summary.gates, first.summary.splits, first.summary.samples) == (1, 0, 0)
    with pytest.raises(ValueError, match="nonzero trace"):
        run.apply_transfer_mpo(0, [ident * 0])
    assert run.summary == first.summary
    before = run.physical_state.to_dense()
    second = run.apply_transfer_mpo(1, [ident]*4)
    assert len(second.bond_reports) == 3
    assert all(b.rdm_sample is None for b in second.bond_reports)
    sample, = second.rdm_samples
    assert sample.gate == 2 and second.global_hs_error is None
    after = run.physical_state.to_dense()
    errors = [np.linalg.norm(dense_marginal(before-after, 6, r)) for r in sample.regions]
    np.testing.assert_allclose(sample.rdm_errors, errors, atol=1e-12)
    assert sample.max_rdm_error > 1e-6
    assert first.summary.samples == 0
    assert (second.summary.gates, second.summary.splits, second.summary.samples) == (2, 3, 1)
    assert second.summary.max_rdm_error == sample.max_rdm_error
    assert second.summary.max_rdm_error_region == sample.regions[sample.rdm_errors.index(sample.max_rdm_error)]
    assert second.summary.tier_rejections == sum(len(b.tier_rejections) for b in second.bond_reports)
    run.sync_canonicalization(0)
    assert run.report.rdm_samples == (sample,)
    assert run.summary == second.summary
    assert run.apply_gate(gate, (2, 3)).rdm_sample is None
    assert run.apply_transfer_mpo(0, [ident]).rdm_samples[0].gate == 4


def test_sampling_uses_trace_one_units_and_reports_nonpositive_data():
    rho = PauliMPO.from_terms(2, [(1., "II"), (1.1, "XI")])
    run = PauliDMT(rho, max_bond=4, rdm_check_every=1, diagnostic_regions=[(0,)])
    sample = run.apply_gate(np.eye(4), (0, 1)).rdm_sample
    assert sample.trace == pytest.approx(4.)
    assert sample.purity == pytest.approx((1 + 1.1**2)/4)
    assert sample.min_eigenvalue == pytest.approx(-.05)
    assert sample.max_rdm_error < 1e-13
    summary = run.summary
    assert isinstance(summary, PauliDMTSummary) and run.report.summary is summary
    assert summary.initial_trace == pytest.approx(4.)
    assert summary.negative_samples == 1 and summary.excess_purity_samples == 0
    assert summary.first_negative_gate == summary.first_positivity_loss_gate == 1
    assert summary.positivity_loss_samples == 1 and "positivity_loss=1/1" in str(summary)
    assert summary.first_negative_region == summary.min_eigenvalue_region == (0,)
    assert summary.min_eigenvalue == sample.min_eigenvalue
    assert summary.preservation_failures == 0 and summary.max_split_hs_error is None
    run.apply_gate(np.eye(4), (0, 1))
    assert run.summary.negative_samples == 2 and summary.negative_samples == 1
    # A reporting threshold cannot change the evolved tensors.
    other = PauliDMT(rho, max_bond=4, rdm_check_every=1, diagnostic_regions=[(0,)], positivity_tol=.1)
    for _ in range(2):
        other.apply_gate(np.eye(4), (0, 1))
    assert other.summary.first_positivity_loss_gate is None
    assert other.summary.min_eigenvalue == run.summary.min_eigenvalue
    np.testing.assert_array_equal(other.state.to_dense(), run.state.to_dense())


def test_excess_purity_records_a_loss_even_if_all_sampled_regions_are_positive():
    # A weak but resolved pivot forces a large free-block entry at cap
    # four. Strict preservation succeeds, and the run must continue.
    values = (1., .004, .003, 1e-7)
    terms = [(v / 16, "I" + b + b + "I") for b, v in zip("IXYZ", values)]
    terms += [((.02 + .001 * (4*i+j)) / 16, a+b+b+a)
              for i, a in enumerate("XYZ", 1) for j, b in enumerate("IXYZ")]
    rho = PauliMPO.from_terms(4, terms + [(.01/16, "XZZI"), (.01/16, "IZZX")])
    assert np.linalg.eigvalsh(rho.to_dense())[0] > .05
    triples = ((0, 1, 2), (1, 2, 3))
    run = PauliDMT(rho, max_bond=4, check_regions=True, regions=[(0, 1)],
                   region_tiers=(triples,), region_selection="min_cover", track_overlap=True,
                   rdm_check_every=1, diagnostic_regions=triples)
    split = run.apply_gate(np.eye(4), (1, 2))
    summary = run.summary
    assert not split.preservation_errors and split.protection_tier == 1
    assert summary.max_protected_rank_cost == 4 and summary.min_residual_rank_budget == 0
    assert summary.max_rdm_error < 1e-12 and summary.min_eigenvalue > .12
    assert summary.first_negative_gate is None and summary.negative_samples == 0
    assert summary.first_positivity_loss_gate == summary.first_excess_purity_gate == 1
    assert summary.excess_purity_samples == 1
    actual = run.state.to_dense()
    assert summary.max_purity == pytest.approx(np.linalg.norm(actual)**2)
    assert summary.max_purity > 60000
    assert summary.max_split_hs_error == pytest.approx(np.linalg.norm(actual-rho.to_dense()))
    run.apply_gate(np.eye(4), (0, 1))
    assert run.summary.gates == run.summary.excess_purity_samples == 2


def test_overlapping_positivity_signals_count_one_sample():
    rho = PauliMPO.from_terms(2, [(.25, "II"), (.5, "XI")])
    run = PauliDMT(rho, max_bond=4, rdm_check_every=2, diagnostic_regions=[(0,), (0, 1)])
    for _ in range(3):
        run.apply_gate(np.eye(4), (0, 1))
    summary = run.summary
    assert summary.negative_samples == summary.excess_purity_samples == 1
    assert summary.samples == summary.positivity_loss_samples == 1
    assert summary.first_positivity_loss_gate == 2
    assert summary.first_negative_region == (0,)
    assert summary.gates == 3


def test_evolve_retains_only_the_last_step_and_uses_weighted_gates():
    state, _, _ = _setup(.375)
    run = PauliDMT(state, max_bond=64, pauli_weight=.375, rdm_check_every=3, track_overlap=True)
    plain = PauliDMT(_density(), max_bond=64)
    hs = [np.fliplr(np.eye(4))]*5
    for obj in (run, plain):
        obj.evolve(hs, dt=.02, steps=2)
    assert [s.gate for s in run.report.rdm_samples] == [9, 12, 15]
    assert (run.summary.gates, run.summary.splits, run.summary.samples) == (16, 16, 5)
    assert run.summary.hs_error_sum == run.report.hs_error_sum
    assert run.summary.hs_overlap_product == run.report.hs_overlap_product
    assert run.summary.last_trace == run.report.rdm_samples[-1].trace
    assert run.summary == run.state.compression_report.summary
    assert plain.summary.samples == 0 and plain.summary.min_eigenvalue is None
    np.testing.assert_allclose(run.physical_state.to_dense(), plain.state.to_dense(), atol=1e-12)


def test_tiers_never_relax_or_swallow_numerical_failures(monkeypatch):
    pairs, triples, _ = _groups()
    state, gate, _ = _setup(1.)
    run = PauliDMT(state, max_bond=3, regions=pairs, region_tiers=(triples,),
                   rdm_check_every=1, track_overlap=True)
    with pytest.raises(ValueError, match="protected budget"):
        run.apply_gate(gate, (2, 3))
    assert run.report.hs_error_sum == 0 and not run.report.rdm_samples
    np.testing.assert_allclose(state.to_dense(), run.state.to_dense(), atol=1e-13)
    calls = []

    def fail(*args, **kwargs):
        calls.append(1)
        raise FloatingPointError("SVD failed")

    monkeypatch.setattr(kernel, "_split", fail)
    with pytest.raises(FloatingPointError, match="SVD failed"):
        run.apply_gate(gate, (2, 3))
    assert len(calls) == 1 and run._workspace.regions == pairs


def test_in_budget_schur_failure_does_not_drop_a_strict_tier(monkeypatch):
    from pepsy.operators import _dmt_refine

    pairs, triples, _ = _groups()
    state, gate, _ = _setup(1.)
    # Triples cost 13 with Schur and 20 with the conservative construction.
    # Corrupt the only affordable seed after QR, leaving the base tier viable.
    run = PauliDMT(state, max_bond=14, regions=pairs, region_tiers=(triples,),
                   region_selection="min_cover", track_overlap=True, rdm_check_every=1)
    refactor = _dmt_refine._refactor
    attempts = []

    def lose_border(*args):
        left, right, error = refactor(*args)
        if not attempts:
            right = right.copy()
            right[0, 0] += .01
        attempts.append(left.shape[1])
        return left, right, error

    monkeypatch.setattr(_dmt_refine, "_refactor", lose_border)
    with pytest.raises(FloatingPointError, match="in-budget border"):
        run.apply_gate(gate, (2, 3))
    assert attempts == [14]
    assert run.report.hs_error_sum == 0. and not run.report.rdm_samples
    np.testing.assert_allclose(run.state.to_dense(), state.to_dense(), atol=1e-13)


@pytest.mark.parametrize("cap,reserve,coupling", [
    (6, 0., 0.), (8, .25, 0.), (6, 0., .0005), (7, 0., .0005), (8, 0., .0005),
])
def test_small_pivot_keeps_both_triples_and_uses_the_remaining_rank(cap, reserve, coupling):
    # The four identity-endpoint words form a diagonal pivot. Each of
    # the three large directions can also couple to both free strips.
    values = (1., .004, .003, 1e-10)
    border = [(v / 16, "I" + b + b + "I") for b, v in zip("IXYZ", values)]
    completion = []
    if coupling:
        for b, v in zip("IXY", values):
            border.extend([(coupling / 16, "X"+b+b+"I"), (coupling / 16, "I"+b+b+"X")])
            completion.append((coupling**2 / (16*v), "X"+b+b+"X"))
    free = [((.02 + .001 * (4*i+j)) / 16, a+b+b+a)
            for i, a in enumerate("XYZ", 1) for j, b in enumerate("IXYZ")]
    state = PauliMPO.from_terms(4, border + free)
    triples = ((0, 1, 2), (1, 2, 3))
    run = PauliDMT(state, max_bond=cap, regions=[(0, 1)], region_tiers=(triples,),
                   tier_reserve_fraction=reserve, region_selection="min_cover",
                   check_regions=True, rdm_check_every=1, diagnostic_regions=triples)
    result = run.apply_gate(np.eye(4), (1, 2))
    assert result.protection_tier == 1 and not result.tier_rejections
    assert result.protected_rank_cost == 4 and result.residual_rank_budget == cap - 4
    assert result.reserve_shortfall == 0 and result.final_bond == cap
    assert result.rdm_sample.max_rdm_error < 1e-13
    # Even if zero fill (rank 7) or the paper seed (rank 8) fits, completing
    # the three resolved directions buys extra residual channels.
    expected = PauliMPO.from_terms(4, border + completion + free[-(cap-4):]).to_dense()
    np.testing.assert_allclose(run.state.to_dense(), expected, atol=1e-14, rtol=0.)


def test_retries_share_one_svd_and_refresh_it_on_the_next_split(monkeypatch):
    pairs, triples, fours = _groups()
    state, gate, _ = _setup(1.)
    run = PauliDMT(state, max_bond=10, regions=pairs, region_tiers=(triples, fours),
                   region_selection="min_cover")
    calls = []
    factor = kernel._schmidt_factors

    def counted(matrix):
        calls.append(matrix.shape)
        return factor(matrix)

    monkeypatch.setattr(kernel, "_schmidt_factors", counted)
    for _ in range(2):
        assert run.apply_gate(gate, (2, 3)).protection_tier == 0
    assert len(calls) == 2


@pytest.mark.parametrize("bond", [1, 3])
def test_rank_aware_rectangular_retries_share_the_split_svd(monkeypatch, bond):
    pairs, triples, fours = _groups()
    state, gate, _ = _setup(1.)
    opts = dict(max_bond=8, regions=pairs, region_selection="rank_aware", max_refinement_sweeps=0)
    run = PauliDMT(state, region_tiers=(triples, fours), tier_reserve_fraction=.2, **opts)
    direct = PauliDMT(state, **opts)
    direct.apply_gate(gate, (bond, bond+1))
    a, b = state.to_pauli_cores()[bond:bond+2]
    shape = (4 * a.shape[0], 4 * b.shape[1])
    assert shape[0] != shape[1]
    split = kernel.array_split
    calls = []

    def counted(matrix, **kwargs):
        if kwargs["method"] == "svd" and matrix.shape == shape:
            calls.append(shape)
        return split(matrix, **kwargs)

    monkeypatch.setattr(kernel, "array_split", counted)
    result = run.apply_gate(gate, (bond, bond+1))
    assert result.protection_tier == 0 and len(result.tier_rejections) == 2
    assert calls == [shape]
    np.testing.assert_allclose(run.state.to_dense(), direct.state.to_dense(), atol=1e-13)


def test_string_limit_skips_only_optional_tiers_before_factorization(monkeypatch):
    pairs, triples, fours = _groups()
    state, gate, _ = _setup(1.)
    maximum = sum(map(len, kernel._region_patterns(triples, 6, selection="min_cover")[2]))
    calls = []
    split = kernel._split

    def counted(*args, **kwargs):
        calls.append(1)
        return split(*args, **kwargs)

    monkeypatch.setattr(kernel, "_split", counted)
    for limit, level in [(1, 0), (maximum, 1), (None, 2)]:
        run = PauliDMT(state, max_bond=24, regions=pairs, region_tiers=(triples, fours),
                       region_selection="min_cover", tier_string_limit=limit)
        assert run.apply_gate(gate, (2, 3)).protection_tier == level
    assert len(calls) == 3


def test_rank_aware_retries_cache_each_inventory_but_refresh_live_vectors(monkeypatch):
    from pepsy.operators import _dmt_region_selection as selection

    pairs, triples, fours = _groups()
    state, gate, _ = _setup(1.)
    run = PauliDMT(state, max_bond=10, regions=pairs, region_tiers=(triples, fours),
                   region_selection="rank_aware", diagnostics=True, check_regions=True)
    builds, projections, panels = [], [], []
    plan = selection.rank_aware_plan
    vectors = selection.rank_aware_vectors
    marginal = kernel._PauliDMTWorkspace._marginal_panels

    def plan_once(regions, *args):
        builds.append(regions)
        return plan(regions, *args)

    def project(cores, bond, regions, *args, **kwargs):
        projections.append(regions)
        return vectors(cores, bond, regions, *args, **kwargs)

    def measure(workspace, cores):
        panels.append(workspace.regions)
        return marginal(workspace, cores)

    monkeypatch.setattr(selection, "rank_aware_plan", plan_once)
    monkeypatch.setattr(selection, "rank_aware_vectors", project)
    monkeypatch.setattr(kernel._PauliDMTWorkspace, "_marginal_panels", measure)
    for _ in range(3):
        assert run.apply_gate(gate, (2, 3)).protection_tier == 0
    assert builds == [fours, triples, pairs]
    assert projections == builds * 3
    # Only an accepted split needs the two complete verification panels.
    assert panels == [pairs, pairs] * 3


def test_weighted_purity_handles_a_center_whose_square_underflows():
    from pepsy.operators._pauli_dmt_sampling import _physical_purity

    core = np.array([1., 0., 0., .375]).reshape(1, 1, 4) * 1e-190
    value = _physical_purity([core], 0, .375, np.log(1e-190))
    assert value == pytest.approx(1., abs=2e-13)


@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
def test_weighted_purity_of_long_pure_product_in_single_precision(dtype):
    alpha = .375
    core = np.array([.5, 0., 0., .5 * alpha], dtype=dtype)[None, None]
    state = PauliMPO.from_pauli_cores([core] * 90)
    run = PauliDMT(state, max_bond=8, pauli_weight=alpha, rdm_check_every=1,
                   diagnostic_regions=[(0, 1)])
    sample, = run.apply_transfer_mpo(0, [np.eye(4, dtype=dtype)[None, None]]).rdm_samples
    assert sample.trace == pytest.approx(1., abs=1e-5)
    assert sample.purity == pytest.approx(1., abs=1e-5)


@pytest.mark.parametrize("adjacent", [False, True])
def test_weighted_complex64_identity_with_subnormal_center(adjacent):
    # The long-chain preparation now prevents this situation. Explicitly
    # scaled short inputs can still supply a representable subnormal center.
    core = np.array([.5, 0., 0., .1], dtype=np.complex64)[None, None]
    scale = 2.**-127
    rho = PauliMPO.from_pauli_cores([core * scale, core])
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        run = PauliDMT(rho, max_bond=8, pauli_weight=.2, rdm_check_every=1,
                       diagnostic_regions=[(0, 1)], track_overlap=True, check_regions=True)
        center = run.state.to_pauli_cores()[0]
        assert 0 < np.max(np.abs(center)) < np.finfo(np.float32).tiny
        identity = np.eye(4, dtype=np.complex64)
        if adjacent:
            sample = run.apply_gate(identity, (0, 1)).rdm_sample
        else:
            sample, = run.apply_transfer_mpo(0, [identity[None, None]]).rdm_samples
    assert sample.trace / scale == pytest.approx(1., abs=1e-5)
    assert sample.purity == pytest.approx(1., abs=1e-5)
    assert abs(sample.min_eigenvalue) < 1e-5
    assert sample.max_rdm_error < 1e-5
    assert all(x.dtype == np.complex64 for x in run.state.to_pauli_cores())


@pytest.mark.parametrize("n", [132, 150, 192])
@pytest.mark.parametrize("adjacent", [False, True])
def test_weighted_complex64_identity_with_small_center(adjacent, n):
    core = np.array([.5, 0., 0., .1], dtype=np.complex64)[None, None]
    state = PauliMPO.from_pauli_cores([core] * n)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        run = PauliDMT(state, max_bond=8, pauli_weight=.2, rdm_check_every=1,
                       diagnostic_regions=[(0, 1)], track_overlap=True, check_regions=True)
        # Concentrating the norm in one complex64 core would leave
        # subnormal values or zero. The public snapshot shares the scale.
        assert np.hypot(.5, .1)**n < np.finfo(np.float32).tiny
        snapshot = run.state
        assert snapshot.info_c["cur_orthog"] is None
        assert snapshot.trace() == pytest.approx(1., abs=1e-5)
        assert run.summary.initial_trace == pytest.approx(1., abs=1e-5)
        assert run.physical_state.norm() == pytest.approx(1., abs=1e-5)
        identity = np.eye(4, dtype=np.complex64)
        if adjacent:
            sample = run.apply_gate(identity, (0, 1)).rdm_sample
        else:
            sample, = run.apply_transfer_mpo(0, [identity[None, None]]).rdm_samples
    assert sample.trace == pytest.approx(1., abs=1e-5)
    assert sample.purity == pytest.approx(1., abs=1e-5)
    assert abs(sample.min_eigenvalue) < 1e-5
    assert sample.max_rdm_error < 1e-5
    assert all(x.dtype == np.complex64 for x in run.state.to_pauli_cores())
    run.sync_canonicalization(n - 1)
    assert run.physical_state.trace() == pytest.approx(1., abs=2e-5)
    assert run.info_c["cur_orthog"] == (n - 1, n - 1)


def test_scaled_standalone_output_roundtrips_without_a_spurious_gauge():
    core = np.array([.5, 0., 0., 0.], dtype=np.float32)[None, None]
    rho = PauliMPO.from_pauli_cores([core] * 160)
    compressed = rho.compress_dmt(max_bond=4, inplace=True)
    assert compressed is rho and rho.info_c["cur_orthog"] is None
    assert rho.trace() == pytest.approx(1., abs=1e-6)
    run = PauliDMT(rho, max_bond=4, rdm_check_every=1, diagnostic_regions=[(78, 79)])
    sample = run.apply_gate(np.eye(4), (78, 79)).rdm_sample
    assert sample.purity == pytest.approx(2.**-160, rel=1e-5, abs=0.)
    assert sample.trace == pytest.approx(1., abs=1e-6)


def test_scaled_lossy_split_keeps_absolute_cutoff_and_error_units():
    # Tensoring with n maximally mixed sites preserves physical RDMs and
    # multiplies the Hilbert-Schmidt norm by 2**(-n/2).
    _, gate, _ = _setup(1.)
    mixed = np.array([.5, 0., 0., 0.], dtype=np.float32)[None, None]
    cores = [x.real.astype(np.float32) for x in _density().to_pauli_cores()]

    def compress(n):
        rho = PauliMPO.from_pauli_cores([mixed]*n + cores)
        run = PauliDMT(rho, max_bond=16, cutoff=.001 * 2.**(-n/2), cutoff_mode="abs",
                       track_overlap=True, rdm_check_every=1, diagnostic_regions=[tuple(range(n+1, n+5))])
        split = run.apply_gate(gate, (n+2, n+3))
        return split, run.state.partial_trace(range(n, n+6), keep=True).to_dense()

    small, reference = compress(0)
    large, actual = compress(160)
    assert large.final_bond == small.final_bond < 16
    assert large.global_hs_error * 2.**80 == pytest.approx(small.global_hs_error, rel=2e-4)
    assert large.discarded_weight * 2.**160 == pytest.approx(small.discarded_weight, rel=2e-4)
    assert large.rdm_sample.purity * 2.**160 == pytest.approx(small.rdm_sample.purity, rel=2e-4)
    assert large.rdm_sample.max_rdm_error == pytest.approx(small.rdm_sample.max_rdm_error, abs=2e-6)
    np.testing.assert_allclose(actual, reference, rtol=0., atol=2e-6)


@pytest.mark.parametrize("tol", [-.1, float("nan"), float("inf"), False, "auto"])
def test_positivity_reporting_tolerance_is_finite_and_nonnegative(tol):
    with pytest.raises(ValueError, match="positivity_tol"):
        PauliDMT(_density(), max_bond=8, positivity_tol=tol)


@pytest.mark.parametrize("options", [
    dict(rdm_check_every=0), dict(rdm_check_every=True), dict(rdm_check_every=2, variant="operator"),
    dict(diagnostic_regions=[(0,)]), dict(pauli_weight=0), dict(pauli_weight=float("inf")),
    dict(pauli_weight=1e-200), dict(pauli_weight=True), dict(region_tiers=None),
    dict(region_tiers=[[(0, 1)]]), dict(regions=[(0,)], region_tiers=[[]]),
    dict(regions=[(0,)], region_tiers=[[(1,)]], constraint_mode="relaxed"),
    dict(tier_string_limit=9), dict(regions=[(0,)], region_tiers=[[(1,)]], tier_string_limit=True),
    dict(regions=[(0,)], region_tiers=[[(1,)]], tier_string_limit=7, region_selection="rank_aware"),
])
def test_monitor_and_tier_validation(options):
    with pytest.raises(ValueError, match="region|rdm_check_every|pauli_weight|tier_string_limit"):
        PauliDMT(_density(), max_bond=12, **options)


def test_latest_projection_plan_per_cut_and_side_is_bounded(monkeypatch):
    env = kernel._TraceEnvironments([np.ones((1, 1, 4))]*100)
    plan = kernel._region_projection_plan
    patterns = ((), ((0, 1),))
    other = ((), ((0, 2),))
    calls = []

    def count(*args):
        calls.append(1)
        return plan(*args)

    monkeypatch.setattr(kernel, "_region_projection_plan", count)
    for _ in range(2):
        for i in range(1, 99):
            env.projection_plan(patterns, i, False)
            env.projection_plan(((), ((99, 2),)), i, True)
    assert len(calls) == 196
    assert env.projection_plan(other, 1, False) == plan(other, 1, False)
    assert len(calls) == 197 and len(env.projection_plans) == 196


def test_single_large_crossing_plans_only_the_selected_side():
    regions = (tuple(range(100)),)
    left, right = kernel._region_cover(regions, 0, 4, 1)
    assert left == ((), ((0, 0),), ((0, 2),), ((0, 3),)) and right == ((),)
    with pytest.raises(OverflowError, match="capacity"):
        kernel._region_cover(regions, 49, 4, 1)


@pytest.mark.parametrize("identity", [0, 1, 2])
@pytest.mark.parametrize("reverse", [True, False])
def test_grouped_cover_against_exhaustive_string_search(identity, reverse):
    regions = ((0, 1, 2), (1, 2, 3))
    left, right = kernel._region_cover(regions, 1, 3, identity, reverse=reverse)
    assert left[0] == right[0] == ()
    edges = set()
    for r in regions:
        for digits in product(range(3), repeat=len(r)):
            string = tuple((s, p) for s, p in zip(r, digits) if p != identity)
            l, h = tuple(x for x in string if x[0] <= 1), tuple(x for x in string if x[0] > 1)
            if l and h:
                edges.add((l, h))
    assert all(l in left or h in right for l, h in edges)
    # For each possible left subset, all uncovered right endpoints are mandatory.
    nodes = {l for l, _ in edges}
    optimum = min(k + len({h for l, h in edges if l not in chosen})
                  for k in range(len(nodes)+1) for chosen in combinations(nodes, k))
    assert len(left) + len(right) == optimum + 2
    labels = [i for i in range(3) if i != identity]
    assert left[1:] == tuple(((1, i),) for i in labels)
    assert right[1:] == tuple(((2, i),) for i in labels)
