"""Physical monitoring, tier selection and repeated lattice planning."""

from itertools import combinations, product

import numpy as np
import pytest
from scipy.linalg import expm

from pepsy.operators import PauliDMTSample, PauliMPO, square_lattice_dmt_regions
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
    with pytest.raises(ValueError, match="nonzero trace"):
        run.apply_transfer_mpo(0, [ident * 0])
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
    run.sync_canonicalization(0)
    assert run.report.rdm_samples == (sample,)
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


def test_evolve_retains_only_the_last_step_and_uses_weighted_gates():
    state, _, _ = _setup(.375)
    run = PauliDMT(state, max_bond=64, pauli_weight=.375, rdm_check_every=3)
    plain = PauliDMT(_density(), max_bond=64)
    hs = [np.fliplr(np.eye(4))]*5
    for obj in (run, plain):
        obj.evolve(hs, dt=.02, steps=2)
    assert [s.gate for s in run.report.rdm_samples] == [9, 12, 15]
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
