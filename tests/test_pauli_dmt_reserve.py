"""Check live protected-rank accounting against dense and fixed-border oracles."""

import numpy as np
import pytest

from examples.dmt_2d_dynamics import apply_density
from examples.dmt_2d_window import zz_transfer
from pepsy.operators import _pauli_dmt as kernel
from pepsy.operators.pauli_dmt_geometry import _reserve_rank
from pepsy.optimizers import PauliDMT
from test_pauli_dmt import _density
from test_pauli_dmt_lattice import dense_marginal
from test_pauli_dmt_tiers import _groups, _setup


def _complete(matrix, directions, cap, reserve):
    return kernel._split_scaled(
        matrix, directions, directions, max_bond=cap, cutoff=0., variant="density",
        absorb="right", bond=0, diagnostics=True, truncation="optimized",
        max_refinement_sweeps=0, reserve_rank=reserve,
    )


def test_twenty_percent_at_chi_eighty_counts_shared_pivots_once():
    matrix = np.diag(np.linspace(1., .1, 85))
    v = np.eye(85)
    reserve = _reserve_rank(80, .20)
    assert reserve == 16 and _reserve_rank(100, .07) == 7
    # A shared 64-dimensional pivot costs 64, despite 128 input directions.
    left, right, report = _complete(matrix, v[:, :64], 80, reserve)
    assert report.protected_rank_cost == 64 and report.residual_rank_budget == 16
    assert report.protected_left_rank + report.protected_right_rank == 128
    assert report.final_bond == 80
    expected = matrix.copy()
    expected[80:, 80:] = 0.
    np.testing.assert_allclose(left @ right, expected, atol=1e-13)
    with pytest.raises(kernel._ProtectedBudgetError) as caught:
        _complete(matrix, v[:, :65], 80, reserve)
    assert caught.value.required_bond == 65


def test_reserve_charges_both_off_diagonal_spaces_of_singular_border():
    matrix = np.diag([1., 0., .2, .5, .3])
    matrix[1, 2], matrix[2, 1] = .7, .6
    v = np.eye(5)[:, :2]
    left, right, report = _complete(matrix, v, 4, 1)
    assert report.protected_rank_cost == 3 and report.residual_rank_budget == 1
    np.testing.assert_allclose((left @ right)[:2], matrix[:2], atol=1e-13)
    np.testing.assert_allclose((left @ right)[:, :2], matrix[:, :2], atol=1e-13)
    with pytest.raises(kernel._ProtectedBudgetError, match="protected budget of 3"):
        _complete(matrix, v, 4, 2)


@pytest.mark.parametrize("method,cap,tier,cost,remaining", [
    ("optimized", 10, 0, 9, 1), ("optimized", 14, 0, 9, 5),
    ("optimized", 18, 1, 13, 5), ("optimized", 24, 1, 13, 11),
    ("protected-svd", 24, 0, 11, 13), ("protected-svd", 28, 1, 20, 8),
])
def test_reserve_keeps_mandatory_regions_and_uses_entire_cap(method, cap, tier, cost, remaining):
    groups = _groups()
    state, gate, target = _setup(1.)
    options = dict(max_bond=cap, region_selection="min_cover", check_regions=True,
                   truncation=method, track_overlap=True, rdm_check_every=1)
    run = PauliDMT(state, regions=groups[0], region_tiers=groups[1:],
                   tier_reserve_fraction=.2, **options)
    bond = run.apply_gate(gate, (2, 3))
    assert bond.protection_tier == tier and not bond.constraints_relaxed
    assert bond.protected_rank_cost == cost and bond.residual_rank_budget == remaining
    assert bond.requested_reserve == (cap+4)//5
    assert bond.reserve_shortfall == (1 if cap == 10 else 0)
    assert bond.hs_error_sum == bond.global_hs_error and bond.rdm_sample.gate == 1
    assert [level for level, _, _ in bond.tier_rejections] == list(range(2, tier, -1))
    if cap == 14:
        assert bond.tier_rejections == ((2, "budget", 24), (1, "reserve", 13))
    # The reserve affects tier eligibility. The final split still uses
    # the same cap and returns the same state as that tier on its own.
    direct = PauliDMT(state, regions=groups[tier], **options)
    accepted = direct.apply_gate(gate, (2, 3))
    assert accepted.final_bond == bond.final_bond
    dense = run.state.to_dense()
    np.testing.assert_allclose(dense, direct.state.to_dense(), atol=1e-13)
    for r in groups[tier]:
        np.testing.assert_allclose(dense_marginal(dense-target, 6, r), 0., atol=1e-13)


def test_zero_reserve_is_identical_and_static_skips_have_separate_reasons():
    pairs, triples, fours = _groups()
    state, gate, _ = _setup(.375)
    opts = dict(max_bond=24, regions=pairs, region_tiers=(triples, fours),
                region_selection="min_cover", pauli_weight=.375)
    plain = PauliDMT(state, **opts)
    zero = PauliDMT(state, tier_reserve_fraction=0, **opts)
    assert plain.apply_gate(gate, (2, 3)) == zero.apply_gate(gate, (2, 3))
    np.testing.assert_array_equal(plain.state.to_dense(), zero.state.to_dense())
    run = PauliDMT(state, tier_reserve_fraction=.5, tier_string_limit=20, **opts)
    result = run.apply_gate(gate, (2, 3))
    assert result.protection_tier == 0
    assert [why for _, why, _ in result.tier_rejections] == ["strings", "reserve"]


def test_exact_pass_through_and_failing_interval_preserve_diagnostics():
    state, gate, _ = _setup(1.)
    pairs, triples, _ = _groups()
    run = PauliDMT(state, max_bond=64, regions=pairs, region_tiers=(triples,),
                   tier_reserve_fraction=1.)
    bond = run.apply_gate(gate, (2, 3))
    assert bond.protection_tier == 1 and bond.protected_rank_cost is None
    assert bond.reserve_shortfall is None
    fail = PauliDMT(state, max_bond=3, regions=pairs, region_tiers=(triples,),
                    tier_reserve_fraction=.2, track_overlap=True, rdm_check_every=1)
    old = fail.report
    ident = np.eye(4, dtype=state.to_pauli_cores()[0].dtype)[None, None]
    with pytest.raises(ValueError, match="protected budget"):
        fail.apply_transfer_mpo(1, [ident]*4)
    assert fail.report == old
    np.testing.assert_allclose(fail.state.to_dense(), state.to_dense(), atol=1e-13)


@pytest.mark.parametrize("backend", ["numpy", "torch"])
@pytest.mark.parametrize("selection", ["min_cover", "rank_aware"])
def test_weighted_interval_reserves_only_on_the_compressed_cut(backend, selection):
    alpha = .375
    state, _, _ = _setup(alpha, backend)
    pairs, triples, fours = _groups()
    run = PauliDMT(state, max_bond=18, regions=pairs, region_tiers=(triples, fours),
                   region_selection=selection, tier_reserve_fraction=.2, pauli_weight=alpha,
                   rdm_check_every=1, diagnostic_regions=pairs, track_overlap=True,
                   check_regions=True, cutoff="auto", max_refinement_sweeps=0)
    # Explicit transfer tensors are expressed in the weighted storage basis.
    w = np.array([1., alpha, alpha, alpha])
    cores = [x * (w[:, None] / w[None, :]) for x in zz_transfer(4, .29)]
    if backend == "torch":
        import torch
        cores = [torch.as_tensor(x) for x in cores]
    else:
        cores = [x.astype(complex) for x in cores]
    report = run.apply_transfer_mpo(1, cores)
    first, middle, last = report.bond_reports
    assert first.protected_rank_cost is last.protected_rank_cost is None
    assert middle.protection_tier == 1 and middle.final_bond == 18
    assert middle.requested_reserve == 4 and middle.residual_rank_budget >= 4
    assert middle.protected_rank_cost + middle.residual_rank_budget == 18
    assert middle.reserve_shortfall == 0
    sample, = report.rdm_samples
    assert sample.max_rdm_error < 1e-12
    gate = np.diag(np.exp(-.29j * np.array([1., -1., -1., 1.])))
    target = apply_density(_density().to_dense(), gate, (1, 4), 6)
    diff = np.asarray(run.physical_state.to_dense()) - target
    assert np.linalg.norm(diff) > 1e-6
    for region in triples:
        np.testing.assert_allclose(dense_marginal(diff, 6, region), 0., atol=1e-12)


@pytest.mark.parametrize("value", [True, -.01, 1.01, "20%", np.inf, np.nan, None])
def test_fraction_validation(value):
    state, _, _ = _setup(1.)
    pairs, triples, _ = _groups()
    with pytest.raises(ValueError, match="tier_reserve_fraction"):
        PauliDMT(state, max_bond=10, regions=pairs, region_tiers=(triples,), tier_reserve_fraction=value)


def test_positive_reserve_requires_tiers():
    state, _, _ = _setup(1.)
    pairs, _, _ = _groups()
    with pytest.raises(ValueError, match="region_tiers"):
        PauliDMT(state, max_bond=10, regions=pairs, tier_reserve_fraction=.2)
