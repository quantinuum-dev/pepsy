"""Compare DMT layout costs and readout with independent logical-site oracles."""

from itertools import combinations

import numpy as np
import pytest
from scipy.linalg import expm

from examples.dmt_2d_dynamics import apply_density
from examples.dmt_2d_window import zz_transfer
from pepsy.operators import (
    DMTLayoutPlan, DMTLayoutScore, PauliMPO, plan_dmt_layout, square_lattice_dmt_regions,
)
from pepsy.operators._pauli_dmt import _region_cover, _region_patterns
from pepsy.optimizers import PauliDMT


def _wall():
    # Number the sites along the original snake, with opposite corners removed.
    coords = [(x, y) for x in range(5) for y in (range(6) if x % 2 == 0 else reversed(range(6)))
              if (x, y) not in {(0, 5), (4, 0)}]
    edges = [(i, j) for i, j in combinations(range(28), 2)
             if sum(abs(a-b) for a, b in zip(coords[i], coords[j])) == 1]

    def extend(groups):
        return tuple(sorted({tuple(sorted(set(g) | set(edge))) for g in groups for edge in edges
                             if len(set(g) & set(edge)) == 1}))

    triples = extend(edges)
    fours = extend(triples)
    squares = [r for r in fours if sum(set(e) <= set(r) for e in edges) == 4]
    return coords, edges, triples, squares, fours


def test_28_site_graph_scores_every_cut_and_soft_limit():
    coords, edges, triples, squares, fours = _wall()
    assert [len(r) for r in (edges, triples, squares, fours)] == [45, 108, 18, 269]
    plan = plan_dmt_layout(5, 6, max_bond=80, regions=triples, region_tiers=(squares, fours),
                           tier_reserve_fraction=.2, site_coords=coords)
    assert isinstance(plan, DMTLayoutPlan) and isinstance(plan.best, DMTLayoutScore)
    assert plan.requested_reserve == 16
    assert plan.best.name == "diag" and plan.best.total_splits == 152
    assert plan.best.peak_strings == (29, 38, 128)
    scores = {s.name: s for s in plan.scores}
    assert scores["input"].total_splits == 155 and scores["input"].peak_strings == (38, 80, 149)
    assert scores["col-major"].total_splits == 129
    assert scores["col-major"].over_budget_splits[1] == 15
    assert plan.best.over_budget_splits[1] == 0
    for score in plan.scores:
        assert sorted(score.site_order) == list(range(28))
        # Count all gates crossing a logical bipartition without using spans.
        for cut, visits in enumerate(score.cut_visits):
            part = set(score.site_order[:cut+1])
            assert visits == sum((i in part) != (j in part) for i, j in edges)
        expected = tuple(sum(v for v, cost in zip(score.cut_visits, costs) if cost > limit)
                         for costs, limit in zip(score.strings_by_tier, (80, 64, 64)))
        assert expected == score.over_budget_splits
    for logical, mapped in zip((triples, squares, fours), (plan.regions, *plan.region_tiers)):
        assert {tuple(sorted(plan.site_order[i] for i in r)) for r in mapped} == set(logical)
    assert len(plan.gate_supports) == len(edges)
    assert {tuple(sorted((plan.site_order[i], plan.site_order[j]))) for i, j in plan.gate_supports} == set(edges)


def test_directed_repeated_and_single_site_supports_keep_order_and_multiplicity():
    coordinates = {0: (0, 0), 1: (0, 1), 2: (1, 1), 3: (1, 0)}
    gates = [(3, 0), (1,), (0, 3), (3, 0)]
    plan = plan_dmt_layout(2, 2, max_bond=32, site_coords=coordinates, regions=[(0, 3)],
                           gate_supports=iter(gates), modes=(), candidate_orders={"custom": [0, 3, 2, 1]})
    assert plan.best.name == "custom" and plan.best.total_splits == 3
    assert plan.scores[-1].total_splits == 9
    assert plan.gate_supports == ((1, 0), (3,), (0, 1), (1, 0))
    assert plan.map_regions([(1, 3)]) == ((1, 3),)
    assert plan.site_map == {0: 0, 3: 1, 2: 2, 1: 3}
    assert gates[0] == (3, 0)
    # A nonsymmetric gate cannot be sorted without permuting its legs.
    cnot = np.eye(4)[[0, 1, 3, 2]]
    cores = [np.array([.5, 0., 0., -.5 if i == 3 else .5])[None, None] for i in range(4)]
    logical = PauliMPO.from_pauli_cores(cores).to_dense()
    state = PauliMPO.from_pauli_cores([cores[i] for i in plan.site_order])
    run = PauliDMT(state, **plan.driver_options)
    swapped = cnot.reshape(2, 2, 2, 2).transpose(1, 0, 3, 2).reshape(4, 4)
    run.apply_gate(swapped, (0, 1))
    result = run.state.to_dense().reshape((2,)*8)
    axes = [plan.site_map[i] for i in range(4)]
    result = result.transpose(axes + [i+4 for i in axes]).reshape(16, 16)
    np.testing.assert_allclose(result, apply_density(logical, cnot, gates[0], 4), atol=1e-13)


@pytest.mark.parametrize("selection", ["smallest", "min_cover", "rank_aware"])
def test_planned_interval_replay_preserves_exact_logical_dynamics(selection):
    edges, triples, fours = (square_lattice_dmt_regions(2, 3, region_size=k) for k in (2, 3, 4))
    plan = plan_dmt_layout(2, 3, max_bond=64, regions=triples, region_tiers=(fours,),
                           gate_supports=edges, tier_reserve_fraction=.2, region_selection=selection)
    assert plan.site_order != tuple(range(6))
    assert plan.regions == square_lattice_dmt_regions(2, 3, region_size=3, site_order=plan.site_order)
    cores = [np.array([1., .5, .1*i, -.2])[None, None]/2 for i in range(6)]
    logical = PauliMPO.from_pauli_cores(cores).to_dense()
    state = PauliMPO.from_pauli_cores([cores[i] for i in plan.site_order])
    run = PauliDMT(state, **plan.driver_options)
    splits = 0
    for index, (edge, support) in enumerate(zip(edges, plan.gate_supports, strict=True)):
        angle = .07+.01*index
        lo, hi = sorted(support)
        report = run.apply_transfer_mpo(lo, zz_transfer(hi-lo+1, angle))
        splits += len(report.bond_reports)
        gate = expm(-1j*angle*np.diag([1., -1., -1., 1.]))
        logical = apply_density(logical, gate, edge, 6)
    assert splits == plan.best.total_splits
    result = run.state.to_dense().reshape((2,)*12)
    axes = [plan.site_map[i] for i in range(6)]
    result = result.transpose(axes + [i+6 for i in axes]).reshape(64, 64)
    np.testing.assert_allclose(result, logical, atol=1e-12)


@pytest.mark.parametrize("selection", ["smallest", "min_cover", "rank_aware"])
def test_layout_counts_match_all_expanded_patterns(selection):
    # Include contained, overlapping and disconnected supports. Compare
    # every cut of every candidate, including the unused cuts.
    regions = [(0, 1), (0, 1, 3), (1, 2, 5), (0, 2, 7), (7, 8)]
    extra = [(0, 1, 2, 3), (1, 2, 4, 5), (0, 3, 5, 7, 8)]
    plan = plan_dmt_layout(3, 3, max_bond=32, regions=regions, region_tiers=(extra,),
                           gate_supports=[(1, 2)], region_selection=selection)
    for score in plan.scores:
        for level, group in enumerate((regions, regions + extra)):
            mapped = tuple(tuple(sorted(score.site_order.index(i) for i in r)) for r in group)
            plans = _region_patterns(mapped, 9, selection=selection)
            assert score.strings_by_tier[level] == tuple(len(a)+len(b) for a, b in plans)


@pytest.mark.parametrize("selection", ["smallest", "min_cover"])
def test_large_window_planning_does_not_expand_the_string_inventory(selection):
    plan = plan_dmt_layout(6, 6, max_bond=80, regions=[range(36)], modes=(),
                           region_selection=selection)
    assert plan.best.peak_strings == (4**18 + 1,)


def test_opposite_large_windows_share_a_small_cover_in_planning_and_replay():
    # At 19|20 each side contains 4**20 strings, but each window has
    # only one site across the cut. The two singletons suffice.
    regions = (tuple(range(21)), tuple(range(19, 40)))
    plan = plan_dmt_layout(5, 8, regions=regions, max_bond=8,
                           gate_supports=[(19, 20)], modes=())
    assert plan.best.peak_strings == (8,)
    assert plan.best.over_budget_splits == (0,)
    for reverse in (False, True):
        left, right = _region_cover(regions, 19, 4, 0, reverse=reverse)
        assert left == ((), ((19, 1),), ((19, 2),), ((19, 3),))
        assert right == ((), ((20, 1),), ((20, 2),), ((20, 3),))


def test_single_site_gates_do_not_create_artificial_pressure_and_input_wins_ties():
    plan = plan_dmt_layout(2, 3, max_bond=1, regions=[(0, 1)], gate_supports=[(2,), (0,)])
    assert plan.best.name == "input"
    assert all(s.ranking_key == ((0,), 0, (0,), 0) for s in plan.scores)
    assert len(set(s.site_order for s in plan.scores)) == len(plan.scores)


@pytest.mark.parametrize("bad", [
    dict(max_bond=0), dict(regions=[]), dict(site_coords=[(0, 1), (0, 1)]),
    dict(site_coords=[(2, 2)]), dict(site_coords={1: (0, 0)}),
    dict(gate_supports=[(0, 4)]), dict(gate_supports=[(1, 1)]),
    dict(candidate_orders={"bad": [1, 2, 3, 3]}), dict(candidate_orders={"input": [0, 1, 2, 3]}),
    dict(region_selection="bad"), dict(tier_string_limit=2),
    dict(tier_reserve_fraction=.20),
])
def test_malformed_plans_raise(bad):
    with pytest.raises(ValueError):
        plan_dmt_layout(2, 2, **(dict(max_bond=8, regions=[(0, 1)]) | bad))
