"""Geometry and numerical checks for the extra Hubbard CCS supports."""

from collections import Counter

import pytest

from examples.ccs_hubbard import square_regions
from examples.ccs_hubbard_loops import (
    _connected_changes,
    _walk_supports,
    corrections,
    loop_plan,
)
from pepsy.optimizers import FermionicCoreSimulator


def test_perimeter_is_an_overlapping_region():
    sim, _, [(name, count, changes)] = loop_plan(4)
    assert (name, count) == ("perimeters", 1)
    # Only the geometry matters for an independent count of intersections.
    ring = [p for p in sim.lattice.sites if any(i in (0, 3) for i in p)]
    augmented = FermionicCoreSimulator(
        [(0, 0)] * 16,
        lattice=sim.lattice,
        regions=[*square_regions(4, "F4"), ring],
        core_size=15,
        t=1,
        U=8,
        formula="square",
    )
    difference = Counter(augmented.region_weights)
    difference.subtract(sim.region_weights)
    bits = {p: 1 << i for i, p in enumerate(sim.lattice.sites)}
    assert changes == {sum(bits[p] for p in r): w for r, w in difference.items() if w}


def test_four_by_four_table_i_staggered_error():
    sim, signs, plan = loop_plan(4)
    [(_, delta)] = corrections(sim, signs, plan, 1.2)
    # Independent archived F4 and full-sector readouts at Jt = 1.2.
    f4, full = 0.6092185557529064, 0.6092188111599722
    assert abs(f4 + delta - full) == pytest.approx(1.67e-7, abs=5e-10)


def test_four_by_four_walk_rule_keeps_only_the_cycle():
    sim, _, [(_, count, changes)] = loop_plan(4, perimeter_rule="walks")
    assert count == 1
    # For a cycle, only deletions of a single site or an adjacent pair
    # survive the connected-weight sum over proper subsets.
    bits = {p: 1 << i for i, p in enumerate(sim.lattice.sites) if any(j in (0, 3) for j in p)}
    ring = sum(bits.values())
    expected = {ring: 1, **{ring ^ bit: -1 for bit in bits.values()}}
    for a, b in sim.lattice.edges:
        if a in bits and b in bits:
            expected[ring ^ bits[a] ^ bits[b]] = 1
    assert changes == expected


def test_closed_walk_bound_and_disconnected_subsets():
    # A nine-site tree needs 16 hops. A four-cycle and five out-and-back
    # excursions need only 14 hops.
    neighbors = {1 << i: 0 for i in range(9)}
    for i in range(8):
        neighbors[1 << i] |= 2 << i
        neighbors[2 << i] |= 1 << i
    supports = dict(_walk_supports(neighbors))
    assert sorted(supports[8]) == [255, 510]
    assert supports[9] == []
    # W(123) = F(123) - F(12) - F(23) + F(2) since F(13) = F(1) + F(3).
    assert _connected_changes([7], neighbors) == {7: 1, 3: -1, 6: -1, 2: 1}
    neighbors[1] |= 8
    neighbors[8] |= 1
    assert dict(_walk_supports(neighbors))[9] == [511]


@pytest.mark.slow
def test_six_by_six_appendix_d_plan():
    sim, signs, plan = loop_plan(6)
    assert [(name, n, len(weights)) for name, n, weights in plan] == [
        ("perimeters", 109, 1085),
        ("walks8", 3672, 8456),
        ("walks9", 7008, 21820),
    ]
    # Every individual site is already represented in F4.
    for _, _, weights in plan:
        for i in range(len(sim.lattice.sites)):
            assert sum(w for r, w in weights.items() if r & (1 << i)) == 0

    # Replay the 80 paths. The 29 complete cycles contribute only terms
    # on 10–14 sites, separating them from all the path terms on 6–8 sites.
    paths = {r: w for r, w in plan[0][2].items() if r.bit_count() <= 8}
    assert sum(r.bit_count() == 8 for r in paths) == 80
    [(_, delta)] = corrections(sim, signs, [("paths", 80, paths)], 1.2)
    # Saved expensive contributions at Jt = 1.2, measured independently
    # of the printed totals. See the dated perimeter comparison.
    f4, cycles = 0.6816377826748016, 1.2558142303831232e-9
    walks8, walks9 = 0.013342538419076302, -0.024043290928971228
    ms = f4 + cycles + delta
    assert (ms, ms + walks8, ms + walks8 + walks9) == pytest.approx(
        (0.68183, 0.69517, 0.67113), abs=5e-6
    )
