"""Static MPO layout selection for Pauli DMT on square-lattice graphs."""

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import accumulate
from numbers import Integral

from .pauli_dmt_geometry import (
    _cover_flow, _maximal_regions, _normalize_regions, _tier_groups, _tier_limits,
)

__all__ = ["DMTLayoutPlan", "DMTLayoutScore", "plan_dmt_layout"]


@dataclass(frozen=True)
class DMTLayoutScore:
    """One ordering. Index zero in the per-level tuples denotes mandatory regions."""

    name: str
    site_order: tuple[int, ...]
    cut_visits: tuple[int, ...]
    max_gate_span: int
    strings_by_tier: tuple[tuple[int, ...], ...]
    over_budget_splits: tuple[int, ...]
    peak_strings: tuple[int, ...]

    @property
    def total_splits(self):
        """Number of bond splits for one interval update per supplied support."""
        return sum(self.cut_visits)

    @property
    def ranking_key(self):
        """Prefer fewer over-budget visits, then fewer splits and smaller peaks."""
        return self.over_budget_splits, self.total_splits, self.peak_strings, self.max_gate_span


@dataclass(frozen=True)
class DMTLayoutPlan:
    """Selected storage order, mapped driver inputs and ranked alternatives.

    ``site_order[position]`` is a logical site. ``site_map[logical]`` is
    its inverse. The plan contains no tensors and never moves an existing MPO.
    """

    scores: tuple[DMTLayoutScore, ...]
    gate_supports: tuple[tuple[int, ...], ...]
    regions: tuple[tuple[int, ...], ...]
    region_tiers: tuple[tuple[tuple[int, ...], ...], ...]
    max_bond: int
    region_selection: str
    tier_reserve_fraction: float
    tier_string_limit: int | None
    requested_reserve: int

    @property
    def best(self):
        return self.scores[0]

    @property
    def site_order(self):
        return self.best.site_order

    @property
    def site_map(self):
        return {logical: position for position, logical in enumerate(self.site_order)}

    @property
    def driver_options(self):
        """Keyword arguments for PauliDMT on a state built in this storage order."""
        return dict(max_bond=self.max_bond, regions=self.regions, region_tiers=self.region_tiers,
                    region_selection=self.region_selection, tier_reserve_fraction=self.tier_reserve_fraction,
                    tier_string_limit=self.tier_string_limit)

    def map_regions(self, regions):
        """Map logical measurement regions to canonical storage-index tuples."""
        inventory = _normalize_regions(regions, len(self.site_order))
        if inventory is None:
            raise ValueError("Supply explicit logical regions.")
        return _remap_regions(inventory, self.site_map)


def _remap_regions(regions, positions):
    return tuple(sorted(tuple(sorted(positions[i] for i in region)) for region in regions))


def _coordinates(mapper, site_coords):
    if site_coords is None:
        return tuple(mapper.build()[0].values())
    if isinstance(site_coords, Mapping):
        if (any(isinstance(i, bool) or not isinstance(i, Integral) for i in site_coords)
                or set(site_coords) != set(range(len(site_coords)))):
            raise ValueError("site_coords must be keyed by consecutive logical site indices.")
        site_coords = tuple(site_coords[i] for i in range(len(site_coords)))
    try:
        coords = tuple(tuple(c) for c in site_coords)
    except TypeError as exc:
        raise ValueError("site_coords must contain coordinate pairs.") from exc
    if (not coords or any(len(c) != 2 or any(isinstance(x, bool) or not isinstance(x, Integral)
                                             or not 0 <= x < n for x, n in zip(c, mapper.shape))
                          for c in coords) or len(set(coords)) != len(coords)):
        raise ValueError("site_coords must contain distinct in-bounds integer coordinate pairs.")
    return coords


def _orders(mapper, coords, modes, candidate_orders):
    labels = {coord: i for i, coord in enumerate(coords)}
    yield "input", tuple(range(len(coords)))
    if isinstance(modes, str):
        modes = (modes,)
    names = {"input"}
    for mode in modes:
        if not isinstance(mode, str) or mode in names:
            raise ValueError("Layout modes must have distinct names.")
        names.add(mode)
        traversal, _ = mapper.build(mode=mode)
        yield mode, tuple(labels[c] for c in traversal.values() if c in labels)
    if candidate_orders is None:
        return
    if not isinstance(candidate_orders, Mapping):
        raise ValueError("candidate_orders must map names to permutations of logical sites.")
    for name, order in candidate_orders.items():
        if not isinstance(name, str) or not name or name in names:
            raise ValueError("Use distinct names for candidate_orders and modes.")
        order = tuple(order)
        if (len(order) != len(coords) or any(isinstance(i, bool) or not isinstance(i, Integral) for i in order)
                or set(order) != set(range(len(coords)))):
            raise ValueError("Each candidate order must be a permutation of logical sites.")
        yield name, tuple(map(int, order))


def _supports(supports, n):
    # Do not use region normalization here. A directed gate's operand order
    # matters, and each repetition incurs its own interval sweep.
    for support in supports:
        sites = tuple(support)
        if (not sites or any(isinstance(i, bool) or not isinstance(i, Integral) or not 0 <= i < n for i in sites)
                or len(set(sites)) != len(sites)):
            raise ValueError("gate_supports must contain nonempty supports of distinct logical sites.")
        yield tuple(map(int, sites))


def _string_weights(parts):
    """Count nonidentity Pauli strings by the regions containing their support."""
    memberships = {}
    for row, sites in enumerate(parts):
        for site in sites:
            memberships[site] = memberships.get(site, 0) | (1 << row)
    weights = Counter()
    for mask in memberships.values():
        # Identity keeps the existing counts. X, Y and Z can start a string
        # or extend one in every region shared by the old and new sites.
        added = Counter({mask: 3})
        for previous, count in weights.items():
            shared = previous & mask
            if shared:
                added[shared] += 3 * count
        weights.update(added)
    return weights


def _string_cost(crossing, selection):
    """Count both trace columns and the selected endpoints without expanding labels."""
    if not crossing:
        return 2
    if len(crossing) == 1:
        return 1 + 4 ** min(map(len, crossing[0]))
    if selection == "smallest":
        left = _string_weights(l for l, r in crossing if len(l) <= len(r))
        right = _string_weights(r for l, r in crossing if len(l) > len(r))
        return 2 + sum(left.values()) + sum(right.values())
    # Two strings form a required product exactly when some region contains
    # both supports. Equal membership masks therefore have identical neighbors.
    left = _string_weights(l for l, _ in crossing)
    right = _string_weights(r for _, r in crossing)
    edges = ((l, r) for l in left for r in right if l & r)
    return 2 + _cover_flow(left, right, edges, count_only=True)


def _score(name, order, supports, inventories, limits, selection):

    positions = {s: i for i, s in enumerate(order)}
    # A gate spanning [lo, hi] touches all cuts lo through hi - 1.
    # A difference array prices repeated long gates in linear time.
    changes = [0] * len(order)
    span = 0
    for support in supports:
        mapped = [positions[i] for i in support]
        lo, hi = min(mapped), max(mapped)
        changes[lo] += 1
        changes[hi] -= 1
        span = max(span, hi - lo)
    visits = tuple(accumulate(changes[:-1]))
    counts, over, peaks = [], [], []
    for inventory, limit in zip(inventories, limits, strict=True):
        crossing = [[] for _ in visits]
        for region in _remap_regions(inventory, positions):
            for i in range(1, len(region)):
                parts = region[:i], region[i:]
                for bond in range(region[i-1], region[i]):
                    crossing[bond].append(parts)
        costs = tuple(_string_cost(active, selection) for active in crossing)
        counts.append(costs)
        over.append(sum(v for v, cost in zip(visits, costs) if cost > limit))
        peaks.append(max((cost for v, cost in zip(visits, costs) if v), default=0))
    return DMTLayoutScore(name, order, visits, span, tuple(counts), tuple(over), tuple(peaks))


def plan_dmt_layout(lx, ly, *, max_bond, regions, region_tiers=(), gate_supports=None, site_coords=None,
                    region_selection="min_cover", tier_reserve_fraction=0., tier_string_limit=None,
                    modes=("snake", "snake-row-major", "row-major", "col-major", "diag",
                           "hilbert", "hilbert-row-major"), candidate_orders=None):
    """Compare square-lattice MPO orders before constructing the state.

    Inputs use logical integer labels. By default they follow the snake
    order of ``square_lattice_dmt_regions``. For holes or another numbering,
    supply ``site_coords[logical] = (x, y)``. The default supports visit each
    open nearest-neighbor edge once. Supply the actual schedule, including
    repeats and wraparound gates, to score another circuit.

    The current order is always a candidate. Additional ``OneDMap`` modes
    and named permutations in ``candidate_orders`` are deduplicated. Order
    by visits above the nominal string budget at each level (mandatory
    first), total interval splits, peak string counts and longest gate
    span. Ties keep the first candidate. This is a static estimate.
    Rank-aware scoring uses min_cover since live projections need a state.
    """
    from pepsy.tensors import OneDMap

    if isinstance(max_bond, bool) or not isinstance(max_bond, Integral) or max_bond < 1:
        raise ValueError("max_bond must be a positive integer.")
    if region_selection not in ("smallest", "min_cover", "rank_aware"):
        raise ValueError("region_selection must be 'smallest', 'min_cover' or 'rank_aware'.")
    if any(isinstance(v, bool) or not isinstance(v, Integral) or v < 1 for v in (lx, ly)):
        raise ValueError("lx and ly must be positive integers.")
    mapper = OneDMap(lx, ly, mode="snake")
    coords = _coordinates(mapper, site_coords)
    n = len(coords)
    mandatory = _normalize_regions(regions, n)
    if mandatory is None:
        raise ValueError("Supply explicit logical regions for layout planning.")
    groups = tuple(_tier_groups(mandatory, region_tiers, n, "strict"))
    inventories = [_maximal_regions(mandatory)]
    for group in groups:
        inventories.append(_maximal_regions(inventories[-1] + group))
    reserve = _tier_limits(
        max_bond, tier_reserve_fraction, tier_string_limit, has_tiers=bool(groups),
        preplanned=region_selection != "rank_aware" and all(
            4 ** (len(r) // 2) <= max_bond for inventory in inventories[1:] for r in inventory),
    )
    # Like the driver, only apply the reserve and optional string cap above
    # level zero. Static counts include trace columns and can overestimate rank.
    limit = min(max_bond - reserve, tier_string_limit or max_bond)
    limits = (max_bond,) + (limit,) * len(groups)
    if gate_supports is None:
        labels = {coord: i for i, coord in enumerate(coords)}
        gate_supports = tuple((i, labels[q]) for i, (x, y) in enumerate(coords)
                              for q in ((x+1, y), (x, y+1)) if q in labels)
    supports = tuple(_supports(gate_supports, n))
    selection = "min_cover" if region_selection == "rank_aware" else region_selection
    candidates = {}
    for name, order in _orders(mapper, coords, modes, candidate_orders):
        if order not in candidates:
            candidates[order] = _score(name, order, supports, inventories, limits, selection)
    scores = tuple(sorted(candidates.values(), key=lambda score: score.ranking_key))
    positions = {s: i for i, s in enumerate(scores[0].site_order)}
    return DMTLayoutPlan(
        scores, tuple(tuple(positions[s] for s in gate) for gate in supports),
        _remap_regions(mandatory, positions),
        tuple(_remap_regions(group, positions) for group in groups),
        int(max_bond), region_selection, tier_reserve_fraction, tier_string_limit, reserve,
    )
