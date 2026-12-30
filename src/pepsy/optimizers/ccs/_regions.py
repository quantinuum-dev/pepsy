"""Rectangle covers, intersection counts and independent components."""

from collections import Counter
from itertools import product

from quimb.tensor.belief_propagation.regions import gen_region_counts

from pepsy._internal.validation import is_strict_integer, normalize_integer, normalize_integer_tuple
from pepsy.bp.cluster import _intersection_closure


def _intervals(n, width, cyclic):
    if width == n:
        yield range(n)
    else:
        for start in range(n if cyclic else n - width + 1):
            yield tuple((start + k) % n for k in range(width))


def _automatic_cover(lattice, cap):
    """Generate only maximal intervals or boxes, adding their overlaps below."""
    # A full-system reference has a unique maximal cover on any graph.
    if cap == len(lattice.sites):
        yield lattice.sites
        return
    if lattice.name != "square":
        sites = lattice.sites
        path = {frozenset(edge) for edge in zip(sites, sites[1:])}
        edges = {frozenset(edge) for edge in lattice.edges}
        if edges == path:
            cyclic = False
        elif edges == path | {frozenset((sites[0], sites[-1]))}:
            cyclic = True
        else:
            raise ValueError("Provide regions for a graph other than a chain, ring or square grid.")
        for interval in _intervals(len(sites), cap, cyclic):
            yield tuple(sites[i] for i in interval)
        return
    nx, ny = (max(axis) + 1 for axis in zip(*lattice.sites))
    if set(lattice.sites) != set(product(range(nx), range(ny))):
        raise ValueError("Automatic rectangles require a complete square grid.")
    wrap_x = any(abs(a - c) > 1 for (a, _), (c, _) in lattice.edges)
    wrap_y = any(abs(b - d) > 1 for (_, b), (_, d) in lattice.edges)
    for h in range(1, min(nx, cap) + 1):
        w = min(ny, cap // h)
        if h < nx and (h + 1) * w <= cap:
            continue
        for rows in _intervals(nx, h, wrap_x):
            for cols in _intervals(ny, w, wrap_y):
                yield product(rows, cols)


def _components(region, links):
    pending = set(region)
    while pending:
        stack = [pending.pop()]
        component = set()
        while stack:
            site = stack.pop()
            component.add(site)
            new = pending.intersection(links[site])
            pending.difference_update(new)
            stack.extend(new)
        yield frozenset(component)


def _region_positions(sites, index, region, name="regions"):
    """Validate labels before forming a set, including mapped aliases."""
    positions = set()
    for label in region:
        try:
            position = index[label]
        except KeyError as exc:
            raise ValueError(f"Unknown site in {name}: {label!r}") from exc
        canonical = sites[position]
        if is_strict_integer(canonical):
            normalize_integer(label, name=f"{name} site")
        elif isinstance(canonical, tuple) and all(map(is_strict_integer, canonical)):
            normalize_integer_tuple(label, name=f"{name} coordinate", allow_scalar=False)
        if position in positions:
            raise ValueError(f"Each group in {name} must contain distinct sites.")
        positions.add(position)
    return frozenset(positions)


def bath_partition(lattice, groups):
    """Resolve disjoint bath groups before restricting them to each exterior."""
    index = {site: i for i, site in enumerate(lattice.sites)}
    assigned = set()
    clusters = []
    for group in groups:
        sites = _region_positions(lattice.sites, index, group, "bath_clusters")
        if not sites:
            raise ValueError("Each group in bath_clusters must be nonempty.")
        if not assigned.isdisjoint(sites):
            raise ValueError("The groups in bath_clusters must be disjoint.")
        assigned.update(sites)
        clusters.append(tuple(sorted(sites)))
    return tuple(clusters)


def weighted_regions(lattice, cap, regions, *, split_components, conditional):
    """Use integer positions even for heterogeneous, unordered site labels."""
    index = {site: i for i, site in enumerate(lattice.sites)}
    if regions is None:
        cover = {frozenset(index[i] for i in region) for region in _automatic_cover(lattice, cap)}
    else:
        cover = {_region_positions(lattice.sites, index, r) for r in regions}
    if not cover or any(not r or len(r) > cap for r in cover):
        raise ValueError("Each region must contain 1 to core_size distinct sites.")
    if frozenset.union(*cover) != frozenset(index.values()):
        raise ValueError("The regions must cover every lattice site.")

    # Quimb counts subsets. Complete higher-order intersections explicitly.
    family = _intersection_closure(cover)
    links = [set() for _ in index]
    for a, b in lattice.edges:
        i, j = index[a], index[b]
        links[i].add(j)
        links[j].add(i)
    if conditional:
        # A shared exterior spin can mediate interactions across a gap.
        links = [row.union(*(links[j] for j in row)) for row in links]

    counts = Counter()
    for region, weight in gen_region_counts(family, autocomplete=False):
        # For a spin-flip symmetric product of components, ZZ and both
        # spectral transforms are block diagonal (Appendix C.3).
        pieces = _components(region, links) if split_components else (region,)
        for piece in pieces:
            counts[tuple(sorted(piece))] += weight
    return {r: counts[r] for r in sorted(counts) if counts[r]}
