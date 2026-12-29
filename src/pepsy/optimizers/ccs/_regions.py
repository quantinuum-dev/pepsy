"""Rectangle covers, intersection counts and independent components."""

from collections import Counter
from itertools import product

from quimb.tensor.belief_propagation.regions import gen_region_counts

from pepsy.bp.cluster import _intersection_closure


def _intervals(n, width, cyclic):
    if width == n:
        yield range(n)
    else:
        for start in range(n if cyclic else n - width + 1):
            yield tuple((start + k) % n for k in range(width))


def _automatic_cover(lattice, cap):
    """Generate only maximal intervals or boxes, adding their overlaps below."""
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


def weighted_regions(lattice, cap, regions, *, split_components, conditional):
    """Use integer positions even for heterogeneous, unordered site labels."""
    index = {site: i for i, site in enumerate(lattice.sites)}
    if regions is None:
        regions = _automatic_cover(lattice, cap)
    try:
        cover = {frozenset(index[i] for i in region) for region in regions}
    except KeyError as exc:
        raise ValueError(f"Unknown site in regions: {exc}") from exc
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
