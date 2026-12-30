"""Fixed-parent bath corrections for local Fermi-Hubbard observables."""

from math import comb

from pepsy._internal.validation import normalize_integer

from ._regions import _components


def parent_weights(lattice, parent, order, max_regions):
    """Collect Eqs. 10-11 by reachable subsystem before propagating any ket."""
    limit = normalize_integer(max_regions, name="max_regions")
    if limit < 1:
        raise ValueError("max_regions must be positive.")
    if not 0 <= order <= len(lattice.sites) - len(parent):
        raise ValueError("bath_order must be between zero and the number of bath sites.")
    positions = {site: i for i, site in enumerate(lattice.sites)}
    links = [set() for _ in positions]
    for left, right in lattice.edges:
        i, j = positions[left], positions[right]
        links[i].add(j)
        links[j].add(i)

    # At full order, all lower-order terms cancel. Components disjoint
    # from the parent have no effect on its observables at any order.
    reachable = set().union(
        *(
            component
            for component in _components(range(len(links)), links)
            if not parent.isdisjoint(component)
        )
    )
    if len(reachable) - len(parent) <= order:
        return {tuple(sorted(reachable)): 1}

    frontier = {parent}
    count = 1
    weights = {}
    for depth in range(order + 1):
        following = set()
        remaining = order - depth
        for region in sorted(frontier, key=lambda r: tuple(sorted(r))):
            boundary = set().union(*(links[i] for i in region)) - region
            # A disconnected bath site cancels with its omission in Eq. 10.
            # Thus the weight is the alternating sum of binomial(b, k)
            # through k=remaining, where b is the exterior boundary size.
            weight = (-1) ** remaining * comb(len(boundary) - 1, remaining)
            if weight:
                weights[tuple(sorted(region))] = weight
            if remaining:
                for i in boundary:
                    following.add(region | {i})
                    if count + len(following) > limit:
                        raise ValueError(f"Bath expansion exceeds max_regions={limit}.")
        count += len(following)
        frontier = following
    return weights
