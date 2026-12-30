"""Deterministic block layouts for the three King benchmark geometries."""

from itertools import permutations, product

import numpy as np

from examples.ccs_annealing import load_instance


def default_blocks(name):
    """Spin numbers in MPS order. Only the dimer ordering is specified in full."""
    if name == "dimer":
        return [
            (a, a + 27) for x, y, z in product(range(3), repeat=3) for a in (x + 3 * y + 9 * z,)
        ]
    if name == "cylinder":
        return [
            tuple(range(row + i, row + j))
            for row in range(0, 64, 8)
            for i, j in ((0, 3), (3, 6), (6, 8))
        ]
    if name == "diamond":
        return [tuple(range(i, min(i + 3, 50))) for i in range(0, 50, 3)]
    raise ValueError(f"Unknown lattice {name}")


def _cut_cost(layouts, source, target, weights, n):
    """Sum squared crossing weights using two endpoint updates per edge."""
    count, width, _ = layouts.shape
    # The extra spin n pads short blocks and never occurs in an edge.
    position = np.empty((count, n + 1), dtype=int)
    position[np.arange(count)[:, None, None], layouts] = np.arange(width)[None, :, None]
    a, b = position[:, source], position[:, target]
    offset = np.arange(count)[:, None] * width
    values = np.broadcast_to(weights, a.shape).ravel()
    delta = np.bincount((offset + np.minimum(a, b)).ravel(), values, minlength=count * width)
    delta -= np.bincount((offset + np.maximum(a, b)).ravel(), values, minlength=count * width)
    cuts = np.cumsum(delta.reshape(count, width), axis=1)[:, :-1]
    return np.sum(cuts**2, axis=1)


def _insertions(width):
    """Move one intact block to every possible position."""
    for i in range(width):
        rest = list(range(width))
        rest.pop(i)
        for j in range(width):
            if i != j:
                yield rest[:j] + [i] + rest[j:]


def _ring_partitions(n):
    for start in range(8):
        ring = [(start + i) % 8 for i in range(8)]
        yield from permutations((ring[:3], ring[3:6], ring[6:] + [n]))


def _neighbors(name, layout, moves, rings, n):
    candidates = [layout[moves]]
    if name == "cylinder":
        # Each ring occupies three slots, possibly separated by other rings.
        for row in range(8):
            slots = np.flatnonzero(layout[:, 0] // 8 == row)
            trial = np.broadcast_to(layout, (len(rings), *layout.shape)).copy()
            trial[:, slots] = np.where(rings == n, n, rings + 8 * row)
            candidates.append(trial)
    elif name == "diamond":
        spins = layout.ravel()
        i, j = np.triu_indices(len(spins), 1)
        valid = (spins[i] != n) & (spins[j] != n) & (i // 3 != j // 3)
        i, j = i[valid], j[valid]
        trial = np.tile(spins, (len(i), 1))
        k = np.arange(len(i))
        trial[k, i], trial[k, j] = spins[j], spins[i]
        candidates.append(trial.reshape(-1, *layout.shape))
    return np.concatenate(candidates)


def balanced_blocks(data, name, seed, *, ring_search=False):
    """Reduce crossing weight, optionally refining all eight cylinder offsets."""
    if ring_search and name != "cylinder":
        raise ValueError("Ring search requires a cylinder.")
    blocks = default_blocks(name)
    lattice, bonds = load_instance(data, name, seed)
    index = {site: i for i, site in enumerate(lattice.sites)}
    edges = [(index[a], index[b]) for a, b in lattice.edges]
    weights = np.asarray(bonds)
    if (
        weights.shape != (len(edges),)
        or not np.isrealobj(weights)
        or not np.isfinite(weights).all()
    ):
        raise ValueError("Expected a finite real coupling for each edge.")
    if not edges:
        return list(map(list, blocks))
    source, target = np.asarray(edges).T
    weights = np.abs(weights.astype(float))
    n = len(index)
    initial = np.full((len(blocks), 3), n, dtype=int)
    for i, group in enumerate(blocks):
        initial[i, : len(group)] = group
    starts = [initial]
    if ring_search:
        # Moving one ring at a time can miss joint improvements on adjacent
        # rings. Include the original start first so ties keep its layout.
        spins = initial != n
        for shift in range(1, 8):
            rotated = initial.copy()
            rotated[spins] = initial[spins] // 8 * 8 + (initial[spins] + shift) % 8
            starts.append(rotated)
    if name == "diamond":
        graph = np.zeros((n, n))
        graph[source, target] = graph[target, source] = weights
        values, vectors = np.linalg.eigh(np.diag(graph.sum(axis=1)) - graph)
        # A disconnected graph or repeated eigenvalue gives no unique direction.
        if min(values[1], values[2] - values[1]) > 1e-12 * values[-1]:
            direction = vectors[:, 1].round(12)
            # Sort both signs so a tied set keeps spin order in either orientation.
            order = min(tuple(np.argsort(v, kind="stable")) for v in (direction, -direction))
            spectral = initial.copy()
            spectral[spectral != n] = order
            starts.append(spectral)

    moves = np.array(list(_insertions(len(blocks))))
    rings = np.array(list(_ring_partitions(n))) if name == "cylinder" else None

    def refine(layout):
        cost = _cut_cost(layout[None], source, target, weights, n)[0]
        for _ in range(100):
            trials = _neighbors(name, layout, moves, rings, n)
            costs = _cut_cost(trials, source, target, weights, n)
            best = costs.argmin()
            if costs[best] >= cost - 1e-10:
                break
            cost, layout = costs[best], trials[best]
        return cost, layout

    _, layout = min(map(refine, starts), key=lambda item: item[0])
    return [row[row != n].tolist() for row in layout]
