"""Double-layer contractions for pruning and refitting real branching MPS."""
from dataclasses import dataclass

import numpy as np
from branching import compile_paths
from path_segments import Segments


@dataclass(frozen=True)
class FitStats:
    """Squared boundary errors refer to the normalized candidate MPS."""

    updates: int = 0
    before: float = 0.
    after: float = 0.


def _flat(cores, d):
    """Second sparse view, with the physical digit fused into the row."""
    return [c.reshape((c.shape[0] * d, -1)).tocsr() for c in cores]


def _right(x_flat, y, env):
    # sum_r X^r @ env @ Y^r.T
    return (y @ (x_flat @ env).reshape(-1, y.shape[1]).T).T


def _left(x, y_flat, env):
    # sum_r (X^r).T @ env @ Y^r
    d = y_flat.shape[0] // env.shape[1]
    block = (x.T @ env).reshape(d, -1, env.shape[1])
    return (y_flat.T @ block.transpose(2, 0, 1).reshape(y_flat.shape[0], -1)).T


def _suffixes(x_flat, y):
    right = [None] * len(y) + [np.ones((1, 1))]
    for i in reversed(range(len(y))):
        right[i] = _right(x_flat[i], y[i], right[i+1])
    return right


def _edges(graph, d):
    """Locate each free coefficient, excluding the vacuum and all routing edges."""
    groups = [[] for _ in graph.tails[:-1]]
    for key, _ in graph.paths:
        word = int(key)
        i = graph.pivots[word]
        prefix, suffix = divmod(word, d**(len(groups)-1-i))
        head, digit = divmod(prefix, d)
        groups[i].append((graph.tails[i][-head], digit, graph.tails[i+1][suffix], word))
    return groups


def _scores(target, flat, right, graph, d):
    """Exact squared Frobenius cost of deleting one weighted transition."""
    left = np.ones((1, 1))
    weights = dict(graph.paths)
    scores = {}
    for i, edges in enumerate(_edges(graph, d)):
        for a, _, b, word in edges:
            scores[word] = weights[word]**2 * left[a, a] * right[i+1][b, b]
        left = _left(target[i], flat[i], left)
    return scores


def _overlaps(left, y, right, rows, digits, cols, d):
    """Gather only the requested entries of L @ Y^r @ R.T."""
    block = (y.T @ left.T).reshape(d, -1, left.shape[0])
    return np.einsum("ij,ij->i", block[digits, :, rows], right[cols])


def _adjust(edges, x, y, lx, ly, rx, ry, d, weights):
    """A coordinate sweep on one core. Each step uses the updated residual."""
    rows, digits, cols = np.array([edge[:3] for edge in edges], dtype=int).T
    wanted = _overlaps(ly, y, ry, rows, digits, cols, d)
    current = _overlaps(lx, x, rx, rows, digits, cols, d)
    residual = wanted - current
    norm2 = lx[rows, rows] * rx[cols, cols]
    tol = 32 * np.finfo(float).eps * np.maximum(abs(wanted), abs(current))
    updates = 0
    # Work on fresh cores only. Cached keys must match their original data.
    for j, (a, digit, b, word) in enumerate(edges):
        if norm2[j] <= 0 or abs(residual[j]) <= tol[j]:
            continue
        old = weights[word]
        new = old + residual[j] / norm2[j]
        if not np.isfinite(new):
            raise FloatingPointError("Nonfinite transition weight in Gram refit")
        if new == old:
            continue
        weights[word] = new
        updates += 1
        # Only coordinates with the same physical digit can overlap.
        rest = slice(j + 1, None)
        residual[rest] -= ((new - old) * lx[rows[rest], a] * rx[cols[rest], b]
                           * (digits[rest] == digit))
    if updates:
        # Scatter once into existing CSR slots. A scalar sparse assignment
        # per weight would repeat index validation and structural checks.
        x[rows, digits * rx.shape[0] + cols] = [weights[e[3]] for e in edges]
    return updates


def _refit(cores, graph, target, target_flat, target_norm2, d):
    """One left-to-right least-squares sweep with fixed routes and no solve."""
    flat = _flat(cores, d)
    xx = _suffixes(flat, cores)
    xy = _suffixes(flat, target)
    before = target_norm2 + xx[0].item() - 2 * xy[0].item()
    lx = ly = np.ones((1, 1))
    weights = dict(graph.paths)
    updates = 0
    for i, edges in enumerate(_edges(graph, d)):
        if edges:
            updates += _adjust(edges, cores[i], target[i], lx, ly, xx[i+1], xy[i+1],
                               d, weights)
            flat[i] = cores[i].reshape((cores[i].shape[0] * d, -1)).tocsr()
        lx = _left(cores[i], flat[i], lx)
        ly = _left(cores[i], target_flat[i], ly)
    after = target_norm2 + lx.item() - 2 * ly.item()
    # Double-layer subtraction can lose tiny squared errors to roundoff.
    tol = 128 * len(cores) * np.finfo(float).eps * max(target_norm2, lx.item())
    if (not np.isfinite(before) or not np.isfinite(after)
            or after > before + tol or min(before, after) < -tol):
        raise FloatingPointError("Inconsistent Gram residual after refitting")
    return list(weights.items()), FitStats(updates, max(0., before), max(0., after))


def project(paths, width, d, k, chi, b, cache, ranking, refit):
    """Rank a finite pool, pack K including vacuum, then optionally redistribute."""
    graph = Segments()
    target, *_ = compile_paths(paths, width, d, None, len(paths)+1, graph)
    flat = _flat(target, d)
    right = _suffixes(flat, target)
    target_norm2 = right[0].item()
    if not np.isfinite(target_norm2):
        raise FloatingPointError("Nonfinite Gram norm in candidate pool")
    if ranking == "gram":
        scores = _scores(target, flat, right, graph, d)
        paths = sorted(paths, key=lambda p: (-scores[p[0]], p[0]))
    else:
        paths = graph.paths
    del right
    scratch = Segments() if refit else cache
    packed = compile_paths(paths[:k-1], width, d, chi, b, scratch, presorted=True)
    cores, kept, drops, cuts, rejected = packed
    stats = FitStats()
    if refit:
        if kept and len(kept) < len(paths):
            kept, stats = _refit(cores, scratch, target, flat, target_norm2, d)
        elif not kept:
            error = max(0., target_norm2 - 1.)
            stats = FitStats(before=error, after=error)
        # Replay the original packing order with the new coefficients. This
        # preserves all pivot choices and refreshes incremental cache keys.
        if cache is not None:
            cores, kept, *_ = compile_paths(kept, width, d, chi, b, cache, presorted=True)
    return cores, kept, drops, cuts, rejected, stats
