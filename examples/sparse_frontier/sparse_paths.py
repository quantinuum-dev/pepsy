"""SVD-free BP frontier. Sparse path cores and bounded prefix projection.

This prototype specializes to strictly positive, pairwise, open NumPy grids
with one tensor per site and equal bond dimensions. Local replacements only.
"""
from bisect import bisect_right
from dataclasses import dataclass
from itertools import permutations
from math import fsum, log10
from numbers import Integral

import numpy as np
from bp_basis import gauges, solve
from scipy.sparse import csr_matrix, eye

from pepsy.boundary import FrontierOptimizer


def _positive(n, name):
    if isinstance(n, bool) or not isinstance(n, Integral) or n < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(n)


def _coords(tn):
    coords = {}
    for pos in tn.gen_site_coos():
        ids = tn.tag_map[tn.site_tag(*pos)]
        if len(ids) != 1 or len(pos) not in (2, 3):
            raise ValueError("Expected one tensor per 2D or 3D site")
        coords[next(iter(ids))] = pos
    if len(coords) != tn.num_tensors:
        raise ValueError("Every tensor must have one site")
    return coords


def _check(tn):
    if any(len(tids) != 2 for tids in tn.ind_map.values()):
        raise ValueError("Only closed pairwise networks are supported")
    dims = set(tn.ind_sizes().values())
    if len(dims) != 1 or min(dims) < 2:
        raise ValueError("Expected a common bond dimension >= 2")
    for t in tn.tensors:
        if (len(t.inds) != len(set(t.inds)) or not isinstance(t.data, np.ndarray)
                or t.data.dtype.kind not in "iuf" or not np.isfinite(t.data).all()
                or not (t.data > 0).all()):
            raise ValueError("Expected strictly positive real NumPy arrays without traces")
    return int(dims.pop())


@dataclass(frozen=True)
class Move:
    tid: int
    left: int
    old: int
    new: int
    before: int
    sources: np.ndarray
    targets: np.ndarray
    axes: tuple


def _routing(old, new, inds, d):
    """Map only the replaced window. Spectator legs pass through unchanged."""
    incoming = tuple(x for x in old if x in inds)
    fresh = tuple(x for x in new if x in inds)
    axes = tuple(inds.index(x) for x in incoming + fresh)
    assert len(axes) == len(inds)
    x = np.arange(d**len(old))
    y = np.arange(d**len(fresh))
    def digit(code, seq, leg):
        return code // (d**(len(seq) - 1 - seq.index(leg))) % d
    src = np.zeros_like(x)
    dst = np.zeros((len(x), len(y)), dtype=np.intp)
    for leg in incoming:
        src = src * d + digit(x, old, leg)
    for leg in new:
        dst *= d
        dst += digit(y, fresh, leg) if leg in fresh else digit(x, old, leg)[:, None]
    return src, dst, axes


def _layout(tn, order, axis):
    coords = _coords(tn)
    midpoint = {ix: tuple(a + b for a, b in zip(coords[i], coords[j], strict=True))
                for ix, (i, j) in tn.ind_map.items()}
    cut, before = [], []
    for tid in order:
        inds = tn.tensor_map[tid].inds
        cut = [x for x in cut if x not in inds] + [x for x in inds if x not in cut]
        ax = axis
        if ax == "spatial":
            ax = int(np.argmax(np.ptp([midpoint[x] for x in cut], axis=0))) if cut else 0
        axes = ax if isinstance(ax, tuple) else (ax, 1 - ax)
        after = sorted(cut, key=lambda x: tuple(midpoint[x][i] for i in axes))
        left = 0
        stop = min(len(before), len(after))
        while left < stop and before[left] == after[left]:
            left += 1
        right = 0
        while left + right < stop and before[-right-1] == after[-right-1]:
            right += 1
        yield (tid, left, before[left:len(before)-right], after[left:len(after)-right], len(before))
        before = after
    assert not before


def _width_cost(layout):
    widths = [max(len(old), len(new)) for _, _, old, new, _ in layout]
    return max(widths), sum(widths)


def _geometry(tn, order, axis, d, window):
    ndim = len(next(iter(_coords(tn).values())))
    if ndim == 3:
        axes = list(permutations(range(3)))
        if axis == "auto":
            layout = min((list(_layout(tn, order, a)) for a in axes), key=_width_cost)
        elif axis in axes:
            layout = list(_layout(tn, order, axis))
        else:
            raise ValueError("Choose 'auto' or a permutation of (0, 1, 2) for a 3D cut")
    elif axis == "auto":
        # A fixed axis can prevent the early part of a growing cut flipping.
        options = [list(_layout(tn, order, a)) for a in ("spatial", 0, 1)]
        layout = min(options, key=_width_cost)
    elif axis in ("spatial", 0, 1):
        layout = list(_layout(tn, order, axis))
    else:
        raise ValueError("axis must be 'auto', 'spatial', 0 or 1")
    if _width_cost(layout)[0] > window:
        raise ValueError("Nonlocal sweep. Supply a more local order or change the cut axis")
    return [Move(tid, left, len(old), len(new), width,
                 *_routing(old, new, tn.tensor_map[tid].inds, d))
            for tid, left, old, new, width in layout]


def _cores(paths, width, d, cache=None):
    """Compile sparse interval weights into cores, sharing identical tails.

    A row is the left state. Columns combine the emitted digit and right state.
    Only the idle state branches. Each unfinished path emits its next digit
    deterministically and returns to idle when its remaining key reaches zero.
    """
    powers = [d**j for j in range(width)]
    starts = [[] for _ in range(width)]
    for code, coefficient in paths:
        key = int(code)
        starts[width - bisect_right(powers, key)].append((key, coefficient))
    cores = []
    pending = {0: 0}
    if cache is not None:
        previous, cache.matrices = cache.matrices, {}
        cache.tails = [pending]
        cache.reused = 0
    for entries, place in zip(starts, reversed(powers), strict=True):
        nxt = {0: 0}
        symbols, cols, data = [0], [0], [1.]
        for key, value in entries:
            symbol, tail = divmod(key, place)
            symbols.append(symbol)
            cols.append(nxt.setdefault(tail, len(nxt)))
            data.append(value)
        for key in pending:
            if key:
                symbol, tail = divmod(key, place)
                symbols.append(symbol)
                cols.append(nxt.setdefault(tail, len(nxt)))
                data.append(1.)
        # CSR row 0 has the idle transition plus all local starts. Every
        # remaining row has exactly one unit entry, already in row order.
        # An interval crossing the changed window can affect a distant core.
        # Reuse a CSR object only if all its local transitions still match.
        if cache is not None:
            key = (len(pending), len(nxt), tuple(symbols), tuple(cols),
                   tuple(data[1:len(entries) + 1]))
            cache.tails.append(nxt)
            if key in previous:
                cache.reused += 1
                cache.matrices[key] = previous[key]
                cores.append(previous[key])
                pending = nxt
                continue
        indptr = np.arange(len(pending) + 1, dtype=np.int32)
        indptr[1:] += len(entries)
        index = np.asarray(symbols, dtype=np.int32) * len(nxt) + cols
        cores.append(csr_matrix((data, index, indptr), shape=(len(pending), d*len(nxt))))
        if cache is not None:
            cache.matrices[key] = cores[-1]
        pending = nxt
    assert len(pending) == 1
    return cores


def _replace(cores, move, kernel, d):
    """Fuse only the touched cores and apply the site to their physical legs."""
    a, b = move.left, move.left + move.old
    nleft = cores[a].shape[0] if a < len(cores) else 1
    nright = cores[b].shape[0] if b < len(cores) else 1
    if move.old:
        block = cores[a]
        for core in cores[a+1:b]:
            block = block.reshape((-1, core.shape[0])).tocsr() @ core
        block = block.reshape((nleft, -1)).tocoo()
    else:
        block = eye(nleft, format="coo")
    physical, state = divmod(block.col, nright)
    cols = move.targets[physical] * nright + state[:, None]
    vals = kernel[move.sources[physical]] * block.data[:, None]
    row = np.repeat(block.row, kernel.shape[1])
    updated = csr_matrix((vals.ravel(), (row, cols.ravel())),
                         shape=(nleft, d**move.new * nright))
    updated.eliminate_zeros()
    peak = len(row)
    if move.new:
        # Carry the remaining *local* output digits on a temporary bond.
        # Identity cores just release one digit at each subsequent site.
        middle = [updated]
        for j in range(move.new-1, 0, -1):
            middle.append(eye(d**j * nright, format="csr"))
        return cores[:a] + middle + cores[b:], None, peak
    if b < len(cores):
        return cores[:a] + [updated @ cores[b]] + cores[b+1:], None, peak
    if a:
        prev = cores[a-1]
        link = prev.reshape((-1, nleft)).tocsr() @ updated
        return cores[:a-1] + [link.reshape((prev.shape[0], -1)).tocsr()], None, peak
    return [], float(updated[0, 0]), peak


def _environments(cores, d):
    """Vacuum contractions and bounds on every possible nonzero extension."""
    width = len(cores)
    left = [np.zeros(cores[0].shape[0])]
    left[0][0] = 1.
    routes = []
    for core in cores:
        nl, nd = core.shape
        nr = nd // d
        # Use the same sparse edges for both directions. No separate
        # matrix reshapes or products over the exponentially many labels.
        src = np.repeat(np.arange(nl), np.diff(core.indptr))
        digit, dst = divmod(core.indices, nr)
        live = digit == 0
        left.append(np.bincount(dst[live], weights=core.data[live] * left[-1][src[live]],
                                minlength=nr))
        routes.append((src * d + digit, dst))
    zero = float(left[-1][0])
    if not np.isfinite(zero) or zero == 0.:
        raise FloatingPointError("Connected path projection requires a finite nonzero vacuum")
    # A terminal nonidle state has exactly one deterministic, nonempty
    # continuation in the unchanged suffix. Its coefficient is its weight.
    idle = np.zeros(cores[-1].shape[1] // d)
    idle[0] = 1.
    right = [None]*width + [idle]
    bound = [None]*width + [1. - idle]
    for i in reversed(range(width)):
        src, dst = routes[i]
        data = cores[i].data
        n = cores[i].shape[0] * d
        ending = np.bincount(src, weights=data * right[i+1][dst], minlength=n).reshape(-1, d)
        right[i] = ending[:, 0]
        # For nonzero emissions, subtract the disconnected continuation.
        # A coefficient can end now or later. Bound both with the triangle
        # inequality, including the subtracted vacuum prefix.
        tail = np.bincount(src, weights=abs(data) * bound[i+1][dst], minlength=n).reshape(-1, d)
        amplification = abs(left[i+1]) @ bound[i+1] / abs(zero)
        tail[:, 1:] += abs(ending[:, 1:]) * amplification
        tail[:, 1:] = np.maximum(tail[:, 1:], abs(ending[:, 1:]))
        bound[i] = tail.max(axis=1)
    return zero, left, right, bound


@dataclass(frozen=True)
class PathStats:
    width: int
    retained: int
    transitions: int
    peak_states: int
    local_terms: int
    scored: int
    pending: int
    beam_dropped: int
    unresolved: bool
    projected: int
    reused: int


def _compress(cores, d, k, beam):
    """Stream connected coefficients. Never expand the complete physical cut."""
    zero, left, right, bound = _environments(cores, d)
    width = len(cores)
    # Words are sparse integer keys. Use Python integers for very wide cuts.
    dtype = object if d**width > np.iinfo(np.int64).max else np.int64
    keys = np.zeros(1, dtype=dtype)
    vectors = np.ones((1, 1))
    best_keys = keys[:0]
    best = np.empty(0)
    scored = dropped = pending = 0
    floor = discarded = 0.
    for i, core in enumerate(cores):
        if len(keys) == 0 or k == 1:
            break
        block = (core.T @ vectors.T).T.reshape(len(keys), d, -1)
        coeff = block[:, 1:] @ right[i+1]
        scored += coeff.size
        place = d**(width-1-i)
        rows, sym = np.nonzero((abs(coeff) >= floor) & (coeff != 0))
        if len(rows):
            codes = keys[rows] + (sym.astype(dtype) + 1) * place
            pool = np.concatenate((best, coeff[rows, sym]))
            words = np.concatenate((best_keys, codes))
            chosen = np.lexsort((words, -abs(pool)))[:k-1]
            best, best_keys = pool[chosen], words[chosen]
            if len(best) == k-1:
                floor = abs(best[-1])
        if i == width - 1:
            break
        # r -> r - (r @ zero_suffix) * zero_prefix / T(0).
        # Paths closed here cannot be counted again in longer coefficients.
        block[:, 1:] -= coeff[:, :, None] * (left[i+1] / zero)
        flat = block.reshape(len(keys) * d, -1)
        potential = abs(flat) @ bound[i+1]
        keep = np.flatnonzero((potential > 0.) & (potential >= floor))
        # Reserve the idle prefix for intervals starting at later sites.
        if len(keep) > beam:
            ranked = np.argsort(-potential[keep], kind="stable")
            if keys[0] == 0 and keep[0] == 0:
                ranked = np.r_[0, ranked[ranked != 0]]
            dropped += len(keep) - beam
            discarded = max(discarded, float(potential[keep[ranked[beam:]]].max()))
            keep = np.sort(keep[ranked[:beam]])
        pending = max(pending, len(keep))
        keys = keys[keep // d] + (keep % d).astype(dtype) * place
        vectors = flat[keep]
    paths = list(zip(best_keys, best / zero, strict=True))
    return zero, paths, scored, pending, dropped, bool(dropped and discarded >= floor)


class SparsePathPlan:
    """Reusable geometry for positive flat 2D and 3D grids.

    K counts the protected all-zero weight. Beam bounds pending prefixes.
    If no order is supplied, Cotengra searches for a single-site sweep.
    """

    def __init__(self, tn, *, k, beam=None, order=None, axis="auto",
                 max_window=4, max_repeats=32):
        self.d = _check(tn)
        self.k = _positive(k, "k")
        self.beam = _positive(self.k if beam is None else beam, "beam")
        self.max_window = _positive(max_window, "max_window")
        if order is None:
            opt = FrontierOptimizer(max_states=self.k, max_repeats=max_repeats)
            tree = tn.contraction_tree(optimize=opt, output_inds=())
            ids = tuple(tn.tensor_map)
            order = tuple(ids[i] for i in tree.frontier_order) if len(ids) > 2 else ids
        self.order = tuple(order)
        if len(self.order) != tn.num_tensors or set(self.order) != set(tn.tensor_map):
            raise ValueError("Order must contain every tensor id exactly once")
        self.layout = _geometry(tn, self.order, axis, self.d, self.max_window)
        self.topology = self._signature(tn)

    @staticmethod
    def _signature(tn):
        # Relabel edges by endpoint pair plus axis, so new bond names can reuse a plan.
        def pins(tid, tensor):
            return tuple((other, tn.tensor_map[other].inds.index(ix))
                         for ix in tensor.inds for other in tn.ind_map[ix] if other != tid)
        return {tid: pins(tid, t) for tid, t in tn.tensor_map.items()}

    def contract(self, tn, *, messages=None, return_report=False, strip_exponent=False,
                 incremental=False):
        """Sweep once, optionally reprojecting only the affected interval.

        Incremental mode carries paths crossing either interface and reuses
        identical sparse cores from the previous step. The global K limit
        still applies. A finite beam can change either mode's selection.
        Inspect each report's unresolved flag when comparing sweeps.
        """
        if _check(tn) != self.d or self._signature(tn) != self.topology:
            raise ValueError("The ordered operand topology changed")
        if messages is None:
            messages = solve(tn).messages
        if incremental:
            from path_segments import Segments
            cache = Segments()
        else:
            cache = None
        frames = gauges(tn, messages)
        scales = [float(tn.exponent)]
        cores, stats, sign = [], [], 1.
        for move in self.layout:
            tensor = tn.tensor_map[move.tid]
            a = np.asarray(tensor.data, dtype=float)
            for ix in tensor.inds:
                a = np.tensordot(a, frames[ix, move.tid], axes=(0, 0))
            mat = a.transpose(move.axes).reshape((-1, move.targets.shape[1]))
            cores, scalar, terms = _replace(cores, move, mat, self.d)
            width = len(cores)
            projected, reused = width, 0
            if scalar is None:
                if incremental:
                    scalar, paths, scored, active, dropped, unresolved, projected = cache.update(
                        cores, move, self.d, self.k, self.beam, _environments)
                else:
                    scalar, paths, scored, active, dropped, unresolved = _compress(
                        cores, self.d, self.k, self.beam)
                cores = _cores(paths, width, self.d, cache)
                if incremental:
                    reused = cache.reused
            else:
                paths, scored, active, dropped, unresolved = [], 0, 0, 0, False
                if incremental:
                    cache = Segments()
            if not np.isfinite(scalar) or scalar == 0:
                raise FloatingPointError("Nonfinite or zero intermediate normalization")
            scales.append(log10(abs(scalar)))
            sign *= np.sign(scalar)
            if return_report:
                stats.append(PathStats(width, len(paths) + 1, sum(c.nnz for c in cores),
                                       max((c.shape[0] for c in cores), default=1),
                                       terms, scored, active, dropped, unresolved, projected, reused))
        assert not cores
        exponent = fsum(scales)
        value = (sign, exponent) if strip_exponent else sign * 10.**exponent
        return (value, stats) if return_report else value
