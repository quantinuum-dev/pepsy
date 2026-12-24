"""SVD-free BP frontier. Sparse path cores and bounded prefix projection.

This prototype specializes to positive real or complex pairwise NumPy grids
with one tensor per site and equal bond dimensions. Local replacements only.
"""
from bisect import bisect_right
from dataclasses import dataclass
from itertools import permutations
from math import fsum, log10
from numbers import Integral

import numpy as np
from bp_basis import gauges, solve, weighted_sum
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
                or t.data.dtype.kind not in "iufc" or not np.isfinite(t.data).all()
                or (not np.iscomplexobj(t.data) and not (t.data > 0).all())):
            raise ValueError("Expected positive real or complex NumPy arrays without traces")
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


def _cut_sorter(tn, axis):
    """Use the same digit order on a cut reached from either direction."""
    coords = _coords(tn)
    midpoint = {ix: tuple(a + b for a, b in zip(coords[i], coords[j], strict=True))
                for ix, (i, j) in tn.ind_map.items()}

    def sort(cut):
        ax = axis
        if ax == "spatial":
            ax = int(np.argmax(np.ptp([midpoint[x] for x in cut], axis=0))) if cut else 0
        axes = ax if isinstance(ax, tuple) else (ax, 1 - ax)
        return sorted(cut, key=lambda x: tuple(midpoint[x][i] for i in axes))
    return sort


def _layout(tn, order, axis):
    sort = _cut_sorter(tn, axis)
    cut, before = [], []
    for tid in order:
        inds = tn.tensor_map[tid].inds
        cut = [x for x in cut if x not in inds] + [x for x in inds if x not in cut]
        after = sort(cut)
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
        if axis != "auto" and axis not in axes:
            raise ValueError("Choose 'auto' or a permutation of (0, 1, 2) for a 3D cut")
    else:
        # A fixed axis can prevent the early part of a growing cut flipping.
        axes = ("spatial", 0, 1)
        if axis != "auto" and axis not in axes:
            raise ValueError("axis must be 'auto', 'spatial', 0 or 1")
    options = ((a, list(_layout(tn, order, a))) for a in (axes if axis == "auto" else (axis,)))
    axis, layout = min(options, key=lambda item: _width_cost(item[1]))
    if _width_cost(layout)[0] > window:
        raise ValueError("Nonlocal sweep. Supply a more local order or change the cut axis")
    moves = [Move(tid, left, len(old), len(new), width,
                  *_routing(old, new, tn.tensor_map[tid].inds, d))
             for tid, left, old, new, width in layout]
    return axis, moves


def _cap_states(paths, width, d, chi):
    """Greedily project each virtual bond using absolute path weights.

    A nonidle state is the unconsumed suffix of every interval reaching
    that state. Its deterministic continuation returns to idle at 'end'.
    Rank the entire group by its left mass times the idle mass after end.
    Deleting a state deletes every start leading to it, including paths
    that began outside the latest edit. Never delete the idle state.
    """
    if chi is None or len(paths) < chi or width < 2:
        return paths, 0
    powers = [d**i for i in range(width)]
    starts = [[] for _ in range(width)]
    for j, (word, weight) in enumerate(paths):
        code = int(word)
        if code <= 0:
            raise ValueError("The vacuum is implicit and cannot be an interval")
        start = width - bisect_right(powers, code)
        end = width
        digits = code
        while digits % d == 0:
            digits //= d
            end -= 1
        starts[start].append((j, code, float(abs(weight)), end))

    # Every future interval starts strictly to the right of a cut already
    # pruned. Thus these right environments remain valid during the pass.
    right = [1.] * (width + 1)
    for i in reversed(range(width)):
        right[i] = right[i+1] + sum(w * right[e] for _, _, w, e in starts[i])
    if not np.isfinite(right[0]):
        raise FloatingPointError("Nonfinite absolute path mass in chi selection")

    left = 1.
    alive = [True] * len(paths)
    pending = {}
    cuts = 0
    for i, place in enumerate(reversed(powers)):
        if place == 1:
            break
        following = {}
        completed = 0.
        for tail, (mass, end, members) in pending.items():
            key = tail % place
            if not key:
                completed += mass
            elif key in following:
                other, _, ids = following[key]
                ids.extend(members)
                following[key] = (other + mass, end, ids)
            else:
                following[key] = (mass, end, members)
        for j, code, weight, end in starts[i]:
            key = code % place
            if not key:
                completed += weight * left
            else:
                mass, _, members = following.get(key, (0., end, []))
                members.append(j)
                following[key] = (mass + weight * left, end, members)
        if len(following) >= chi:
            cuts += 1
            ranked = sorted(following, key=lambda key: (
                -following[key][0] * right[following[key][1]], key))
            for tail in ranked[chi-1:]:
                for j in following.pop(tail)[2]:
                    alive[j] = False
        left += completed
        pending = following

    if not cuts:
        return paths, 0
    return [p for j, p in enumerate(paths) if alive[j]], cuts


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
    return [], updated[0, 0].item(), peak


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
        left.append(weighted_sum(dst[live], core.data[live] * left[-1][src[live]], nr))
        routes.append((src * d + digit, dst))
    zero = left[-1][0].item()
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
        ending = weighted_sum(src, data * right[i+1][dst], n).reshape(-1, d)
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
    chi_dropped: int
    chi_cuts: int
    branch_dropped: int
    max_outgoing: int
    branching_rows: int
    pool_dropped: int = 0
    refit_updates: int = 0
    error2_before: float = 0.
    error2_after: float = 0.


def _compress(cores, d, k, beam):
    """Stream connected coefficients. Never expand the complete physical cut."""
    zero, left, right, bound = _environments(cores, d)
    width = len(cores)
    # Words are sparse integer keys. Use Python integers for very wide cuts.
    dtype = object if d**width > np.iinfo(np.int64).max else np.int64
    keys = np.zeros(1, dtype=dtype)
    vectors = np.ones((1, 1), dtype=np.result_type(zero, float))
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


def _reference_word(cores, d):
    """Pick a live reference using the actual boundary, without a dense cut."""
    # Start with a uniform product on the suffix. Greedily fix a digit
    # from the left, then improve each digit against the chosen neighbors.
    suffix = [None] * len(cores) + [np.ones(1)]
    for i in reversed(range(len(cores))):
        suffix[i] = cores[i] @ np.tile(suffix[i+1], d)
    left = [np.ones(1)]
    for i, core in enumerate(cores):
        block = (core.T @ left[-1]).reshape(d, -1)
        left.append(block[np.argmax(abs(block @ suffix[i+1]))])
    right = np.ones(1)
    word = 0
    for i in reversed(range(len(cores))):
        core = cores[i]
        block = (core.T @ left[i]).reshape(d, -1)
        digit = int(np.argmax(abs(block @ right)))
        word += digit * d**(len(cores)-i-1)
        one = np.zeros((d, len(right)), dtype=right.dtype)
        one[digit] = right
        right = core @ one.ravel()
    return word


def _swap_reference(cores, d, word):
    """Exchange one assignment with the vacuum by independent digit swaps."""
    result = list(cores)
    for i in reversed(range(len(cores))):
        word, digit = divmod(word, d)
        if digit:
            nr = cores[i].shape[1] // d
            indices = np.arange(d * nr).reshape(d, nr)
            indices[[0, digit]] = indices[[digit, 0]]
            result[i] = cores[i][:, indices.ravel()]
    if word:
        raise ValueError("Reference assignment exceeds the boundary")
    return result


def _site_array(tn, tid, frames):
    """Rotate once per site when several candidate orders share the same frames."""
    tensor = tn.tensor_map[tid]
    a = np.asarray(tensor.data, dtype=np.result_type(tensor.data, float))
    if frames is not None:
        for ix in tensor.inds:
            a = np.tensordot(a, frames[ix, tid], axes=(0, 0))
    return a


def _kernel(tn, move, frames):
    """Apply the same BP frames and leg ordering in both sparse representations."""
    a = _site_array(tn, move.tid, frames)
    return a.transpose(move.axes).reshape((-1, move.targets.shape[1]))


class SparsePathPlan:
    """Reusable geometry for positive real or complex flat 2D and 3D grids.

    K counts the protected all-zero weight. Beam bounds pending prefixes.
    Optional chi caps retained states per virtual bond, including idle.
    Set b to use branching prefix states and limit the number of outgoing
    transitions per retained row, including the idle self-loop. With b=None
    use the original deterministic suffixes and absolute state pruning.
    This extra projection follows K selection and does not cap workspace.
    With branching, candidate_k sets the initial magnitude pool, including
    vacuum. ranking="gram" scores individual deletions in that pool before
    K selection. refit=True adjusts retained weights against the same pool.
    If no order is supplied, Cotengra searches for a single-site sweep.
    """

    def __init__(self, tn, *, k, chi=None, b=None, beam=None, order=None, axis="auto",
                 max_window=4, max_repeats=32, candidate_k=None, ranking="magnitude",
                 refit=False):
        self.d = _check(tn)
        self.k = _positive(k, "k")
        self.chi = None if chi is None else _positive(chi, "chi")
        self.b = None if b is None else _positive(b, "b")
        if ranking not in ("magnitude", "gram"):
            raise ValueError("ranking must be 'magnitude' or 'gram'")
        if not isinstance(refit, bool):
            raise ValueError("refit must be a boolean")
        if self.b is None and (ranking == "gram" or refit or candidate_k is not None):
            raise ValueError("Gram options and candidate_k require a branching cap b")
        self.ranking, self.refit = ranking, refit
        self.candidate_k = self.k if candidate_k is None else _positive(candidate_k, "candidate_k")
        if self.candidate_k < self.k:
            raise ValueError("candidate_k must be at least k")
        self.beam = _positive(self.candidate_k if beam is None else beam, "beam")
        self.max_window = _positive(max_window, "max_window")
        if order is None:
            opt = FrontierOptimizer(max_states=self.k, max_repeats=max_repeats)
            tree = tn.contraction_tree(optimize=opt, output_inds=())
            ids = tuple(tn.tensor_map)
            order = tuple(ids[i] for i in tree.frontier_order) if len(ids) > 2 else ids
        self.order = tuple(order)
        if len(self.order) != tn.num_tensors or set(self.order) != set(tn.tensor_map):
            raise ValueError("Order must contain every tensor id exactly once")
        self.axis, self.layout = _geometry(tn, self.order, axis, self.d, self.max_window)
        self.topology = self._signature(tn)

    @staticmethod
    def _signature(tn):
        # Relabel edges by endpoint pair plus axis, so new bond names can reuse a plan.
        def pins(tid, tensor):
            return tuple((other, tn.tensor_map[other].inds.index(ix))
                         for ix in tensor.inds for other in tn.ind_map[ix] if other != tid)
        return {tid: pins(tid, t) for tid, t in tn.tensor_map.items()}

    def contract(self, tn, *, messages=None, return_report=False, strip_exponent=False,
                 incremental=False, basis="bp", pivot=False):
        """Sweep once, optionally reprojecting only the affected interval.

        Incremental mode carries paths crossing either interface and reuses
        identical sparse cores from the previous step. The global K limit
        still applies. A finite beam can change either mode's selection.
        Inspect each report's unresolved flag when comparing sweeps.
        With basis="original" skip the BP transform. Optional pivoting
        chooses a new reference at each step and requires full projection.
        """
        if _check(tn) != self.d or self._signature(tn) != self.topology:
            raise ValueError("The ordered operand topology changed")
        if basis not in ("bp", "original") or (basis == "original" and messages is not None):
            raise ValueError("Choose bp or original basis. Only bp accepts messages.")
        if pivot and incremental:
            raise ValueError("Pivoting requires full projection")
        if (self.ranking == "gram" or self.refit) and any(np.iscomplexobj(x) for x in tn.arrays):
            raise ValueError("Gram ranking and refitting require real tensors")
        if messages is None and basis == "bp":
            messages = solve(tn).messages
        if incremental:
            from path_segments import Segments
            cache = Segments()
        else:
            cache = None
        frames = gauges(tn, messages) if basis == "bp" else None
        scales = [float(tn.exponent)]
        cores, stats, sign = [], [], 1.
        for move in self.layout:
            mat = _kernel(tn, move, frames)
            cores, scalar, terms = _replace(cores, move, mat, self.d)
            width = len(cores)
            projected, reused = width, 0
            chi_dropped = chi_cuts = branch_dropped = 0
            pool_dropped = refit_updates = 0
            error2_before = error2_after = 0.
            if scalar is None:
                if pivot:
                    word = _reference_word(cores, self.d)
                    cores = _swap_reference(cores, self.d, word)
                if incremental:
                    scalar, paths, scored, active, dropped, unresolved, projected = cache.update(
                        cores, move, self.d, self.candidate_k, self.beam, _environments)
                else:
                    scalar, paths, scored, active, dropped, unresolved = _compress(
                        cores, self.d, self.candidate_k, self.beam)
                pool_dropped = max(0, len(paths) + 1 - self.k)
                if self.ranking == "gram" or self.refit:
                    from gram import project
                    cores, paths, chi_dropped, chi_cuts, branch_dropped, fit = project(
                        paths, width, self.d, self.k, self.chi, self.b, cache,
                        self.ranking, self.refit)
                    refit_updates = fit.updates
                    error2_before, error2_after = fit.before, fit.after
                elif self.b is not None:
                    from branching import compile_paths
                    cores, paths, chi_dropped, chi_cuts, branch_dropped = compile_paths(
                        paths[:self.k-1], width, self.d, self.chi, self.b, cache)
                else:
                    if self.chi is not None:
                        count = len(paths)
                        paths, chi_cuts = _cap_states(paths, width, self.d, self.chi)
                        chi_dropped = count - len(paths)
                        if incremental:
                            cache.paths = paths
                    cores = _cores(paths, width, self.d, cache)
                if incremental:
                    reused = cache.reused
                if pivot:
                    cores = _swap_reference(cores, self.d, word)
            else:
                paths, scored, active, dropped, unresolved = [], 0, 0, 0, False
                if incremental:
                    cache = Segments()
            if not np.isfinite(scalar) or scalar == 0:
                raise FloatingPointError("Nonfinite or zero intermediate normalization")
            scales.append(log10(abs(scalar)))
            sign *= scalar / abs(scalar)
            if return_report:
                degrees = [np.diff(c.indptr) for c in cores]
                stats.append(PathStats(width, len(paths) + 1, sum(c.nnz for c in cores),
                                       max((c.shape[0] for c in cores), default=1),
                                       terms, scored, active, dropped, unresolved, projected, reused,
                                       chi_dropped, chi_cuts, branch_dropped,
                                       max((int(x.max()) for x in degrees), default=0),
                                       sum(np.count_nonzero(x[1:] > 1) for x in degrees),
                                       pool_dropped, refit_updates, error2_before, error2_after))
        assert not cores
        exponent = fsum(scales)
        value = (sign, exponent) if strip_exponent else sign * 10.**exponent
        return (value, stats) if return_report else value
