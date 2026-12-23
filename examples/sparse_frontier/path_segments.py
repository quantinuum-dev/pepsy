"""Incremental connected-coefficient projection for sparse BP paths."""
import numpy as np
from bp_basis import weighted_sum


def _zero(core, d, vector, backward):
    """One zero-symbol transfer, including states on paths crossing the edit."""
    nl, nd = core.shape
    nr = nd // d
    rows = np.repeat(np.arange(nl), np.diff(core.indptr))
    mask = core.indices < nr
    rows, cols = rows[mask], core.indices[mask]
    if backward:
        return weighted_sum(rows, core.data[mask] * vector[cols], nl)
    return weighted_sum(cols, core.data[mask] * vector[rows], nr)


def _span(cores, move, d):
    """Stop only where the vacuum continuation has returned to pure idle."""
    a, b = move.left, move.left + move.new
    if not move.new:
        # An empty replacement is folded into a neighboring core.
        if b < len(cores):
            b += 1
        else:
            a -= 1
    left = np.zeros(cores[a].shape[0])
    right = np.zeros(cores[b-1].shape[1] // d)
    left[0] = right[0] = 1.
    for i in range(a, b):
        left = _zero(cores[i], d, left, False)
    for i in reversed(range(a, b)):
        right = _zero(cores[i], d, right, True)
    while a and right[1:].any():
        a -= 1
        right = _zero(cores[a], d, right, True)
    while b < len(cores) and left[1:].any():
        left = _zero(cores[b], d, left, False)
        b += 1
    return a, b


class Segments:
    """Per-contraction state. No coefficients or messages survive a new call."""

    def __init__(self):
        self.paths = []
        self.tails = [{0: 0}]
        self.pivots = {}
        self.has_prefix = []
        self.matrices = {}
        self.reused = 0

    def _outside(self, move, a, width, nright, d, dtype, amplitude_dtype):
        # Unchanged, completed intervals compete for K alongside new paths.
        # A left crossing instead supplies a weighted starting state at a.
        old_factor, factor = d**(move.before-a), d**(width-a)
        right_size = d**nright
        starts = {0: 0}
        entries = [(0, 0, 1.)]
        codes, values = [], []
        for word, value in self.paths:
            head, tail = divmod(int(word), old_factor)
            if not tail or word < right_size:
                codes.append(head * factor + tail)
                values.append(value)
            elif head:
                row = starts.setdefault(head * factor, len(starts))
                if self.pivots.get(int(word), -1) >= a:
                    # Shared prefixes have a single incoming route. The
                    # coefficient has yet to be emitted by the weighted edge.
                    entries.append((row, self.tails[a][-head], 1.))
                else:
                    entries.append((row, self.tails[a][tail], value))
        vectors = np.zeros((len(starts), len(self.tails[a])), dtype=amplitude_dtype)
        for row, col, value in entries:
            vectors[row, col] = value
        return (np.asarray(codes, dtype=dtype), np.asarray(values),
                np.fromiter(starts, dtype=dtype), vectors)

    def update(self, cores, move, d, k, beam, environments):
        width = len(cores)
        a, b = _span(cores, move, d)
        # A prefix can emit more than one suffix. Include its branching
        # region in the projection before using the deterministic tail join.
        while b < width and self.has_prefix and self.has_prefix[move.before - (width-b)]:
            b += 1
        nright = width - b
        local = cores[a:b]
        zero, left, right, bound = environments(local, d)
        dtype = object if d**width > np.iinfo(np.int64).max else np.int64
        words, best, keys, vectors = self._outside(
            move, a, width, nright, d, dtype, np.result_type(zero, float))
        # Rank before dividing by the vacuum just as in the full sweep.
        # Rounding two distinct raw weights to one normalized value can
        # otherwise change which member of a symmetry pair survives.
        scores = best * zero
        pending = dropped = scored = 0
        discarded = floor = 0.

        def add(codes, raw):
            nonlocal words, best, scores, floor
            if not len(raw):
                return
            pool = np.concatenate((best, raw / zero))
            scores = np.concatenate((scores, raw))
            ids = np.concatenate((words, codes))
            chosen = np.lexsort((ids, -abs(scores)))[:k-1]
            words, best, scores = ids[chosen], pool[chosen], scores[chosen]
            if len(best) == k-1:
                floor = abs(scores[-1])

        # At each cut, unfinished prefixes still compete on a global bound.
        # At the final interface a nonidle state emits one known suffix.
        for i, core in enumerate(local):
            if not len(keys) or k == 1:
                break
            potential = abs(vectors) @ bound[i]
            keep = np.flatnonzero((potential > 0.) & (potential >= floor))
            if not len(keep):
                break
            if len(keep) > beam:
                ranked = np.argsort(-potential[keep], kind="stable")
                if keys[0] == 0 and keep[0] == 0:
                    ranked = np.r_[0, ranked[ranked != 0]]
                dropped += len(keep) - beam
                discarded = max(discarded, float(potential[keep[ranked[beam:]]].max()))
                keep = np.sort(keep[ranked[:beam]])
            pending = max(pending, len(keep))
            place = d**(width-a-1-i)
            block = (core.T @ vectors[keep].T).T.reshape(len(keep), d, -1)
            keys = (keys[keep, None] + np.arange(d, dtype=dtype)*place).ravel()
            coeff = block[:, 1:] @ right[i+1]
            scored += coeff.size
            use = (abs(coeff) >= floor) & (coeff != 0)
            add(keys.reshape(-1, d)[:, 1:][use], coeff[use])
            block[:, 1:] -= coeff[:, :, None] * (left[i+1] / zero)
            vectors = block.reshape(len(keys), -1)
        else:
            # Each unfinished state emits a unique deterministic suffix.
            # The last sparse multiply has already computed its coefficient.
            tails = np.fromiter(self.tails[move.before - nright], dtype=dtype)
            rows, cols = np.nonzero(vectors[:, 1:])
            scored += len(rows)
            add(keys[rows] + tails[cols + 1], vectors[rows, cols + 1])
        self.paths = list(zip(words, best, strict=True))
        return zero, self.paths, scored, pending, dropped, bool(dropped and discarded >= floor), b-a
