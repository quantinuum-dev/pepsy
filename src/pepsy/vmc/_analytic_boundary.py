"""Single-layer boundary contractions for the dense Ising tVMC backend."""

from functools import lru_cache
from time import perf_counter

import numpy as np


@lru_cache(maxsize=64)
def _lower_indices(k):
    return np.tril_indices(k, -1)


@lru_cache(maxsize=1)
def _qr_driver():
    """Select reduced QR once, keeping SciPy optional for the dense backend."""
    try:
        from scipy.linalg.lapack import zgeqrf, zungqr
    except ImportError:
        return np.linalg.qr

    def reduced_qr(a):
        # Thousands of small complex128 factorizations per batch. Extract R
        # before reusing the LAPACK workspace for Q. Never overwrite the input,
        # which can be a view into a cached boundary.
        if min(a.shape) > 128:
            # Do not cache quadratic index arrays for large boundaries.
            return np.linalg.qr(a)
        packed, tau, _, info = zgeqrf(a, lwork=32 * a.shape[1])
        if info:
            raise np.linalg.LinAlgError(f"zgeqrf failed with info={info}")
        k = len(tau)
        r = packed[:k].copy()
        r[_lower_indices(k)] = 0
        q, _, info = zungqr(packed[:, :k], tau, lwork=32 * k, overwrite_a=1)
        if info:
            raise np.linalg.LinAlgError(f"zungqr failed with info={info}")
        return q, r

    return reduced_qr


def _compress(row, cap, cutoff, stats):
    """Right canonicalize, then truncate by relative discarded 2-norm."""
    if cap is None:
        return
    # Avoid small decompositions. Four is a performance threshold for the
    # boundary rank, independent of the virtual dimensions of the PEPS.
    threshold = min(4, cap) if cutoff else cap
    if max(m.shape[-1] for m in row) <= threshold:
        return
    qr = _qr_driver()
    for j in range(len(row) - 1, 0, -1):
        left, phys, right = row[j].shape
        q, r = qr(row[j].reshape(left, -1).T)
        row[j] = q.T.reshape(-1, phys, right)
        row[j - 1] = row[j - 1] @ r.T
    for j in range(len(row) - 1):
        left, phys, right = row[j].shape
        m = row[j].reshape(left * phys, right)
        if right > threshold and left * phys > threshold:
            q, s, vh = np.linalg.svd(m, full_matrices=False)
            if s[0] == 0:
                return
            tail = np.cumsum((s[::-1] / s[0]) ** 2)
            requested = max(1, len(s) - tail.searchsorted(tail[-1] * cutoff**2, side="right"))
            keep = min(cap, requested)
            stats["cap_limited"] += int(requested > cap)
            stats["svds"] += 1
            if keep < len(s):
                loss = np.sqrt(tail[-keep - 1] / tail[-1])
                stats["max_discarded_norm"] = max(stats["max_discarded_norm"], float(loss))
            row[j] = q[:, :keep].reshape(left, phys, keep)
            transfer = s[:keep, None] * vh[:keep]
        elif left * phys <= right:
            row[j] = np.eye(left * phys, dtype=m.dtype).reshape(left, phys, -1)
            transfer = m
        else:
            # Skipping the orthogonalization here would invalidate the
            # discarded-weight criterion at subsequent cuts.
            q, transfer = qr(m)
            row[j] = q.reshape(left, phys, -1)
        nxt = row[j + 1]
        row[j + 1] = (transfer @ nxt.reshape(right, -1)).reshape(-1, *nxt.shape[1:])


def _stack(column):
    """Pad only the temporary walker axis. SVD ranks remain per string."""
    if all(m is column[0] for m in column):
        return np.broadcast_to(column[0], (len(column), *column[0].shape))
    left, phys, right = map(max, zip(*(m.shape for m in column)))
    a = np.zeros((len(column), left, phys, right), complex)
    for k, m in enumerate(column):
        a[k, : m.shape[0], :, : m.shape[2]] = m
    return a


def _prefix(state, upper):
    n, a, left, f = state.shape
    _, _, u, c = upper.shape
    x = state.transpose(0, 2, 3, 1).reshape(n, left * f, a) @ upper.reshape(n, a, -1)
    return x.reshape(n, left, f, u, c)


def _advance(x, spin, lower):
    n, left, f, u, c = x.shape
    d, right, g = spin.shape[2], spin.shape[4], lower.shape[3]
    mid = x.transpose(0, 2, 4, 1, 3).reshape(n, f * c, left * u) @ spin.transpose(
        0, 3, 1, 2, 4
    ).reshape(n, left * u, d * right)
    mid = mid.reshape(n, f, c, d, right).transpose(0, 2, 4, 1, 3)
    return (mid.reshape(n, c * right, f * d) @ lower.reshape(n, f * d, g)).reshape(n, c, right, g)


def _hole(x, suffix, lower):
    n, left, f, u, c = x.shape
    right, g, d = suffix.shape[2], suffix.shape[3], lower.shape[2]
    y = suffix.reshape(n, c * right, g) @ lower.reshape(n, f * d, g).swapaxes(1, 2)
    h = x.transpose(0, 1, 3, 2, 4).reshape(n, left * u, f * c) @ y.reshape(
        n, c, right, f, d
    ).transpose(0, 3, 1, 2, 4).reshape(n, f * c, right * d)
    return h.reshape(n, left, u, right, d).transpose(0, 2, 4, 1, 3).reshape(n, -1)


class Boundary:
    """One immutable parameter stage. Cache keys cover the entire projected half."""

    def __init__(self, model, parameters):
        self.shape = height, width = model.shape
        self.present = model.present
        self.sizes = model.sizes
        if parameters.shape != (model.n_params,):
            raise ValueError("Parameter vector does not match the PEPS layout")
        self.stats = dict(cap_limited=0, svds=0, max_rank=1, max_discarded_norm=0.0)
        self.retained = {}
        self.retention_seconds = 0.0
        self.arrays = []
        self.scales = []
        start = 0
        for shape in model.shapes:
            if shape is None:
                a = np.array([1.0, 0.0], complex).reshape(1, 1, 1, 1, 2)
            else:
                stop = start + int(np.prod(shape))
                a = parameters[start:stop].reshape(shape)
                start = stop
            # Keep a uniform PEPS rescaling out of the Markov ratios. Restore
            # the original coordinates in the logarithmic derivative.
            scale = float(np.abs(a).max())
            if not scale or not np.isfinite(scale):
                raise ValueError("Each site must have finite, nonzero tensor norm")
            self.scales.append(scale)
            self.arrays.append(np.ascontiguousarray(np.moveaxis(a / scale, -1, 0)))
        empty = [np.ones((1, 1, 1), complex)] * width

        @lru_cache(maxsize=model.cache_size)
        def boundary(bottom, region):
            if not region:
                return empty
            if bottom:
                first = height * width - len(region)
                bits, rest = region[:width], region[width:]
            else:
                first = len(region) - width
                rest, bits = region[:-width], region[-width:]
            prev = boundary(bottom, rest)
            row = []
            for j, m in enumerate(prev):
                v = self.arrays[first + j][bits[j]]
                if bottom:
                    v = v.swapaxes(0, 1)
                left, up, right = m.shape
                _, down, lsite, rsite = v.shape
                z = m.transpose(0, 2, 1).reshape(-1, up) @ v.reshape(up, -1)
                z = z.reshape(left, right, down, lsite, rsite).transpose(0, 3, 2, 1, 4)
                row.append(z.reshape(left * lsite, down, right * rsite))
            _compress(row, model.chi, model.cutoff, self.stats)
            self.stats["max_rank"] = max(self.stats["max_rank"], *(a.shape[-1] for a in row))
            return row

        self.boundary = boundary

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.retained.clear()
        self.boundary.cache_clear()
        del self.boundary

    def bits(self, spins):
        bits = np.zeros((len(spins), np.prod(self.shape)), np.int8)
        bits[:, self.present] = spins < 0
        return bits

    def amplitudes(self, bits):
        """Return scaled amplitudes at one fixed cut, including for odd heights."""
        height, width = self.shape
        cut = (height // 2) * width
        n = len(bits)
        upper = [self.boundary(False, x[:cut].tobytes()) for x in bits]
        lower = [self.boundary(True, x[cut:].tobytes()) for x in bits]
        z = np.ones((n, 1, 1), complex)
        for top, bottom in zip(zip(*upper), zip(*lower), strict=True):
            a, b = _stack(top), _stack(bottom)
            # Join at the same cut for every walker, without conjugation.
            z = (a.transpose(0, 3, 2, 1) @ z[:, None]).reshape(n, a.shape[3], -1) @ b.transpose(
                0, 2, 1, 3
            ).reshape(n, -1, b.shape[3])
        return z[:, 0, 0]

    def scan(self, bits, row, reverse=False):
        """Yield the environment and both amplitudes before using the updated bit."""
        width = self.shape[1]
        start = row * width
        tops = [self.boundary(False, x[:start].tobytes()) for x in bits]
        bots = [self.boundary(True, x[start + width :].tobytes()) for x in bits]
        columns = []
        for k in range(start, start + width):
            j = k - start
            t = _stack([m[j] for m in tops])
            b = _stack([m[j] for m in bots])
            a = self.arrays[k]
            if reverse:
                t, b, a = t.swapaxes(1, 3), b.swapaxes(1, 3), a.swapaxes(3, 4)
            columns.append((k, t, a, b))
        if reverse:
            columns.reverse()
        prefix = np.ones((len(bits), 1, 1, 1), complex)
        suffix = [prefix]
        for k, t, a, b in columns[:0:-1]:
            x = _prefix(suffix[-1], t.swapaxes(1, 3))
            suffix.append(_advance(x, a[bits[:, k]].swapaxes(3, 4), b.swapaxes(1, 3)))
        for k, t, a, b in columns:
            x = _prefix(prefix, t)
            h = _hole(x, suffix.pop(), b)
            yield k, h, h @ a.reshape(2, -1).T
            if suffix:
                prefix = _advance(x, a[bits[:, k]], b)

    def evaluate(self, spins, *, derivatives=True):
        """Reuse each hole for the flip ratio and occupied physical slice."""
        bits = self.bits(spins)
        ix = np.arange(len(bits))
        ratios, blocks = [], []
        for i in range(self.shape[0]):
            for k, hole, pair in self.scan(bits, i):
                if k not in self.sizes:
                    continue
                occupied = bits[:, k]
                den = pair[ix, occupied]
                if not np.all(np.isfinite(pair)) or np.any(den == 0):
                    raise FloatingPointError("Singular site environment in retained configuration")
                ratios.append(pair[ix, 1 - occupied] / den)
                if derivatives:
                    blocks.append(hole / den[:, None] / self.scales[k])
        return np.stack(ratios, axis=1), np.concatenate(blocks, axis=1) if derivatives else None

    def retain(self, spins, chunk_size):
        """Contract accepted draws while the sweep's projected rows are still cached."""
        start = perf_counter()
        fresh = {x.tobytes(): x for x in spins if x.tobytes() not in self.retained}
        keys = list(fresh)
        for i in range(0, len(keys), chunk_size):
            subset = keys[i : i + chunk_size]
            ratios, gradients = self.evaluate(np.stack([fresh[key] for key in subset]))
            self.retained.update(zip(subset, zip(ratios, gradients, strict=True), strict=True))
        self.retention_seconds += perf_counter() - start

    def sweep(self, bits, amplitude, rngs, mix):
        """Random forward/reverse sweeps with a global pathwise MH correction."""
        height = self.shape[0]
        # Generate streams by chain ID, independent of batching or MPI ownership.
        draws = np.stack([rng.random(bits.shape[1] + 2) for rng in rngs])
        reverse = draws[:, -2] < 0.5
        proposed = bits.copy()
        correction = np.zeros(len(bits))
        for direction in (False, True):
            ids = np.flatnonzero(reverse == direction)
            if not len(ids):
                continue
            trial = bits[ids]
            ix = np.arange(len(ids))
            for i in reversed(range(height)) if direction else range(height):
                for k, _, pair in self.scan(trial, i, reverse=direction):
                    if k not in self.sizes:
                        continue
                    z = np.abs(pair)
                    scale = z.max(axis=1)
                    if not np.all((scale > 0) & np.isfinite(scale)):
                        raise FloatingPointError("Singular row conditional")
                    mass = (z / scale[:, None]) ** 2
                    old = trial[:, k]
                    other = mass[ix, 1 - old]
                    # Both kernels obey conditional detailed balance. Mixing in
                    # Metropolis flips reduces self-transitions at balanced sites.
                    flip = (1 - mix) * other / mass.sum(axis=1) + mix * other
                    new = old ^ (draws[ids, k] < flip)
                    with np.errstate(divide="ignore"):
                        correction[ids] += 2 * (np.log(z[ix, old]) - np.log(z[ix, new]))
                    trial[:, k] = new
            proposed[ids] = trial
        changed = (proposed != bits).any(axis=1)
        candidate = amplitude.copy()
        if changed.any():
            candidate[changed] = self.amplitudes(proposed[changed])
        with np.errstate(divide="ignore"):
            log_ratio = 2 * (np.log(abs(candidate)) - np.log(abs(amplitude))) + correction
            accepted = np.log(draws[:, -1]) < log_ratio
        if np.isnan(log_ratio).any() or not np.isfinite(candidate).all():
            raise FloatingPointError("Invalid Metropolis ratio")
        moved = accepted & changed
        bits[accepted] = proposed[accepted]
        amplitude[accepted] = candidate[accepted]
        return accepted.sum(), moved.sum()
