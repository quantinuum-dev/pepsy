"""Enumerate the D=3, 6×6 boundary independently for small-cut validation."""
from functools import lru_cache
from math import prod

import numpy as np


def kron(vectors):
    out = np.ones(1)
    for v in vectors:
        out = np.multiply.outer(out, v).ravel()
    return out


def prepare(tn, order, frames):
    """Normalize each site by its vacuum amplitude in the dual basis."""
    steps, cut, scales = [], [], []
    for tid in order:
        tensor = tn.tensor_map[tid]
        old = [ix for ix in cut if ix in tensor.inds]
        keep = [ix for ix in cut if ix not in old]
        new = [ix for ix in tensor.inds if ix not in cut]
        data = tensor.transpose(*old, *new).data
        raw = data.reshape(3**len(old), 3**len(new))
        ins = kron(frames[ix, tid][:, 0] for ix in old)
        right = kron(frames[ix, tid][:, 0] for ix in new)
        scale = float(ins @ raw @ right)
        scales.append(scale)
        for ix in old + new:
            data = np.tensordot(data, frames[ix, tid], axes=(0, 0))
        steps.append(data.reshape(raw.shape) / scale)
        cut = keep + new
    assert not cut
    return steps, prod(scales)


@lru_cache(None)
def splits(width):
    """Split after each occupied site except the final occupied site."""
    words = np.arange(3**width)
    steps = []
    for i in range(width - 1):
        base = 3**(width - i - 1)
        suffix = words % base
        ids = np.flatnonzero(((words // base) % 3 != 0) & (suffix != 0))
        steps.append((ids, ids - suffix[ids], suffix[ids]))
    return steps


def encode(t, width):
    """Subtract shorter path products to avoid counting them twice."""
    c = t.copy()
    for ids, left, right in splits(width):
        c[ids] -= c[left] * (t[right] / t[0])
    return c


def decode(c, width):
    """Sum over all tilings of each string, starting at its right end."""
    t = c.copy()
    for ids, left, right in reversed(splits(width)):
        t[ids] += c[left] * (t[right] / c[0])
    return t


def project(t, k):
    if t.size <= k:
        return t
    c = encode(t.ravel(), t.ndim)
    discard = np.argsort(-abs(c[1:]), kind="stable")[k-1:] + 1
    c[discard] = 0.
    return decode(c, t.ndim).reshape(t.shape)


def layout(tn, order):
    """Permutations for absorption and for tracing the spatial cut."""
    cut = []
    steps = []
    for tid in order:
        indices = tn.tensor_map[tid].inds
        after = [ix for ix in cut if ix not in indices]
        closes = [ix for ix in cut if ix in indices]
        perm = tuple(cut.index(ix) for ix in after + closes)
        cut = after + [ix for ix in indices if ix not in cut]
        if cut:
            mid = [tuple(np.sum([divmod(j, 6) for j in tn.ind_map[ix]], axis=0))
                   for ix in cut]
            axis = int(np.argmax(np.ptp(mid, axis=0)))
            spatial = tuple(sorted(range(len(cut)), key=lambda i: (mid[i][axis], mid[i][1-axis])))
        else:
            spatial = ()
        steps.append((perm, spatial, tuple(np.argsort(spatial))))
    return steps


def run(plan, steps, k):
    kernels, zbp = plan
    t = np.array(1.)
    for kernel, (perm, spatial, undo) in zip(kernels, steps, strict=True):
        mat = t.transpose(perm).reshape(-1, kernel.shape[0])
        t = (mat @ kernel).reshape((3,) * len(spatial))
        t = project(t.transpose(spatial), k).transpose(undo)
    return float(t) * zbp
