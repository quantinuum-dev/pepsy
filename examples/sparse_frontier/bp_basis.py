"""Dual BP frames for positive real and complex pairwise scalar grids."""
import numpy as np

from pepsy.bp import one_norm_bp

TOL = 1.e-10


def solve(t):
    res = one_norm_bp(t, method="d1bp", tol=TOL, tol_abs=TOL,
                      max_iterations=1000, diis=False)
    if not res.converged:
        raise RuntimeError(f"BP failed to converge after {res.iterations} iterations")
    return res


def weighted_sum(ids, weights, minlength=0):
    """Accumulate amplitudes, keeping both quadratures of complex weights."""
    out = np.bincount(ids, weights=weights.real, minlength=minlength)
    if np.iscomplexobj(weights):
        out = out + 1j*np.bincount(ids, weights=weights.imag, minlength=minlength)
    return out


def _dual(u, v):
    """Complete two complex messages to frames A and B with A @ B.T = I."""
    u = u / np.linalg.norm(u)
    v = v / np.linalg.norm(v)
    overlap = u @ v
    if not np.isfinite(overlap) or abs(overlap) < 1.e-12:
        raise ValueError("Degenerate complex BP message pair")
    # Householder columns Q span the nullspace of v.T. Remove the u.T
    # component from the opposite columns to obtain the bilinear dual.
    z = v.conj().copy()
    z[0] += z[0] / abs(z[0]) if z[0] else 1.
    q = (np.eye(len(z)) - 2*np.outer(z, z.conj()) / np.vdot(z, z))[:, 1:]
    u, v = u / np.sqrt(overlap), v / np.sqrt(overlap)
    dual = q.conj() - np.outer(v, u @ q.conj())
    return np.column_stack((u, q)), np.column_stack((v, dual))


def gauges(tn, messages):
    """Dual edge frames with incoming BP vectors as their first columns."""
    frames = {}
    for ix, (a, b) in tn.ind_map.items():
        u, v = (np.asarray(messages[ix, i]) for i in (a, b))
        if np.iscomplexobj(u) or np.iscomplexobj(v):
            frames[ix, a], frames[ix, b] = _dual(u, v)
            continue
        if not (np.all(u > 0) and np.all(v > 0)):
            raise ValueError("Strictly positive BP messages required")
        # One reflection sends e0 to the normalized square root of the belief.
        # Use the sum instead of the difference to avoid cancellation near e0.
        r = np.sqrt(u * v / (u @ v))
        r[0] += 1.
        frame = np.eye(len(u)) - 2 * np.outer(r, r) / (r @ r)
        frame[:, 0] *= -1
        ratio = np.sqrt(u / v)[:, None]
        frames[ix, a] = frame * ratio
        frames[ix, b] = frame / ratio
    return frames
