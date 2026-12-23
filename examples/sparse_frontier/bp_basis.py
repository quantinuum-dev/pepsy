"""Dual BP frames for positive, pairwise scalar grids."""
import numpy as np

from pepsy.bp import one_norm_bp

TOL = 1.e-10


def solve(t):
    res = one_norm_bp(t, method="d1bp", tol=TOL, tol_abs=TOL,
                      max_iterations=1000, diis=False)
    if not res.converged:
        raise RuntimeError(f"BP failed to converge after {res.iterations} iterations")
    return res


def gauges(tn, messages):
    """Dual edge frames with incoming BP vectors as their first columns."""
    frames = {}
    for ix, (a, b) in tn.ind_map.items():
        u, v = (np.asarray(messages[ix, i]) for i in (a, b))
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
