"""Optional constrained reconstruction of overlapping occupation pairs."""

from numbers import Real

import numpy as np

from pepsy._internal.validation import normalize_integer


def project_moments(n, joint, *, tol, max_iterations):
    """Nearest fixed-mean covariance in a convex relaxation of the moment problem.

    Dykstra's two projections minimize Frobenius distance. One cone enforces
    a nonnegative spectrum on the complement of the two number directions.
    The box fixes the Bernoulli diagonal and all four pair outcome bounds.
    """
    if isinstance(tol, bool) or not isinstance(tol, Real) or not 0 < tol < 1:
        raise ValueError("tol must be a finite number between 0 and 1.")
    limit = normalize_integer(max_iterations, name="max_iterations")
    if limit < 1:
        raise ValueError("max_iterations must be positive.")
    if not np.isfinite(n).all() or not np.isfinite(joint).all():
        raise ValueError("Projection requires finite occupation moments.")
    # A negative one-mode probability has no fixed-mean solution. Ignore
    # only roundoff on exactly empty or filled modes.
    if np.min(n) < -1e-12 or np.max(n) > 1 + 1e-12:
        raise ValueError("Cannot project with occupations outside [0, 1]. Increase core_size.")
    n = np.clip(n, 0, 1)
    product = np.outer(n, n)
    raw = joint - product
    lo = np.maximum(0, n[:, None] + n[None, :] - 1) - product
    hi = np.minimum.outer(n, n) - product
    np.fill_diagonal(lo, n * (1 - n))
    np.fill_diagonal(hi, lo.diagonal())
    # An occupied or vacant mode is deterministic and contributes no
    # covariance. Remove it also from the fixed-number directions.
    active = (n > 0) & (n < 1)
    projector = np.diag(active.astype(float))
    for spin in (0, 1):
        ids = np.flatnonzero(active & (np.arange(len(n)) % 2 == spin))
        if len(ids):
            projector[np.ix_(ids, ids)] -= 1 / len(ids)
    y = (raw + raw.T) / 2
    cone_residual = np.zeros_like(y)
    box_residual = np.zeros_like(y)
    for iteration in range(1, limit + 1):
        r = y + cone_residual
        values, vectors = np.linalg.eigh(projector @ r @ projector)
        x = (vectors * np.maximum(values, 0)) @ vectors.T
        x = (x + x.T) / 2
        cone_residual = r - x
        r = x + box_residual
        prev = y
        y = np.clip(r, lo, hi)
        box_residual = r - y
        residual = max(np.linalg.norm(y - x), np.linalg.norm(y - prev))
        if residual <= tol:
            corrected = y + product
            np.fill_diagonal(corrected, n)
            return (
                n,
                corrected,
                dict(
                    iterations=iteration,
                    residual=float(residual),
                    correction_frobenius=float(np.linalg.norm(y - raw)),
                    raw_min_eigenvalue=float(np.linalg.eigvalsh(raw)[0]),
                ),
            )
    raise RuntimeError(
        f"Covariance projection did not converge in {limit} iterations (residual {residual:.3g})."
    )
