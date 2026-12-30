"""Optional constrained reconstruction of overlapping occupation pairs."""

from numbers import Real

import numpy as np

from pepsy._internal.validation import normalize_integer


def fixed_sites(n, joint, *, preserve_doublons):
    """Check local feasibility before a projection or a costly MPS sweep."""
    if not isinstance(preserve_doublons, (bool, np.bool_)):
        raise TypeError("preserve_doublons must be boolean.")
    if not np.isfinite(n).all() or not np.isfinite(joint).all():
        raise ValueError("Projection requires finite occupation moments.")
    # A negative one-mode probability has no fixed-mean solution. Ignore
    # only roundoff on exactly empty or filled modes.
    if np.min(n) < -1e-12 or np.max(n) > 1 + 1e-12:
        raise ValueError("Cannot project with occupations outside [0, 1]. Increase core_size.")
    n = np.clip(n, 0, 1)
    if not preserve_doublons:
        return n, None
    doublons = joint[::2, 1::2].diagonal()
    lower = np.maximum(0, n[::2] + n[1::2] - 1)
    upper = np.minimum(n[::2], n[1::2])
    invalid = (doublons < lower - 1e-12) | (doublons > upper + 1e-12)
    if invalid.any():
        raise ValueError(
            f"Cannot preserve double occupancy at site index {np.flatnonzero(invalid)[0]} "
            "outside its probability bounds. Increase core_size."
        )
    return n, np.clip(doublons, lower, upper)


def project_moments(n, joint, *, tol=1e-11, max_iterations=10000, preserve_doublons=False):
    """Nearest fixed-mean covariance in a convex relaxation of the moment problem.

    Dykstra's two projections minimize Frobenius distance. One cone enforces
    a nonnegative spectrum on the complement of the two number directions.
    The box fixes the Bernoulli diagonal, all four pair outcome bounds
    and optionally the full on-site occupation distribution.
    """
    if isinstance(tol, bool) or not isinstance(tol, Real) or not 0 < tol < 1:
        raise ValueError("tol must be a finite number between 0 and 1.")
    limit = normalize_integer(max_iterations, name="max_iterations")
    if limit < 1:
        raise ValueError("max_iterations must be positive.")
    n, doublons = fixed_sites(n, joint, preserve_doublons=preserve_doublons)
    product = np.outer(n, n)
    raw = joint - product
    lo = np.maximum(0, n[:, None] + n[None, :] - 1) - product
    hi = np.minimum.outer(n, n) - product
    np.fill_diagonal(lo, n * (1 - n))
    np.fill_diagonal(hi, lo.diagonal())
    if preserve_doublons:
        up = np.arange(0, len(n), 2)
        down = up + 1
        # Fix both entries in every box projection so the final matrix
        # still satisfies the PSD and number constraints to tolerance.
        fixed = doublons - product[up, down]
        lo[up, down] = lo[down, up] = fixed
        hi[up, down] = hi[down, up] = fixed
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
            if preserve_doublons:
                # Avoid changing the input by a subtract/add round trip.
                corrected[up, down] = corrected[down, up] = doublons
            # A variance sums many entries and can exceed the matrix
            # residual. Check it on the actual returned moments.
            cov = corrected - product
            residual = max(residual, abs(cov[::2, ::2].sum()), abs(cov[1::2, 1::2].sum()))
            if residual > tol:
                continue
            return (
                n,
                corrected,
                dict(
                    iterations=iteration,
                    residual=float(residual),
                    correction_frobenius=float(np.linalg.norm(cov - raw)),
                    raw_min_eigenvalue=float(np.linalg.eigvalsh(raw)[0]),
                    preserve_doublons=bool(preserve_doublons),
                ),
            )
    message = (
        f"Covariance projection did not converge in {limit} iterations (residual {residual:.3g})."
    )
    if preserve_doublons:
        message += " The on-site moments may be incompatible with fixed particle numbers."
    raise RuntimeError(message)
