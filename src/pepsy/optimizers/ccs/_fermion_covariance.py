"""Diagnostics and optional constrained reconstruction of overlapping occupation pairs."""

from numbers import Real

import numpy as np

from pepsy._internal.validation import normalize_integer


def _cone_residual(matrix):
    """Residual from projection onto PSD matrices with two number null vectors."""
    centered = matrix.copy()
    for spin in (0, 1):
        centered[spin::2] -= centered[spin::2].mean(axis=0)
        centered[:, spin::2] -= centered[:, spin::2].mean(axis=1, keepdims=True)
    values, vectors = np.linalg.eigh(centered)
    return matrix - centered + (vectors * np.minimum(values, 0)) @ vectors.T


def _pair_bound(n, joint):
    """Lower bound on distinct-pair RMSE for this fixed spin sector."""
    totals = n.reshape(-1, 2).sum(axis=0)
    counts = np.rint(totals)
    if (
        np.max(abs(totals - counts)) > 1e-8
        or counts.min() < 0
        or counts.max() > len(n) // 2
    ):
        return None
    particles = int(counts.sum())
    i, j = np.triu_indices(len(n), 1)
    q = joint[i, j]
    if particles < 2 or particles == len(n):
        return float(np.sqrt(np.mean((q - int(particles == len(n))) ** 2)))

    # For any exact pair vector q the row sums recover the means.
    # Thus E[(occupation - center)(occupation - center)^T] is affine
    # in q and belongs to the cone for any fixed center with these totals.
    center = n + np.tile((counts - totals) / (len(n) // 2), len(n) // 2)
    moment = np.zeros((len(n), len(n)))
    moment[i, j] = moment[j, i] = q
    means = moment.sum(axis=1) / (particles - 1)
    np.fill_diagonal(moment, means)
    cross = np.outer(means, center)
    moment += np.outer(center, center) - (cross + cross.T)
    residual = _cone_residual(moment)
    distance = np.linalg.norm(residual)
    if distance <= 64 * np.finfo(float).eps * max(1, np.linalg.norm(moment)):
        return 0.0

    # Pull the separating plane back to the strict upper triangle.
    # Each pair changes two off-diagonals and two recovered means.
    shift = (residual.diagonal() - 2 * (residual @ center)) / (particles - 1)
    normal = 2 * residual[i, j] + shift[i] + shift[j]
    denominator = np.linalg.norm(normal) * np.sqrt(len(q))
    return float(distance**2 / denominator) if denominator else 0.0


def overlap_diagnostics(n, joint):
    """Separate the two terms of Eq. 20 without retaining regional readouts."""
    covariance = joint - np.outer(n, n)
    if (
        covariance.ndim != 2
        or not len(covariance)
        or len(covariance) % 2
        or covariance.shape[0] != covariance.shape[1]
        or not np.isrealobj(covariance)
        or not np.isfinite(covariance).all()
    ):
        raise ValueError("Diagnostics require a finite real covariance with two modes per site.")
    # Symmetrizing removes roundoff in the two cross entries. It can
    # only reduce the distance to any real symmetric target.
    cov = (covariance + covariance.T) / 2
    values, vectors = np.linalg.eigh(cov)
    direction = vectors[:, 0]
    # Extending each regional covariance by zeros still annihilates
    # both number vectors. The same-spin row sum therefore isolates
    # the diagonal change. Opposite-spin sums should vanish separately.
    delta = np.empty(len(cov))
    cross = np.empty(len(cov))
    for spin in (0, 1):
        delta[spin::2] = cov[spin::2, spin::2].sum(axis=1)
        cross[spin::2] = cov[spin::2, 1 - spin :: 2].sum(axis=1)
    signed = cov - np.diag(delta)

    distance = np.linalg.norm(_cone_residual(cov))
    return {
        "min_covariance_eigenvalue": float(values[0]),
        "min_covariance_direction": tuple(map(float, direction)),
        "min_signed_eigenvalue": float(np.linalg.eigvalsh(signed)[0]),
        "signed_contribution": float(direction @ signed @ direction),
        "diagonal_contribution": float((direction**2) @ delta),
        "max_abs_diagonal_shift": float(np.max(np.abs(delta))),
        "max_abs_cross_spin_residual": float(np.max(np.abs(cross))),
        "covariance_rmse_lower_bound": float(distance / len(cov)),
        "joint_pair_rmse_lower_bound": _pair_bound(n, joint),
    }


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
