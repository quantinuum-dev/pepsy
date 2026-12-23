"""Optional coordinate conditioning and spectral selection for sampled TDVP."""

from dataclasses import dataclass
from numbers import Real

import numpy as np


@dataclass(frozen=True, kw_only=True)
class AnalyticRegularization:
    """Control bond balancing, relative singular cutoff and ridge selection."""

    gauge_sweeps: int = 0
    svd_rcond: float | None = None
    validation_sigma: float = 0.0
    max_relative_update: float | None = None

    def __post_init__(self):
        if type(self.gauge_sweeps) is not int or self.gauge_sweeps < 0:
            raise ValueError("gauge_sweeps must be a nonnegative integer")
        for key in ("svd_rcond", "validation_sigma", "max_relative_update"):
            value = getattr(self, key)
            if value is None and key != "validation_sigma":
                continue
            if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
                raise ValueError(f"{key} must be finite")
            object.__setattr__(self, key, float(value))
        if self.svd_rcond is not None and not 0 <= self.svd_rcond < 1:
            raise ValueError("svd_rcond must be in [0, 1)")
        if self.validation_sigma < 0:
            raise ValueError("validation_sigma must be nonnegative")
        if self.max_relative_update is not None and self.max_relative_update <= 0:
            raise ValueError("max_relative_update must be positive")


def validate_regularization(policy, shifts, validation_chains, step_size):
    if policy is None:
        return
    if not isinstance(policy, AnalyticRegularization):
        raise TypeError("regularization must be an AnalyticRegularization")
    if policy.validation_sigma and (validation_chains < 2 or len(set(shifts)) < 2):
        raise ValueError("validation_sigma requires two distinct shifts and two validation chains")
    if policy.max_relative_update is not None and (
        step_size is None or not np.isfinite(step_size) or step_size <= 0
    ):
        raise ValueError("max_relative_update requires a positive finite step_size")


def gauge_scale(model, parameters, sweeps):
    """Return S for balanced tangent coordinates q = S p at this stage."""
    from ..optimizers.peps.tdvp import _balance_bonds

    # Unit tensors fill holes in the rectangular sweep. A singleton leg can
    # only change a scalar, removed by the final per-site normalization.
    arrays, norms = [], []
    start = 0
    for shape in model.shapes:
        if shape is None:
            arrays.append(np.ones((1,) * 5, complex))
            norms.append(1.0)
            continue
        stop = start + int(np.prod(shape))
        tensor = parameters[start:stop].reshape(shape)
        norm = float(abs(tensor).max())
        if not np.isfinite(norm) or not norm:
            raise ValueError("Cannot balance a zero or nonfinite tensor")
        arrays.append(tensor / norm)
        norms.append(norm)
        start = stop
    balanced, scales = _balance_bonds(arrays, model.shape, sweeps, np)
    factors = []
    start = 0
    for k, tensor in enumerate(balanced):
        stop = start + tensor.size
        if model.shapes[k] is not None:
            factors.append(scales[start:stop] / np.linalg.norm(tensor) / norms[k])
        start = stop
    scale = np.concatenate(factors)
    if not np.all(np.isfinite(scale) & (scale > 0)):
        raise FloatingPointError("Noninvertible bond gauge")
    return scale


def spectral_solver(gram, y, rcond, host):
    """Diagonalize once on the fitting device. Only the upper triangle is valid."""
    if isinstance(gram, np.ndarray):
        eigenvalues, vectors = np.linalg.eigh(gram, UPLO="U")
    else:
        import torch

        eigenvalues, vectors = torch.linalg.eigh(gram, UPLO="U")
    values = host(eigenvalues)
    if not np.isfinite(values).all():
        raise FloatingPointError("Nonfinite Gram spectrum")
    top = max(float(values[-1]), 0.0)
    # A Gram eigenvalue is a squared singular value. Resolve neither null
    # directions from centering nor roundoff below the Gram precision.
    floor = len(values) * np.finfo(float).eps * top
    if values[0] < -10 * floor:
        raise FloatingPointError("Indefinite TDVP Gram matrix")
    cutoff = max(top * rcond**2, floor)
    first = int(np.searchsorted(values, cutoff, side="right"))
    basis = vectors[:, first:]
    projected = basis.conj().T @ y
    target = basis @ projected
    norm = np.linalg.norm(host(y))
    discarded = np.linalg.norm(host(y - target))
    stats = dict(
        retained_rank=len(values) - first,
        singular_max=float(np.sqrt(top)),
        singular_min_kept=float(np.sqrt(values[first])) if first < len(values) else None,
        singular_cutoff=float(np.sqrt(cutoff)),
        discarded_rhs_fraction=float(discarded / norm) if norm else 0.0,
    )

    def shifted(shift):
        return basis @ (projected / (eigenvalues[first:] + shift))

    return shifted, host(y - target), stats


def validation_scores(prediction, energy, indices, chains):
    """Mean squared centered discrepancy per independent validation chain."""
    delta = prediction[indices] + 1j * energy[indices]
    return (abs(delta - delta.mean()) ** 2).reshape(-1, chains).mean(axis=0)


def select_shift(losses, scores, sigma):
    best = min(range(len(losses)), key=lambda i: losses[i]["validation_error"])
    if not sigma:
        return best
    # Pair losses on the same chains. Consecutive draws within a chain
    # are correlated and must not independently shrink the error bar.
    eligible = []
    for i, score in enumerate(scores):
        difference = score - scores[best]
        excess = float(difference.mean())
        se = float(difference.std(ddof=1) / np.sqrt(len(difference)))
        if not np.isfinite([excess, se]).all():
            raise FloatingPointError("Nonfinite paired validation diagnostics")
        losses[i].update(validation_mse_excess=excess, validation_mse_excess_se=se)
        if excess <= sigma * se:
            eligible.append(i)
    return max(eligible, key=lambda i: losses[i]["shift"])
