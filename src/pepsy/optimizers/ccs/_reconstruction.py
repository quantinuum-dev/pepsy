"""Matrix reconstruction and failure diagnostics for overlapping cores."""

from dataclasses import dataclass

import autoray as ar
import numpy as np

from pepsy.backends import to_float

from ._arrays import indices


@dataclass(frozen=True)
class CoreResult:
    """Independent readout in chain order. Single-site Z uses linear weights."""

    matrices: dict[str, object]
    failures: dict[str, str]
    inverse_min_eigenvalue: float | None
    reconstruction: str
    z: object
    info: dict

    @property
    def correlation_matrix(self):
        """Return the selected reconstruction, raising on a positivity failure."""
        if self.reconstruction in self.failures:
            raise ValueError(self.failures[self.reconstruction])
        return self.matrices[self.reconstruction]

    @property
    def z_mag(self):
        """Spatial mean of the linearly reconstructed Z expectations."""
        return self.z.mean()

    @property
    def z_sq(self):
        """Second moment of mean magnetization for the selected readout."""
        return self.correlation_matrix.mean()


def _normalize(matrix):
    diag = ar.do("diagonal", matrix)
    if not ar.do("all", ar.do("isfinite", matrix)) or ar.do("any", diag <= 0):
        raise FloatingPointError("Normalization requires a finite matrix with positive diagonal.")
    d = ar.do("sqrt", diag)
    return matrix / d[:, None] / d[None, :]


def _inverse(matrix, values, vectors):
    if getattr(matrix, "requires_grad", False):
        # Differentiating eigenvectors is singular at repeated eigenvalues.
        return ar.do("linalg.inv", matrix)
    return (vectors / values) @ vectors.T


def _logarithm(matrix, values, vectors):
    """Log on the positive cone, including the repeated-eigenvalue limit."""
    if not getattr(matrix, "requires_grad", False):
        return (vectors * ar.do("log", values)) @ vectors.T

    import torch

    class LogSPD(torch.autograd.Function):
        @staticmethod
        def forward(ctx, source, spectrum, basis):
            ctx.save_for_backward(spectrum, basis)
            return (basis * ar.do("log", spectrum)) @ basis.T

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, grad):
            # The Fréchet derivative in the eigenbasis uses divided
            # differences of log, with derivative 1/x on repeated pairs.
            x, basis = ctx.saved_tensors
            gap = abs(x[:, None] - x[None, :])
            low = ar.do("minimum", x[:, None], x[None, :])
            safe = ar.do("where", gap == 0, ar.do("ones_like", gap), gap)
            slopes = ar.do("where", gap == 0, 1 / low, ar.do("log1p", gap / low) / safe)
            projected = basis.T @ ((grad + grad.T) / 2) @ basis
            return basis @ (slopes * projected) @ basis.T, None, None

    return LogSPD.apply(matrix, values.detach(), vectors.detach())


class Reconstruction:
    """Accumulate transformed blocks without storing per-region states."""

    def __init__(self, size, *, diagnostics=False, like=None):
        if like is None:
            like = np.empty(0)
        self.linear = ar.do("zeros", (size, size), like=like)
        self.z = ar.do("zeros", (size,), like=like)
        self.inverse = ar.do("zeros_like", self.linear)
        self.log = ar.do("zeros_like", self.linear)
        self.failures = {}
        self.max_norm_error = 0.0
        self.min_eigenvalue = np.inf
        self.diagnostics = diagnostics
        if diagnostics:
            self.low = ar.do("full_like", self.linear, np.inf)
            self.high = ar.do("full_like", self.linear, -np.inf)

    def _embed_raw(self, idx, weight, matrix, z):
        ix = (idx[:, None], idx[None, :])
        self.linear[ix] += weight * matrix
        if z is not None:
            self.z[idx] += weight * z
        if self.diagnostics:
            self.low[ix] = ar.do("minimum", self.low[ix], matrix)
            self.high[ix] = ar.do("maximum", self.high[ix], matrix)
        return ix

    def _record_failure(self, region, minimum):
        reason = f"Core {region} is not positive definite (min={minimum:.6g})."
        self.failures.update(inverse=reason, log=reason)

    def add(self, region, weight, matrix, z=None, norm_error=0.0):
        ix = self._embed_raw(indices(self.linear, region), weight, matrix, z)
        self.max_norm_error = max(self.max_norm_error, to_float(norm_error))
        values, vectors = ar.do("linalg.eigh", matrix)
        minimum = to_float(values[0])
        self.min_eigenvalue = min(self.min_eigenvalue, minimum)
        if self.failures:
            return
        if minimum <= 0:
            self._record_failure(region, minimum)
            return
        self.inverse[ix] += weight * _inverse(matrix, values, vectors)
        self.log[ix] += weight * _logarithm(matrix, values, vectors)

    def add_batch(self, regions, weights, matrix, z, norm_error):
        """Accumulate equally sized cores with one batched local eigensolve."""
        if not regions:
            return
        if getattr(matrix, "requires_grad", False) or getattr(z, "requires_grad", False):
            # Keep the scalar Fréchet rule at repeated eigenvalues.
            for args in zip(regions, weights, matrix, z, norm_error, strict=True):
                self.add(*args)
            return

        values, vectors = ar.do("linalg.eigh", matrix)
        # Synchronize once for the batch's scalar diagnostics. Local minima
        # identify the first failing region even if a later one is worse.
        metrics = ar.do("concatenate", (values[:, 0], ar.do("max", norm_error).reshape(1)))
        metrics = ar.to_numpy(metrics)
        self.max_norm_error = max(self.max_norm_error, float(metrics[-1]))
        self.min_eigenvalue = min(self.min_eigenvalue, float(metrics[:-1].min()))
        failed = np.flatnonzero(metrics[:-1] <= 0)
        if not self.failures and len(failed):
            first = failed[0]
            self._record_failure(regions[first], float(metrics[first]))
        if not self.failures:
            transpose = ar.do("transpose", vectors, (0, 2, 1))
            inverse = (vectors / values[:, None, :]) @ transpose
            log = (vectors * ar.do("log", values)[:, None, :]) @ transpose

        # Multiple cores can update the same pair with opposite signs. Keep
        # the order of additions and avoid racing repeated-index writes.
        positions = indices(self.linear, regions)
        for k, (idx, weight) in enumerate(zip(positions, weights, strict=True)):
            ix = self._embed_raw(idx, weight, matrix[k], z[k])
            if not self.failures:
                self.inverse[ix] += weight * inverse[k]
                self.log[ix] += weight * log[k]

    def finish(self, selection, **info):
        matrices = {"linear": self.linear}
        minimum = None
        if not self.failures:
            values, vectors = ar.do("linalg.eigh", self.inverse)
            minimum = to_float(values[0])
            if minimum > 0:
                try:
                    with np.errstate(over="raise", invalid="raise"):
                        matrices["inverse"] = _normalize(_inverse(self.inverse, values, vectors))
                except FloatingPointError as exc:
                    self.failures["inverse"] = str(exc)
            else:
                self.failures["inverse"] = (
                    f"Inverse kernel is not positive definite (min={minimum:.6g})."
                )
            values, vectors = ar.do("linalg.eigh", self.log)
            # A common exponential scale cancels in the normalization.
            if getattr(self.log, "requires_grad", False):
                # The overall exponential scale cancels after normalization.
                shift = values[-1].detach() * ar.do("eye", len(values), like=self.log)
                exp = ar.do("linalg.matrix_exp", self.log - shift)
            else:
                exp = (vectors * ar.do("exp", values - values[-1])) @ vectors.T
            try:
                matrices["log"] = _normalize(exp)
            except FloatingPointError as exc:
                self.failures["log"] = str(exc)
        info.update(
            max_norm_error=float(self.max_norm_error),
            min_local_eigenvalue=float(self.min_eigenvalue),
            inverse_min_eigenvalue=minimum,
            failures=dict(self.failures),
        )
        if self.diagnostics:
            info["max_overlap_disagreement"] = to_float(ar.do("max", self.high - self.low))
        return CoreResult(matrices, self.failures, minimum, selection, self.z, info)
