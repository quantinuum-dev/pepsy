"""Matrix reconstruction and failure diagnostics for overlapping cores."""

from dataclasses import dataclass

import autoray as ar
import numpy as np

from pepsy.backends import to_float

from ._arrays import host_vector, indices, tracks_grad


@dataclass(frozen=True)
class CoreResult:
    """Longitudinal moments with axes labeled by sites in physical readout order.

    Overlapping cores use linear weights for Z. A blocked MPS supplies its
    full pair matrix directly under the "mps" key.
    """

    matrices: dict[str, object]
    failures: dict[str, str]
    inverse_min_eigenvalue: float | None
    reconstruction: str
    z: object
    info: dict
    sites: tuple = ()

    @property
    def correlation_matrix(self):
        """Return the selected reconstruction, raising on a positivity failure."""
        if self.reconstruction in self.failures:
            raise ValueError(self.failures[self.reconstruction])
        return self.matrices[self.reconstruction]

    @property
    def z_mag(self):
        """Spatial mean of the single-spin Z expectations."""
        return self.z.mean()

    @property
    def z_sq(self):
        """Second moment of mean magnetization for the selected readout."""
        return self.correlation_matrix.mean()


def _roundoff(matrix):
    # Local ZZ blocks have unit diagonal. For the unnormalized inverse
    # kernel we also scale this bound by its largest eigenvalue.
    return 8 * matrix.shape[-1] * np.finfo(ar.get_dtype_name(matrix)).eps


def _positive(matrix, minimum, maximum=1.0):
    """Confirm a borderline positive eigenvalue on the original matrix."""
    if minimum <= 0:
        return False
    if minimum > _roundoff(matrix) * maximum:
        return True
    # Some eigensolvers return a small positive minimum for a rank-one
    # all-ones block. Roundoff only triggers a check, never a spectral cut.
    if ar.infer_backend(matrix) == "torch":
        _, status = ar.do("linalg.cholesky_ex", matrix)
        return status.item() == 0
    try:
        ar.do("linalg.cholesky", matrix)
    except np.linalg.LinAlgError:
        return False
    return True


def _spectrum_bounds(values):
    # Read both kernel extrema in a single transfer on the accelerator.
    if ar.infer_backend(values) == "torch":
        lo, hi = host_vector(ar.do("stack", (values[0], values[-1])))
        return float(lo), float(hi)
    return to_float(values[0]), to_float(values[-1])


def _normalize(matrix):
    diag = ar.do("diagonal", matrix)
    if not ar.do("all", ar.do("isfinite", matrix)) or ar.do("any", diag <= 0):
        raise FloatingPointError("Normalization requires a finite matrix with positive diagonal.")
    d = ar.do("sqrt", diag)
    return matrix / d[:, None] / d[None, :]


def _spectrum(matrix):
    # Only the primal eigenpairs enter the checks and the custom log rule.
    # Differentiating the basis itself is undefined for repeated levels.
    return ar.do("linalg.eigh", matrix.detach() if tracks_grad(matrix) else matrix)


def _inverse(matrix, values, vectors):
    if tracks_grad(matrix):
        # Differentiating eigenvectors is singular at repeated eigenvalues.
        return ar.do("linalg.inv", matrix)
    return (vectors / values) @ vectors.T


def _normalized_exp(matrix, info):
    """Exponentiate the weighted log sum, preserving its normalized diagonal."""
    values, vectors = _spectrum(matrix)
    # A common exponential scale cancels in the normalization.
    if tracks_grad(matrix):
        shift = values[-1] * ar.do("eye", len(values), like=matrix)
        return _normalize(ar.do("linalg.matrix_exp", matrix - shift))
    try:
        return _normalize((vectors * ar.do("exp", values - values[-1])) @ vectors.T)
    except FloatingPointError:
        # A finite symmetric log sum has a positive definite exponential.
        # Retry a failed spectral reconstruction directly on the same device.
        # This cannot bypass any local positivity check or change the kernel.
        if not ar.do("all", ar.do("isfinite", matrix)):
            raise
        info["log_exp_fallback"] = True
        bound = ar.do("max", ar.do("sum", abs(matrix), axis=1))
        shift = bound * ar.do("eye", len(matrix), like=matrix)
        return _normalize(ar.do("linalg.expm", matrix - shift))


def _logarithm(matrix, values, vectors):
    """Log on the positive cone, including the repeated-eigenvalue limit."""
    if not tracks_grad(matrix):
        return (vectors * ar.do("log", values)) @ vectors.T

    import torch

    class LogSPD(torch.autograd.Function):
        @staticmethod
        def forward(source, spectrum, basis):
            return (basis * ar.do("log", spectrum)) @ basis.T

        @staticmethod
        def setup_context(ctx, inputs, output):
            _, spectrum, basis = inputs
            ctx.save_for_backward(spectrum, basis)
            ctx.save_for_forward(spectrum, basis)

        @staticmethod
        def derivative(ctx, grad):
            # The Fréchet derivative in the eigenbasis uses divided
            # differences of log, with derivative 1/x on repeated pairs.
            x, basis = ctx.saved_tensors
            gap = abs(x[:, None] - x[None, :])
            low = ar.do("minimum", x[:, None], x[None, :])
            safe = ar.do("where", gap == 0, ar.do("ones_like", gap), gap)
            slopes = ar.do("where", gap == 0, 1 / low, ar.do("log1p", gap / low) / safe)
            projected = basis.T @ ((grad + grad.T) / 2) @ basis
            return basis @ (slopes * projected) @ basis.T

        @staticmethod
        def jvp(ctx, tangent, _spectrum, _basis):
            return LogSPD.derivative(ctx, tangent)

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, grad):
            return LogSPD.derivative(ctx, grad), None, None

    return LogSPD.apply(matrix, values, vectors)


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

    def connect_zero(self, zero):
        """Keep the derivative of an omitted diagonal layer on every readout."""
        self.z = self.z + zero
        self.linear = self.linear + zero
        self.inverse = self.inverse + zero
        self.log = self.log + zero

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
        check = ", Cholesky failed" if minimum > 0 else ""
        reason = f"Core {region} is not positive definite (min={minimum:.6g}{check})."
        self.failures.update(inverse=reason, log=reason)

    def add(self, region, weight, matrix, z=None, norm_error=0.0):
        ix = self._embed_raw(indices(self.linear, region), weight, matrix, z)
        self.max_norm_error = max(self.max_norm_error, to_float(norm_error))
        values, vectors = _spectrum(matrix)
        minimum = to_float(values[0])
        self.min_eigenvalue = min(self.min_eigenvalue, minimum)
        if self.failures:
            return
        if not _positive(matrix, minimum):
            self._record_failure(region, minimum)
            return
        self.inverse[ix] += weight * _inverse(matrix, values, vectors)
        self.log[ix] += weight * _logarithm(matrix, values, vectors)

    def add_batch(self, regions, weights, matrix, z, norm_error):
        """Accumulate equally sized cores with one batched local eigensolve."""
        if not regions:
            return
        if tracks_grad(matrix) or tracks_grad(z):
            # Keep the scalar Fréchet rule at repeated eigenvalues.
            for args in zip(regions, weights, matrix, z, norm_error, strict=True):
                self.add(*args)
            return

        values, vectors = ar.do("linalg.eigh", matrix)
        # Synchronize once for the batch's scalar diagnostics. Local minima
        # identify the first failing region even if a later one is worse.
        metrics = ar.do("concatenate", (values[:, 0], ar.do("max", norm_error).reshape(1)))
        metrics = host_vector(metrics)
        self.max_norm_error = max(self.max_norm_error, float(metrics[-1]))
        self.min_eigenvalue = min(self.min_eigenvalue, float(metrics[:-1].min()))
        if not self.failures:
            for k in np.flatnonzero(metrics[:-1] <= _roundoff(matrix)):
                if not _positive(matrix[k], float(metrics[k])):
                    self._record_failure(regions[k], float(metrics[k]))
                    break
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

    def finish(self, selection, *, sites=(), **info):
        matrices = {"linear": self.linear}
        minimum = None
        if not self.failures:
            values, vectors = _spectrum(self.inverse)
            minimum, maximum = _spectrum_bounds(values)
            if _positive(self.inverse, minimum, maximum):
                try:
                    with np.errstate(over="raise", invalid="raise"):
                        matrices["inverse"] = _normalize(_inverse(self.inverse, values, vectors))
                except FloatingPointError as exc:
                    self.failures["inverse"] = str(exc)
            else:
                check = ", Cholesky failed" if minimum > 0 else ""
                self.failures["inverse"] = (
                    f"Inverse kernel is not positive definite (min={minimum:.6g}{check})."
                )
            try:
                matrices["log"] = _normalized_exp(self.log, info)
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
        return CoreResult(matrices, self.failures, minimum, selection, self.z, info, sites)
