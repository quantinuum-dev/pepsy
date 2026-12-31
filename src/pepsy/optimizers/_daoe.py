"""Shared DAOE timing, physical Pauli-weight diagnostics and acceptance checks."""

import math
from dataclasses import dataclass
from numbers import Integral, Real

import autoray as ar
import numpy as np

from ..backends import infer_backend_signature
from ..operators.pauli_damping import PauliDampingMPO
from ..operators.pauli_mpo import _divide_real, _host_array


@dataclass(frozen=True)
class DAOEExtrapolation:
    """Zero-damping estimate and diagnostics for a single fixed-gamma sweep.

    Weights follow the input order. Their absolute sum bounds amplification
    of a uniform absolute data error. The fit RMS is per scalar entry and
    is unavailable for an exactly determined polynomial.
    """

    estimate: np.ndarray
    degree: int
    gammas: tuple[float, ...]
    weights: tuple[float, ...]
    amplification: float
    condition_number: float
    fit_rms: float | None


def extrapolate_daoe(gammas, values, *, degree=1):
    """Fit fixed positive DAOE strengths and evaluate at zero.

    Supply one scalar, complex observable, local matrix or equally shaped
    trajectory per strength on axis zero. Keep the circuit, measurement
    times, damping cadence, weight threshold and DMT settings fixed. Reserve
    any undamped run for validation. Adaptive strengths do not define the
    common independent variable required here. This is host-side analysis.
    """
    if isinstance(degree, bool) or not isinstance(degree, Integral) or degree not in (1, 2):
        raise ValueError("degree must be 1 or 2")
    try:
        gammas = tuple(gammas)
    except TypeError as exc:
        raise ValueError("gammas must be a sequence of fixed strengths") from exc
    if any(
        isinstance(g, bool) or not isinstance(g, Real) or not math.isfinite(g) or g <= 0
        for g in gammas
    ):
        raise ValueError("gammas must be finite, strictly positive fixed strengths")
    x = np.asarray(gammas, dtype=float)
    if len(x) <= degree or len(np.unique(x)) != len(x):
        raise ValueError("Need at least degree + 1 distinct strengths with no duplicates")
    data = np.asarray(values)
    if data.ndim == 0 or len(data) != len(x) or not data.size:
        raise ValueError("values must have one nonempty sample per gamma on axis zero")
    if data.dtype.kind not in "iufc" or not np.all(np.isfinite(data)):
        raise ValueError("values must be finite real or complex numbers")
    data = data.astype(np.complex128 if np.iscomplexobj(data) else np.float64, copy=False)
    # Scale without shifting the intercept. Solve once for all trailing
    # axes and expose the linear combination used to obtain the estimate.
    design = np.vander(x / x.max(), N=degree + 1, increasing=True)
    u, s, vh = np.linalg.svd(design, full_matrices=False)
    if s[-1] <= s[0] * np.sqrt(np.finfo(float).eps):
        raise ValueError("Ill-conditioned DAOE fit. Use more widely separated strengths.")
    weights = (vh[:, 0] / s) @ u.T
    samples = data.reshape(len(x), -1)
    estimate = (weights @ samples).reshape(data.shape[1:])
    residual = None
    if len(x) > degree + 1:
        difference = samples - u @ (u.T @ samples)
        residual = float(np.linalg.norm(difference) / math.sqrt(samples.size))
    if not np.isfinite(estimate).all() or (residual is not None and not math.isfinite(residual)):
        raise FloatingPointError("DAOE extrapolation overflowed. Rescale the observables.")
    return DAOEExtrapolation(
        estimate,
        int(degree),
        tuple(map(float, x)),
        tuple(map(float, weights)),
        float(np.abs(weights).sum()),
        float(s[0] / s[-1]),
        residual,
    )


def _scale(x):
    """Normalize without moving a whole environment to the host."""
    size = ar.do("max", ar.do("abs", x))
    safe = ar.do("where", size > 0, size, ar.do("ones_like", size))
    return _divide_real(x, safe), ar.do("log", safe)


def _spectrum(cores, *, pauli=False, alpha=1.0, log_scale=0.0, resolve_weights=True):
    """Contract physical squared HS mass by weight in O(N² chi³) time.

    Advance the identity channel without incrementing the weight. Sum
    three orthonormal traceless channels into the next bin. In matrix
    units Z/sqrt(2), |0><1| and |1><0| span the same traceless space as
    the three normalized Paulis, avoiding cancellation and complex casts.
    """
    env = ar.do("ones_like", cores[0][:1, :1, :1])
    if pauli:
        log_scale += len(cores) * (math.log(2.0) / 2 - math.log(min(1.0, alpha)))
    for core in cores:
        if ar.infer_backend(core) == "torch":
            core = core.detach()
        a, shift = _scale(core)
        log_scale = log_scale + shift
        if pauli:
            scalar = a[..., 0] * min(1.0, alpha)
            other = [a[..., i] / max(1.0, alpha) for i in (1, 2, 3)]
        else:
            scalar = (a[..., 0] + a[..., 3]) / math.sqrt(2.0)
            other = ((a[..., 0] - a[..., 3]) / math.sqrt(2.0), a[..., 1], a[..., 2])

        def advance(m):
            return ar.do("conj", ar.do("transpose", m, (1, 0))) @ (env @ m)

        stay = advance(scalar)
        rise = sum(advance(m) for m in other)
        if resolve_weights:
            zero = ar.do("zeros_like", stay[:1])
            env = ar.do("concatenate", (stay, zero), 0) + ar.do("concatenate", (zero, rise), 0)
        else:
            # The physical norm of a weighted MPO alone costs O(N chi³).
            env = stay + rise
        env, shift = _scale(env)
        log_scale = log_scale + shift / 2
    bins = _host_array(env[:, 0, 0]).real
    if not np.all(np.isfinite(bins)) or bins.min() < -128 * len(cores) * np.finfo(bins.dtype).eps:
        raise FloatingPointError("DAOE Pauli weight contraction lost numerical precision")
    bins = np.maximum(bins.astype(float), 0.0)
    total = bins.sum()
    if total == 0:
        return -math.inf, tuple(0.0 for _ in bins)
    norm = float(_host_array(log_scale)) + math.log(total) / 2
    if not math.isfinite(norm):
        raise FloatingPointError("DAOE physical log norm is nonfinite")
    return norm, tuple(map(float, bins / total)) if resolve_weights else None


def _exp(x):
    if math.isnan(x):
        return math.nan
    return math.exp(x) if x < math.log(np.finfo(float).max) else math.inf


def _relative_change(weights, max_weight, gamma):
    """Exact relative HS displacement of the uncompressed diagonal action."""
    return math.hypot(
        *(
            math.sqrt(p) * math.expm1(-gamma * excess)
            for excess, p in enumerate(weights[max_weight + 1 :], 1)
        )
    )


def _bounded_gamma(weights, max_weight, cap, budget):
    """Largest allowed strength up to cap, from the pre-filter spectrum."""
    if _relative_change(weights, max_weight, cap) <= budget:
        return cap
    # Every affected string has excess >= 1. Its relative change is at
    # least 1-exp(-gamma), giving a tight bracket even for tiny budgets.
    tail = math.sqrt(math.fsum(weights[max_weight + 1 :]))
    fraction = budget / tail
    upper = min(cap, -math.log1p(-fraction) if fraction < 1.0 else 40.0)
    lower = 0.0
    for _ in range(64):
        mid = (upper + lower) / 2
        if mid == lower or mid == upper:
            break
        if _relative_change(weights, max_weight, mid) <= budget:
            lower = mid
        else:
            upper = mid
    return lower


class DampingSchedule:
    """One validated replay schedule, with transfer reuse across applications."""

    def __init__(
        self, nsites, damping, every, diagnostics, max_norm_ratio, max_relative_change=None
    ):
        if not isinstance(damping, PauliDampingMPO):
            raise TypeError("daoe must be a PauliDampingMPO")
        if damping.nsites != nsites:
            raise ValueError("DAOE filter length must match the MPO")
        if every is not None and (
            isinstance(every, bool) or not isinstance(every, Integral) or every < 1
        ):
            raise ValueError("daoe_every must be a positive gate count or None")
        if not isinstance(diagnostics, bool):
            raise TypeError("daoe_diagnostics must be bool")
        if max_norm_ratio is not None and (
            isinstance(max_norm_ratio, bool)
            or not isinstance(max_norm_ratio, Real)
            or not math.isfinite(max_norm_ratio)
            or max_norm_ratio < 1
        ):
            raise ValueError("daoe_max_norm_ratio must be finite and at least one")
        if max_relative_change is not None and (
            isinstance(max_relative_change, bool)
            or not isinstance(max_relative_change, Real)
            or not 0.0 <= max_relative_change <= 1.0
        ):
            raise ValueError("daoe_max_relative_change must be a finite fraction in [0, 1]")
        self.max_relative_change = (
            None if max_relative_change is None else float(max_relative_change)
        )
        self.is_identity = damping.is_identity or max_relative_change == 0
        self.damping = damping
        self.gamma = damping.gamma
        self.every = every
        self.inspect = diagnostics or max_norm_ratio is not None or max_relative_change is not None
        self.max_norm_ratio = max_norm_ratio
        self._signature = None
        self._cores = None
        self._roundoff = 0.0

    def due(self, step, period):
        return not self.is_identity and step % (self.every or period) == 0

    def transfers(self, like, before, *, pauli=False):
        damping = self.damping
        if self.max_relative_change is not None:
            self.gamma = _bounded_gamma(
                before[1], damping.max_weight, damping.gamma, self.max_relative_change
            )
        signature = (pauli, infer_backend_signature(like), self.gamma)
        if signature != self._signature:
            if self.gamma != damping.gamma:
                damping = PauliDampingMPO(damping.nsites, damping.max_weight, self.gamma)
            build = damping.to_pauli_transfer_cores if pauli else damping.to_matrix_unit_cores
            self._cores = build(like=like)
            # Ignore roundoff when the requested bound is exactly one.
            dtype = (
                np.float32 if ar.get_dtype_name(like) in {"float32", "complex64"} else np.float64
            )
            self._roundoff = 64 * len(self._cores) * np.finfo(dtype).eps
            self._signature = signature
        return self._cores

    def native_measurement(self, workspace):
        alpha = workspace.pauli_weight
        scale = workspace.scale_exponent * math.log(2.0)
        if self.inspect or alpha != 1.0:
            # A reweighted canonical center measures the storage metric.
            # Undo weighting locally in the diagnostic contraction only.
            return _spectrum(
                workspace.cores,
                pauli=True,
                alpha=alpha,
                log_scale=scale,
                resolve_weights=self.inspect,
            )
        center = workspace.cores[workspace.center]
        norm = float(_host_array(ar.do("linalg.norm", center)))
        return (
            (math.log(norm) if norm else -math.inf)
            + scale
            + len(workspace.cores) * math.log(2.0) / 2,
            None,
        )

    def record(self, step, before, after, *, protected, report=None):
        log_before, weights = before
        log_after, final_weights = after
        event = dict(
            after_gate=step,
            max_weight=self.damping.max_weight,
            gamma=self.gamma,
            compression="dmt" if protected else "svd",
            norm_before=_exp(log_before),
            norm_after=_exp(log_after),
            dmt_report=report,
        )
        if self.inspect:
            # Orthogonality gives the exact filter norm and displacement
            # without materializing the enlarged target or subtracting MPOs.
            exponents = [
                -self.gamma * max(0, i - self.damping.max_weight) for i in range(len(weights))
            ]
            attenuation = math.hypot(
                *(math.sqrt(x) * math.exp(e) for x, e in zip(weights, exponents))
            )
            displacement = _relative_change(weights, self.damping.max_weight, self.gamma)
            target = log_before + math.log(attenuation) if attenuation else -math.inf
            ratio = 1.0 if target == log_after == -math.inf else _exp(log_after - target)
            if self.max_norm_ratio is not None and (
                not math.isfinite(ratio) or ratio > self.max_norm_ratio + self._roundoff
            ):
                raise FloatingPointError(
                    f"DAOE recompression norm ratio {ratio:.8g} exceeds {self.max_norm_ratio:g} "
                    f"after gate {step}"
                )
            event.update(
                gamma_cap=self.damping.gamma,
                max_relative_change=self.max_relative_change,
                filter_relative_change=displacement,
                norm_filtered=_exp(target),
                recompression_norm_ratio=ratio,
                filter_hs_error=_exp(log_before + math.log(displacement)) if displacement else 0.0,
                weight_fractions_before=weights,
                weight_fractions_after=final_weights,
            )
        return event
