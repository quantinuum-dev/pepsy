"""Protected MPO splitting, using Quimb decompositions and Autoray.

White et al., PRB 97, 035127 (2018), and the traceless-operator variant
of Yi-Thomas et al., PRB 110 (2024), Appendix D. No Hilbert-space matrices
or Pauli-word expansion are used by the compression kernel.
"""

from __future__ import annotations

import cmath
from collections import OrderedDict
from copy import copy
from dataclasses import dataclass, field, replace
from functools import cached_property, lru_cache
from itertools import product
import math
from numbers import Integral, Real
import warnings

import autoray as ar
import numpy as np
from quimb.tensor.decomp import array_split

from .._internal.cutoff import dtype_auto_cutoff
from ..backends import to_float as _float
from ..backends._numpy_qr import _numpy_qr_workaround
from .pauli_mpo import (
    _array_like,
    _core_bond_dimensions,
    _create_like,
    _divide_real,
    _einsum,
    _host_array,
    _is_complex_array,
    _left_canonicalize_cores,
    _native_direct_sum,
    _normalize_where,
    _pauli_basis_tensor,
    _reshape,
    _transpose,
)
from .pauli_dmt_geometry import _maximal_regions, _normalize_regions, _tier_groups, _tier_limits
from ._pauli_dmt_sampling import PauliDMTSample, PauliDMTSummary, sample_density

__all__ = ["PauliDMTBondReport", "PauliDMTReport"]


class _ProtectedBudgetError(ValueError):
    """A protected rank bound, with data for temporary routing."""

    def __init__(self, bond, left, right, max_bond, *, required_bond=None):
        if required_bond is None:
            self.required_bond = left + right
            detail = f"{left} left, {right} right"
        else:
            self.required_bond = required_bond
            detail = f"resolved border with {left} left and {right} right directions"
        super().__init__(
            f"DMT bond {bond} needs a protected budget of {self.required_bond} "
            f"({detail}), exceeding max_bond={max_bond}."
        )


class _ProtectionPrecisionError(FloatingPointError):
    """No reliable completion was found and excess rank was not established."""


class _DensityNormError(FloatingPointError):
    """A rank-constrained cut could not meet the density norm bound."""

    def __init__(self, bond):
        super().__init__(f"DMT bond {bond} cannot satisfy the Frobenius norm bound for a trace-one density MPO.")


@dataclass(frozen=True)
class PauliDMTBondReport:
    """One split; weights use the input core basis norm.

    Pauli cores use the coefficient (normalized trace) norm; the ordinary
    MPO adapter reports physical Hilbert-Schmidt units.

    Protected ranks are zero when a fitting bond passes through without
    computing its protected bases; zero then means not computed.
    Optimized splits report residual_rank=None: their factors do not have
    a unique paper residual decomposition. Their discarded_weight measures
    the actual one-cut Frobenius error, not a retained residual SVD tail.
    ``measure_errors`` includes Pauli normalization in distances to the
    split's target. Under reweighting these use the stored coefficient metric.
    ``track_overlap`` records the split's ``global_hs_error`` and
    ``squared_hs_overlap`` from its canonical center. The running product
    and error sum cover all accepted splits since driver construction.
    ``protected_observable_errors`` gives absolute expectation defects in
    physical units, with the observable's scale included.
    ``rdm_sample`` measures physical regions at a sampled adjacent gate.
    ``protection_tier`` counts retained optional groups, or is None when
    the caller did not request a hierarchy.
    ``protected_rank_cost`` is the rank allocated to the accepted fixed
    border and ``residual_rank_budget`` is the remaining capacity before
    cutoff. Exact pass-throughs can leave both unmeasured. Each entry of
    ``tier_rejections`` records (level, reason, cost) in attempted order.
    ``active_observable_indices`` lists the zero-based requests that
    required channels during a native adaptive split. It is None when
    adaptive selection was disabled.
    ``neutral_tie_resolved`` records selection of a Hermitian subspace
    from a tied neutral spectrum during a native density split.
    """

    bond: int
    input_rank: int
    protected_left_rank: int
    protected_right_rank: int
    residual_rank: int | None
    final_bond: int
    discarded_weight: float
    support_discarded_weight: float
    constraint_error: float | None
    relative_constraint_error: float | None = None
    truncation_method: str = "paper"
    refinement_sweeps: int = 0
    constraints_relaxed: bool = False
    relative_density_error: float | None = None
    trace_relative_error: float | None = None
    preservation_errors: tuple[str, ...] = ()
    max_local_rdm_error: float | None = None
    rms_local_rdm_error: float | None = None
    global_hs_error: float | None = None
    density_norm_fallback: bool = False
    protected_observable_errors: tuple[float, ...] = ()
    squared_hs_overlap: float | None = None
    hs_overlap_product: float | None = None
    hs_error_sum: float | None = None
    rdm_sample: PauliDMTSample | None = None
    protection_tier: int | None = None
    protected_rank_cost: int | None = None
    residual_rank_budget: int | None = None
    requested_reserve: int = 0
    tier_rejections: tuple[tuple[int, str, int], ...] = ()
    active_observable_indices: tuple[int, ...] | None = None
    neutral_tie_resolved: bool = False

    @property
    def reserve_shortfall(self):
        """Rank unavailable for the requested reserve, or None for an unmeasured cut."""
        if self.residual_rank_budget is None:
            return None
        return max(0, self.requested_reserve - self.residual_rank_budget)


@dataclass(frozen=True)
class PauliDMTReport:
    """DMT diagnostics, separate from ordinary SVD norm-survival reports.

    ``check_regions`` is the resolved full-verification setting, not a
    certificate that no error occurred. Inspect ``preservation_errors``;
    disabled density-error measurements remain ``None``.
    The error fields describe the complete reported operation.
    Pauli TEBD with multiple gates reports errors on the individual bonds.
    With overlap tracking, ``hs_overlap_product`` and ``hs_error_sum`` span
    the driver's lifetime, including steps whose reports were discarded.
    ``protected_observable_errors`` compares complete sweep/interval targets,
    or aggregates maximum per-split defects for a multi-gate Pauli report.
    ``adjoint_defect`` is the Frobenius norm of the output minus its adjoint
    when measured by a native Symmray MPO sweep.
    ``adjoint_retry`` marks a repeated sweep with a wider spectral gap test.
    ``adjoint_correction_norm`` is the physical HS displacement of an
    accepted stabilization. Its separate bond reports describe the
    recompression of the Hermitian average.
    ``rdm_samples`` contains the physical checkpoints for this operation.
    The overlap and distance fields use the metric set by ``pauli_weight``.
    Persistent Pauli drivers attach a lifetime ``summary`` snapshot.
    """

    variant: str
    max_bond: int
    cutoff: float
    original_bond_dimensions: tuple
    final_bond_dimensions: tuple
    bond_reports: tuple
    cutoff_mode: str = "rel"
    constraint_mode: str = "strict"
    relative_density_error: float | None = None
    preservation_check: str = "raise"
    check_regions: bool = False
    update_errors: tuple[str, ...] = ()
    max_local_rdm_error: float | None = None
    rms_local_rdm_error: float | None = None
    global_hs_error: float | None = None
    protected_observable_errors: tuple[float, ...] = ()
    hs_overlap_product: float | None = None
    hs_error_sum: float | None = None
    rdm_samples: tuple[PauliDMTSample, ...] = ()
    pauli_weight: float = 1.
    summary: PauliDMTSummary | None = None
    adjoint_defect: float | None = None
    adjoint_retry: bool = False
    adjoint_correction_norm: float | None = None
    correction_bond_reports: tuple[PauliDMTBondReport, ...] = ()

    @property
    def preservation_errors(self):
        """Failed checks from this operation; warning mode still returns data."""
        return self.update_errors + tuple(error for bond in self.bond_reports for error in bond.preservation_errors)

    @property
    def max_relative_trace_error(self):
        values = [bond.trace_relative_error for bond in self.bond_reports
                  if bond.trace_relative_error is not None]
        return max(values, default=None)

    @property
    def relaxed_bonds(self):
        return tuple(b.bond for b in self.bond_reports if b.constraints_relaxed)

    @property
    def max_relative_density_error(self):
        values = [b.relative_density_error for b in self.bond_reports
                  if b.relative_density_error is not None]
        return max(values, default=None)

    @property
    def max_constraint_error(self):
        values = [b.constraint_error for b in self.bond_reports
                  if b.constraint_error is not None]
        return max(values, default=None)

    @property
    def max_relative_constraint_error(self):
        values = [b.relative_constraint_error for b in self.bond_reports
                  if b.relative_constraint_error is not None]
        return max(values, default=None)


def _dag(x):
    return ar.do("conj", _transpose(x, (1, 0)))


def _project_vectors(lv, rv, left_map, right_map):
    """Either isometry can be the identity in the original site coordinates."""
    return (lv if left_map is None else _dag(left_map) @ lv,
            rv if right_map is None else right_map @ rv)


def _norm(x):
    # A trace-one many-spin density operator has exponentially small Pauli
    # coefficients. Squaring them in an ordinary norm can underflow even
    # while the operator and all of its local marginals remain representable.
    if 0 in x.shape:
        return ar.do("linalg.norm", x)
    scale = ar.do("max", ar.do("abs", x))
    safe = ar.do("where", scale > 0, scale, ar.do("ones_like", scale))
    return scale * ar.do("linalg.norm", _divide_real(x, safe))


def _rank_above(spectrum, threshold):
    """Read only the rank, leaving the singular values on their backend."""
    return int(ar.do("sum", spectrum > threshold))


def _unit(x):
    # Normalize only trace *directions*. Their scales cancel in the constraints;
    # keeping them bounded prevents identity environments from underflowing.
    norm = _norm(x)
    safe = ar.do("where", norm > 0, norm, ar.do("ones_like", norm))
    return _divide_real(x, safe)


def _traced(core, trace_vector=None):
    """Contract the physical leg with its basis-specific trace covector."""
    if trace_vector is None:
        return core[:, :, 0]
    # Canonical cores often have physical-before-bond storage strides. Fusing
    # their virtual indices would copy the full tensor for this tiny reduction.
    return _einsum("abp,p->ab", core, trace_vector)


def _trace_scalar_data(cores, trace_vector=None, *, implicit_bridge=None):
    """Fresh normalized scalar contraction, independent of cached directions."""
    value = _create_like("ones", 1, cores[0])
    logarithm = ar.do("zeros_like", _norm(value))
    for i in range(len(cores) - 1, -1, -1):
        matrix = _traced(cores[i], trace_vector)
        if implicit_bridge is not None and implicit_bridge[0] < i < implicit_bridge[1]:
            # Contract each channel independently, preserving the flattened
            # (state, channel) order at both endpoints of the transfer.
            value = _reshape(matrix @ _reshape(value, (matrix.shape[1], -1)), (-1,))
        else:
            value = matrix @ value
        scale = _norm(value)
        safe = ar.do("where", scale > 0, scale, ar.do("ones_like", scale))
        value = _divide_real(value, safe)
        logarithm = logarithm + ar.do("log", safe)
    phase, logarithm = value.item(), _float(logarithm)
    if not cmath.isfinite(phase) or not math.isfinite(logarithm):
        raise FloatingPointError("DMT produced nonfinite scalar trace data.")
    return phase, logarithm


def _has_torch_grad(x):
    """Detect reverse or forward differentiation without loading Torch for other backends."""
    if ar.infer_backend(x) != "torch":
        return False
    from torch.autograd.forward_ad import unpack_dual

    return x.requires_grad or unpack_dual(x).tangent is not None


def _fixed_identity_bridge(op):
    """Check a shared bridge exactly on device. Differentiable inputs stay explicit."""
    backend = ar.infer_backend(op)
    if backend not in {"numpy", "torch", "cupy"} or op.shape[0] != op.shape[1]:
        return False
    if _has_torch_grad(op):
        return False
    channels = _create_like("eye", op.shape[0], op)
    physical = channels if op.shape[0] == op.shape[2] else _create_like("eye", op.shape[2], op)
    return ar.do("all", op == channels[:, :, None, None] * physical[None, None, :, :])


def _relative_scalar_defect(target, actual):
    phase, logarithm = target
    new_phase, new_logarithm = actual
    if not phase:
        return 0. if not new_phase else math.inf
    return abs(new_phase * math.exp(min(709., new_logarithm - logarithm)) - phase) / abs(phase)


def _trace_fraction(cores, trace_vector=None, *, center=0):
    """Global identity coefficient relative to the canonical centre norm.

    Per-bond environments are normalized and lose their magnitude, so they
    cannot distinguish a tiny roundoff trace from a resolved nonzero trace.
    Log scaling retains that magnitude without underflow on long chains.
    """
    v = _create_like("ones", 1, cores[0])
    norm = _norm(v)
    log_scale = ar.do("zeros_like", norm)
    nonzero = norm > 0
    for core in reversed(cores):
        v = _traced(core, trace_vector) @ v
        norm = _norm(v)
        nonzero = nonzero & (norm > 0)
        safe = ar.do("where", norm > 0, norm, ar.do("ones_like", norm))
        v = _divide_real(v, safe)
        log_scale = log_scale + ar.do("log", safe)
    centre_norm = _norm(cores[center])
    nonzero = nonzero & (centre_norm > 0)
    safe = ar.do("where", centre_norm > 0, centre_norm, ar.do("ones_like", centre_norm))
    exponent = ar.do("minimum", log_scale - ar.do("log", safe), ar.do("zeros_like", log_scale))
    fraction = ar.do("exp", exponent)
    # Keep the recurrence on the native device; only the final classification
    # needs a host scalar, avoiding a synchronization for every site.
    return _float(ar.do("where", nonzero, fraction, ar.do("zeros_like", fraction)))


def _cat(xs, axis):
    return ar.do("concatenate", tuple(xs), axis=axis)


def _qr(x):
    result = _numpy_qr_workaround(x)
    if result is not None:
        return result
    q, _, r = array_split(x, method="qr", absorb="right", cutoff=0.0)
    return q, r


def _lq(x):
    result = _numpy_qr_workaround(_transpose(x, (1, 0)))
    if result is not None:
        q, r = result
        return _transpose(r, (1, 0)), _transpose(q, (1, 0))
    left, _, right = array_split(x, method="qr", absorb="left", cutoff=0.0)
    return left, right


def _identity_product(r, core, width):
    """Propagate R[c,a,x] across A[a,b,p] in QR row (c,p), column (b,x) order."""
    n, m, p = core.shape
    # Fuse the channel x into the rows, avoiding a block-diagonal copy of A.
    gauge = _reshape(r, (r.shape[0], n, width))
    matrix = _reshape(_transpose(gauge, (0, 2, 1)), (-1, n)) @ _reshape(core, (n, -1))
    matrix = _reshape(matrix, (r.shape[0], width, m, p))
    return _reshape(_transpose(matrix, (0, 3, 2, 1)), (r.shape[0] * p, m * width))


def _svd(x, *, cutoff=0.0, cutoff_mode="rel", max_bond=None):
    info = {}
    u, s, vh = array_split(
        x, method="svd", absorb=None, cutoff=cutoff, cutoff_mode=cutoff_mode,
        max_bond=max_bond, renorm=False, info=info,
    )
    return u, s, vh, _float(info.get("error", 0.0))


def _epsilon(x):
    dtype = ar.get_dtype_name(x)
    return np.finfo(np.float32 if dtype in {"float32", "complex64"} else np.float64).eps


def _basis(vectors, rtol, *, require_gap=False):
    """Rank-reveal protected directions, protecting identity first."""
    scale = _float(_norm(vectors))
    if scale == 0:
        return vectors[:, :0]
    identity = vectors[:, :1]
    identity_norm = _norm(identity)
    ni = _float(identity_norm)
    q0 = _divide_real(identity, identity_norm) if ni else identity[:, :0]
    rest = vectors[:, 1:]
    if not rest.shape[1]:
        return q0
    if ni:
        rest = rest - q0 @ (_dag(q0) @ rest)
    u, s, _, _ = _svd(rest)
    rank = _rank_above(s, rtol * scale)
    if require_gap:
        # A change of coordinates can rotate a nearly dependent direction
        # even when its numerical rank stays the same.
        if ((rank and _float(s[rank - 1]) <= math.sqrt(rtol) * scale)
                or (rank < len(s) and _float(s[rank]) >= .25 * rtol * scale)):
            return None
    q = _cat((q0, u[:, :rank]), axis=1)
    # The retained columns are independent; QR removes projection roundoff
    # without choosing a different protected subspace or a complete basis.
    return _qr(q)[0] if q.shape[1] else q


def _refactor(left, right, absorb):
    """Canonicalize thin factors without truncating protected information."""
    # Only the side away from the new centre must be isometric. A second QR
    # and central SVD provide no extra canonical information needed by the
    # next update, and would refactor the protected data unnecessarily.
    if absorb == "right":
        left, r = _qr(left)
        right = r @ right
    else:
        q, r = _qr(_dag(right))
        left, right = left @ _dag(r), _dag(q)
    return left, right, 0.0


def _scaled_cutoff(cutoff, mode, scale, nsites, log_scale=0.):
    """Convert physical-MPO units to the scaled Pauli-centre units.

    Logarithms avoid overflow for long chains and extreme operator scales.
    Relative policies are already invariant under both scalings.
    """
    if cutoff == 0.0 or mode in {"rel", "rsum1", "rsum2"}:
        return cutoff
    power = 2 if mode == "sum2" else 1
    exponent = (math.log(cutoff) - power * (math.log(scale) + log_scale)
                - power * nsites * math.log(2.) / 2)
    return math.exp(min(exponent, math.log(np.finfo(float).max)))


def _preservation_policy(value):
    if not isinstance(value, str) or value not in {"raise", "warn", "off"}:
        raise ValueError("preservation_check must be 'raise', 'warn' or 'off'.")
    return value


def _preservation_failure(policy, kind, message, warned=None):
    if policy == "raise":
        raise FloatingPointError(message)
    if policy == "warn" and (warned is None or kind not in warned):
        warnings.warn(f"DMT {kind} preservation check failed; continuing. "
                      "See report.preservation_errors for measured errors.",
                      RuntimeWarning, stacklevel=3)
        if warned is not None:
            warned.add(kind)
    return message


def _schmidt_factors(matrix):
    u, spectrum, vh, _ = _svd(matrix)
    return u, spectrum, vh, _array_like(ar.do("diag", spectrum), matrix)


class _SplitTarget:
    """The same canonical matrix and lazy SVD for all tiers of one split."""

    def __init__(self, matrix, bond):
        # Rescale an exponentially small center before forming connected
        # correlations, SVD diagnostics and residual projections.
        scale = ar.do("max", ar.do("abs", matrix))
        self.safe = ar.do("where", scale > 0, scale, ar.do("ones_like", scale))
        value = _float(scale)
        if not np.isfinite(value):
            raise FloatingPointError(f"DMT bond {bond} has a nonfinite active matrix.")
        self.value = value if value > 0 else 1.0
        self.matrix = matrix
        self.scaled = _divide_real(matrix, self.safe)

    @cached_property
    def factors(self):
        return _schmidt_factors(self.scaled)


class _SchmidtCut:
    """Share projections and bases between attempts on the same bond matrix."""

    def __init__(self, matrix, left_vectors, right_vectors, *, target=None):
        self.original = matrix, left_vectors, right_vectors
        self.target = target
        self._bases = {}

    @cached_property
    def projected(self):
        matrix, left_vectors, right_vectors = self.original
        u, spectrum, vh, diagonal = (_schmidt_factors(matrix) if self.target is None
                                     else self.target.factors)
        return u, spectrum, vh, diagonal, _dag(u) @ left_vectors, vh @ right_vectors

    def bases(self, tolerance):
        if tolerance not in self._bases:
            *_, left_vectors, right_vectors = self.projected
            self._bases[tolerance] = _basis(left_vectors, tolerance), _basis(right_vectors, tolerance)
        return self._bases[tolerance]


def _split(matrix, left_vectors, right_vectors, *, max_bond, cutoff,
           variant, absorb, bond, diagnostics, cutoff_mode="rel", nsites=0,
           monitor_trace=False, _fully_protected=False, _strict_basis=False,
           truncation="paper", max_refinement_sweeps=8, constraint_mode="strict",
           constraint_weight=100., preservation_check="raise", _warned=None, density_norm_limit=None,
           reserve_rank=0, log_scale=0., scalar_observables=()):
    _preservation_policy(preservation_check)
    cut = matrix if isinstance(matrix, _SplitTarget) else _SplitTarget(matrix, bond)
    matrix, scaled, safe, value = cut.matrix, cut.scaled, cut.safe, cut.value
    working_cutoff = _scaled_cutoff(cutoff, cutoff_mode, value, nsites, log_scale)
    norm_limit = None if density_norm_limit is None else density_norm_limit / value
    schmidt = _SchmidtCut(scaled, left_vectors, right_vectors, target=cut)

    def relaxed(norm_fallback=False):
        from ._dmt_relax import relaxed_split

        # Score norm-driven retries by physical Frobenius error.
        left, right, report = relaxed_split(
            schmidt, max_bond=max_bond,
            absorb=absorb, bond=bond, weight=0. if norm_fallback else constraint_weight,
            norm_limit=norm_limit,
        )
        if norm_fallback:
            report = replace(report, density_norm_fallback=True)
        return left, right, report

    def exact(method):
        left, right, report = _split_scaled(
            scaled, left_vectors, right_vectors, max_bond=max_bond,
            cutoff=working_cutoff, cutoff_mode=cutoff_mode, variant=variant, absorb=absorb, bond=bond,
            # The final diagnostic is computed below in the original bond basis.
            diagnostics=False, _fully_protected=_fully_protected, _strict_basis=_strict_basis,
            truncation=method, max_refinement_sweeps=max_refinement_sweeps,
            norm_limit=norm_limit, _schmidt=schmidt, reserve_rank=reserve_rank,
        )
        # A positive cutoff can discard residual directions even if the
        # fixed border brings the final factor width back to the input rank.
        if scalar_observables and (report.discarded_weight or report.final_bond < report.input_rank):
            from ._dmt_observables import correct_observables

            left, right = correct_observables(
                scaled, left, right, left_vectors, right_vectors, scalar_observables,
                absorb=absorb, bond=bond)
            report = replace(report, discarded_weight=_float(_norm(scaled - left @ right)),
                             residual_rank=None, truncation_method=report.truncation_method + "+scalar")
        # The factor away from the center is isometric.
        if norm_limit is not None and not _float(_norm(right if absorb == "right" else left)) <= norm_limit:
            raise _DensityNormError(bond)
        return left, right, report

    try:
        left, right, report = exact(truncation)
    except (_ProtectedBudgetError, _ProtectionPrecisionError, _DensityNormError) as exc:
        norm_rejected = isinstance(exc, _DensityNormError)
        if constraint_mode == "strict" and (not norm_rejected or truncation == "optimized"):
            raise
        # A paper-budget rejection is not mathematical infeasibility. Try
        # compatible rank sharing before sacrificing any local constraints.
        if truncation != "optimized":
            try:
                left, right, report = exact("optimized")
            except (_ProtectedBudgetError, _ProtectionPrecisionError, _DensityNormError) as retry:
                if constraint_mode == "strict":
                    raise
                left, right, report = relaxed(norm_rejected or isinstance(retry, _DensityNormError))
        else:
            left, right, report = relaxed(norm_rejected)
    # Check the original matrix, not only the reconstructed Schmidt support.
    # Small absolute coefficient errors can be physically large on long chains.
    checked = preservation_check != "off"
    violation = relative = normwise = None
    errors = []
    if checked or diagnostics:
        violation, relative, normwise = _constraints(
            left, right, scaled, left_vectors, right_vectors,
            return_normwise=True,
        )
    tolerance = 16 * max(matrix.shape) * _epsilon(matrix)
    # A traceless operator can have exactly zero half-chain partial traces.
    # Relative residuals there measure roundoff divided by roundoff. Use a
    # normwise backward-error guard locally; verify physical marginals over
    # the complete standalone sweep separately below.
    if (checked and np.isfinite(normwise) and normwise > tolerance
            and constraint_mode == "relaxed" and not report.constraints_relaxed):
        left, right, report = relaxed()
        violation, relative, normwise = _constraints(
            left, right, scaled, left_vectors, right_vectors, return_normwise=True,
        )
    if checked and not np.isfinite(normwise):
        raise FloatingPointError(f"DMT bond {bond} produced nonfinite constraint data.")
    if checked and normwise > tolerance and not report.constraints_relaxed:
        errors.append(_preservation_failure(preservation_check, "constraint",
            f"DMT bond {bond} cannot preserve local trace data at this precision "
            f"(relative defect {normwise:.3g} > {tolerance:.3g}). "
            "Increase max_bond; for single precision, try float64/complex128.", _warned))
    relative_trace_error = None
    if norm_limit is not None or (checked and (monitor_trace or (report.constraints_relaxed and variant == "density"))):
        # Normwise checks can hide a large relative change to the trace when
        # it is tiny compared with the bond. Check the actual gated target;
        # this is a warning threshold, not a certificate for all marginals.
        a, b = left_vectors[:, :1], right_vectors[:, :1]
        target = _dag(a) @ scaled @ b
        actual = (_dag(a) @ left) @ (right @ b)
        target_abs = _float(_norm(target))
        trace_error = _float(_norm(actual - target))
        trace_tolerance = 32 * math.sqrt(_epsilon(matrix))
        if not np.isfinite(target_abs) or not np.isfinite(trace_error):
            raise FloatingPointError(f"DMT bond {bond} produced nonfinite trace data.")
        relative_trace_error = trace_error / target_abs if target_abs else (0. if not trace_error else float('inf'))
        if target_abs > 0 and relative_trace_error > trace_tolerance:
            if norm_limit is not None:
                raise FloatingPointError(
                    f"DMT density norm guard detected trace drift at bond {bond} ({relative_trace_error:.3g})."
                )
            errors.append(_preservation_failure(preservation_check, "trace",
                f"DMT bond {bond} cannot preserve the trace at this precision "
                f"(relative defect {relative_trace_error:.3g} > {trace_tolerance:.3g}). "
                "Try a higher working precision or bond dimension.", _warned))
    if absorb == "right":
        right = right * safe
    else:
        left = left * safe
    # The live center carries the scaled value. Absolute diagnostics use
    # the input coefficient units, including any external power of two.
    if log_scale:
        value = _rescale_norm(value, log_scale)
    report = replace(
        report, discarded_weight=report.discarded_weight * value,
        support_discarded_weight=report.support_discarded_weight * value,
        constraint_error=violation * value if violation is not None and (diagnostics or report.constraints_relaxed) else None,
        relative_constraint_error=relative if diagnostics or report.constraints_relaxed else None,
        trace_relative_error=relative_trace_error,
        preservation_errors=report.preservation_errors + tuple(errors),
    )
    return left, right, report


def _constraint_targets(matrix, lv, rv, *, normwise=False):
    """Own fixed-cut projections; callers must not reuse across target writes."""
    left_map = _dag(lv)
    target_left, target_right = left_map @ matrix, matrix @ rv
    norm = _float(_norm(matrix))
    targets = (_float(_norm(target_left)), _float(_norm(target_right)))
    denominators = (tuple(max(target, norm * _float(_norm(v)))
                          for target, v in zip(targets, (lv, rv))) if normwise else None)
    return left_map, target_left, target_right, norm, targets, denominators


def _constraints(left, right, matrix, lv, rv, *, return_normwise=False, _targets=None):
    if _targets is None:
        _targets = _constraint_targets(matrix, lv, rv, normwise=return_normwise)
    left_map, target_left, target_right, norm, targets, denominators = _targets
    errors = (
        _float(_norm((left_map @ left) @ right - target_left)),
        _float(_norm(left @ (right @ rv) - target_right)),
    )
    relative = max(error / (target or norm or 1.0)
                   for error, target in zip(errors, targets))
    if return_normwise:
        normwise = max(error / (target or 1.)
                       for error, target in zip(errors, denominators))
        return max(errors), relative, normwise
    return max(errors), relative


def _relative_density_defect(before, after):
    """Largest relative RDM Frobenius defect; common basis scales cancel.

    A zero reference and nonzero output has infinite relative error. Logs
    avoid dividing exponentially small many-site coefficient magnitudes.
    """
    largest = 0.
    for (target, tlog), (actual, alog) in zip(before, after):
        scale = max(tlog, alog)
        if scale == -math.inf:
            continue
        error = _float(_norm(actual * math.exp(alog-scale) - target * math.exp(tlog-scale)))
        if not error:
            continue
        exponent = math.log(error) + scale - tlog
        largest = max(largest, math.exp(exponent) if exponent < 709. else math.inf)
    return largest


def _rescale_norm(value, log_scale):
    if not value:
        return 0.
    try:
        return math.exp(math.log(value) + log_scale)
    except OverflowError:
        # Diagnostics can exceed float range while the stored MPO and the
        # protected construction remain finite. Keep that magnitude explicit.
        return math.inf


def _center_distances(target, actual):
    """Coefficient distance and log squared overlap in a common isometric frame."""
    # DMT is oblique. Norm survival alone loses the component of the
    # discarded operator parallel to the retained operator. Resolve small
    # angles from the orthogonal residual instead of subtracting from one.
    x, y = _unit(target), _unit(actual)
    projection = ar.do("sum", ar.do("conj", x) * y)
    residual = y - projection * x
    values = ar.do("stack", (_norm(actual - target), ar.do("abs", projection),
                             _norm(residual), ar.do("max", ar.do("abs", x))))
    error, parallel, perpendicular, nonzero = map(float, _host_array(values))
    if not nonzero or not (parallel or perpendicular):
        return error, None
    if parallel == 0.:
        return error, -math.inf
    if perpendicular <= parallel:
        return error, -math.log1p((perpendicular / parallel) ** 2)
    return error, 2 * (math.log(parallel) - math.log(math.hypot(parallel, perpendicular)))


def _canonical_difference_norm(target, actual):
    """Resolve small differences by canonicalizing their direct sum."""
    difference = _native_direct_sum(target, actual, sign=-1)
    return _float(_norm(_left_canonicalize_cores(difference)[-1]))


def _rdm_error_norms(before, after, log_scales):
    """Resolve physical Frobenius errors from pairs of scaled RDM panels."""
    errors = []
    for (target, tlog), (actual, alog), log_scale in zip(before, after, log_scales):
        scale = max(tlog, alog)
        if scale == -math.inf:
            errors.append(0.)
        else:
            error = _float(_norm(actual * math.exp(alog - scale) - target * math.exp(tlog - scale)))
            errors.append(_rescale_norm(error, scale + log_scale))
    return tuple(errors)


def _local_trace_data(cores, trace_vector=None):
    """All three-site coefficient panels with log-scaled identity environments.

    Linear chain cost, no 2**L factors, and no underflow from long identity
    strings. Normalized partial traces differ only by a common factor eight.
    """
    n = len(cores)
    size = min(3, n)
    one = _create_like("ones", 1, cores[0])

    def normalize(v):
        norm = _float(_norm(v))
        return (_divide_real(v, norm), math.log(norm)) if norm else (v, -math.inf)

    right = [None] * (n + 1)
    right[n] = one, 0.
    for j in reversed(range(n)):
        v, log = normalize(_traced(cores[j], trace_vector) @ right[j + 1][0])
        right[j] = v, log + right[j + 1][1]
    left, left_log, panels = one, 0., []
    for j in range(n - size + 1):
        panel = left
        for core in cores[j:j + size]:
            panel = _einsum('...a,abp->...pb', panel, core)
        panel = panel @ right[j + size][0]
        panel, log = normalize(panel)
        panels.append((panel, log + left_log + right[j + size][1]))
        left, log = normalize(left @ _traced(cores[j], trace_vector))
        left_log += log
    return panels


def _pair_trace_panels(cores, regions, traced, left, right, normalize):
    """Reuse open endpoint contractions across overlapping pair requests."""
    by_start = {}
    stops = set()
    for index, region in enumerate(regions):
        start, stop = sorted(region)
        by_start.setdefault(start, []).append((stop, index))
        stops.add(stop)

    right_blocks = {}
    for stop in stops:
        core = cores[stop]
        matrix = _reshape(_transpose(core, (0, 2, 1)), (-1, core.shape[1]))
        value = matrix @ _reshape(right[stop + 1][0], (-1, 1))
        value, log = normalize(_reshape(value, (core.shape[0], -1)))
        right_blocks[stop] = value, right[stop + 1][1] + log

    panels = [None] * len(regions)
    for start, ends in by_start.items():
        dl, dr, physical = cores[start].shape
        value = _reshape(left[start][0], (1, -1)) @ _reshape(cores[start], (dl, dr * physical))
        value, log = normalize(_transpose(_reshape(value, (dr, physical)), (1, 0)))
        scale = left[start][1] + log
        position = start + 1
        # Each next stop extends the same open left block. Normalizing at
        # every traced site retains the scaling used by the general path.
        for stop, index in sorted(ends):
            for site in range(position, stop):
                value, log = normalize(value @ traced[site])
                scale += log
            position = stop
            block, right_scale = right_blocks[stop]
            panel, log = normalize(value @ block, final=True)
            panels[index] = _reshape(panel, (-1,)), scale + right_scale + log
    return panels


def _region_trace_data(cores, regions, trace_vector=None):
    """Log-scaled panels, contracting kept indices from both ends.

    Splitting the kept sites balances the open physical dimensions. For a
    plaquette each half carries at most p**2 entries per bond, avoiding the
    one-sided p**3-by-bond intermediate before its final site. The join is
    exact and both halves retain independent logarithmic scale factors.
    """
    shared_pairs = len(regions) > 1 and all(len(region) == 2 for region in regions)
    maximal = regions if shared_pairs else _maximal_regions(regions)
    if len(maximal) < len(regions):
        parents = dict(zip(maximal, _region_trace_data(cores, maximal, trace_vector)))
        panels = []
        physical_dim = cores[0].shape[2]
        for region in regions:
            parent = next(r for r in maximal if set(region) <= set(r))
            panel, log_scale = parents[parent]
            panel = _reshape(panel, (physical_dim,) * len(parent))
            for axis in reversed(range(len(parent))):
                if parent[axis] not in region:
                    if trace_vector is None:
                        index = (slice(None),) * axis + (0,)
                        panel = panel[index]
                    else:
                        panel = ar.do("tensordot", panel, trace_vector, axes=((axis,), (0,)))
            panel = _reshape(panel, (-1,))
            norm = _float(_norm(panel))
            panels.append((_divide_real(panel, norm), log_scale + math.log(norm)) if norm
                          else (panel, -math.inf))
        return panels

    def normalize(value, *, final=False):
        # Intermediate panels need only bounded entries to avoid underflow.
        # Max scaling avoids a redundant Euclidean norm at every site.
        # Retain final Frobenius scaling for the guard's
        # common physical reference and public diagnostic tolerances.
        norm = _float(_norm(value) if final else ar.do("max", ar.do("abs", value)))
        return (_divide_real(value, norm), math.log(norm)) if norm else (value, -math.inf)

    n = len(cores)
    traced = [_traced(core, trace_vector) for core in cores]
    one = _create_like("ones", 1, cores[0])
    left = [(one, 0.)]
    last_start = max(min(region) for region in regions)
    first_stop = min(max(region) + 1 for region in regions)
    for j in range(last_start):
        value, log = normalize(left[-1][0] @ traced[j])
        left.append((value, left[-1][1] + log))
    right = [None] * (n + 1)
    right[n] = one, 0.
    for j in range(n - 1, first_stop - 1, -1):
        value, log = normalize(traced[j] @ right[j + 1][0])
        right[j] = value, right[j + 1][1] + log

    if shared_pairs:
        return _pair_trace_panels(cores, regions, traced, left, right, normalize)

    # A partial panel is reusable when it ends at the same bond and has
    # retained the same sites from that direction. Keep both the normalized
    # panel and this step's log so each region sums logs in its original order.
    # These caches belong to one set of cores. Bound their size even when
    # wider regions leave many physical indices open. Each direction retains
    # at most 128 panels with up to 8192 elements each.
    left_steps, right_steps = OrderedDict(), OrderedDict()
    shared = len(regions) > 1

    def step(value, site, kept, cache, *, from_right):
        key = site, kept
        if shared:
            cached = cache.get(key)
            if cached is not None:
                cache.move_to_end(key)
                return cached
        if kept[-1] != site:
            value = traced[site] @ value if from_right else value @ traced[site]
        else:
            core = cores[site]
            dl, dr, physical = core.shape
            if from_right:
                matrix = _reshape(_transpose(core, (0, 2, 1)), (-1, dr))
                value = _reshape(matrix @ value, (dl, -1))
            else:
                # Fuse the outgoing bond and restore physical-before-bond order.
                value = value @ _reshape(core, (dl, dr * physical))
                value = _transpose(_reshape(value, (-1, dr, physical)), (0, 2, 1))
                value = _reshape(value, (-1, dr))
        value, log = normalize(value)
        if shared and math.prod(value.shape) <= 8192:
            cache[key] = value, log
            if len(cache) > 128:
                cache.popitem(last=False)
        return value, log

    panels = []
    for region in regions:
        sites = set(region)
        start, stop = min(region), max(region) + 1
        cut = sorted(region)[len(region) // 2]
        v = _reshape(left[start][0], (1, -1))
        w = _reshape(right[stop][0], (-1, 1))
        log_scale = left[start][1] + right[stop][1]
        kept = ()
        for j in range(start, cut):
            if j in sites:
                kept += (j,)
            v, log = step(v, j, kept, left_steps, from_right=False)
            log_scale += log
        kept = ()
        for j in range(stop - 1, cut - 1, -1):
            if j in sites:
                kept += (j,)
            w, log = step(w, j, kept, right_steps, from_right=True)
            log_scale += log
        panel, log = normalize(v @ w, final=True)
        panels.append((_reshape(panel, (-1,)), log_scale + log))
    return panels


# Full sweeps rebuild their numerical workspace for each gate. This immutable
# plan depends only on the chain and the requested physical protection.
@lru_cache(maxsize=16)
def _region_patterns(regions, nsites, physical_dim=4, *, identity_label=0, selection="smallest"):
    """Sufficient protected strings for a tuple of regions, with identity first."""
    regions = _maximal_regions(regions)
    # Only crossing regions constrain a cut. Index them once rather than
    # repeating full-inventory subset tests and scans at every chain bond.
    # Keep their order so both cover tie-breaking and protected columns match.
    crossing = [[] for _ in range(nsites - 1)]
    for region in regions:
        for bond in range(min(region), max(region)):
            crossing[bond].append(region)
    return tuple(_region_pattern(active, bond, physical_dim, identity_label=identity_label,
                                 selection=selection)
                 for bond, active in enumerate(crossing))


def _region_pattern(regions, bond, physical_dim=4, *, identity_label=0, selection="smallest"):
    """One cut's plan; routed updates need only their currently active cut."""
    # Routing changes storage positions. Cache the actual crossing inventory,
    # not just the bond or physical lattice, and omit unrelated one-sided
    # regions whose constraints already follow from the two trace directions.
    crossing = tuple(sorted({r for r in regions if min(r) <= bond < max(r)}))
    return _region_pattern_cached(crossing, bond, physical_dim, identity_label, selection)


@lru_cache(maxsize=128)
def _region_pattern_cached(regions, bond, physical_dim, identity_label, selection):
    """Immutable string plans only; no current tensors or numerical ranks."""
    regions = _maximal_regions(regions)
    if selection in {"min_cover", "rank_aware"}:
        return _region_cover(regions, bond, physical_dim, identity_label)
    left, right = {(): None}, {(): None}
    for region in regions:
        ls = tuple(s for s in region if s <= bond)
        rs = tuple(s for s in region if s > bond)
        if not ls or not rs:
            continue
        side, sites = (left, ls) if len(ls) <= len(rs) else (right, rs)
        for labels in product(range(physical_dim), repeat=len(sites)):
            pattern = tuple((s, p) for s, p in zip(sites, labels) if p != identity_label)
            side[pattern] = None
    return tuple(left), tuple(right)


def _region_cover(regions, bond, physical_dim, identity_label, *, reverse=False):
    """Minimum physical-string cover of all requested cross-cut operators.

    Each edge is a product of one left and one right string. Protecting
    either endpoint fixes that expectation. A weighted minimum cut groups
    strings with identical support. Numerical virtual ranks can be smaller
    than these physical-string counts.
    """
    from .pauli_dmt_geometry import _support_cover

    return _support_cover(regions, bond, physical_dim, identity_label, reverse=reverse)


@lru_cache(maxsize=128)
def _region_projection_plan(patterns, boundary, from_right):
    """Group unique string prefixes by site and physical projection."""
    layers, columns = {}, []
    step = -1 if from_right else 1
    for pattern in patterns:
        ordered = pattern[::-1] if from_right else pattern
        boundary_label = None
        if ordered and ordered[-1][0] == boundary:
            ordered, boundary_label = ordered[:-1], ordered[-1][1]
        columns.append((ordered, boundary_label))
        if not ordered:
            continue
        end = 0
        for site in range(ordered[0][0], boundary, step):
            parent = ordered[:end]
            label = None
            if end < len(ordered) and ordered[end][0] == site:
                label = ordered[end][1]
                end += 1
            layers.setdefault(site, {}).setdefault(label, {})[ordered[:end]] = parent
    return tuple(
        (site, tuple((label, tuple(paths.items())) for label, paths in groups.items()))
        for site, groups in sorted(layers.items(), reverse=from_right)
    ), tuple(columns)


def _region_vectors(cores, bond, patterns, eye, environments):
    """Map physical strings to the active two-site virtual bases."""
    trace_vector = environments.trace_vector

    def physical(label):
        return eye[:, label] if label is not None else (
            eye[:, 0] if trace_vector is None else trace_vector)

    def project(side_patterns, boundary, from_right):
        layers, columns = environments.projection_plan(side_patterns, boundary, from_right)
        seeds = environments.right if from_right else environments.left
        offset = int(from_right)
        previous = {}
        for site, groups in layers:
            current = {}
            for label, paths in groups:
                inputs = [previous[parent] if parent else seeds[site + offset]
                          for _, parent in paths]
                transfer = (_traced(cores[site], physical(label)) if trace_vector is not None
                            else cores[site][:, :, 0 if label is None else label])
                if len(inputs) == 1:
                    vector, = inputs
                    values = (_unit(transfer @ vector if from_right else vector @ transfer),)
                else:
                    batch = ar.do("stack", inputs)
                    values = batch @ (_transpose(transfer, (1, 0)) if from_right else transfer)
                    # Normalize each direction using the same scaled norm as _unit.
                    scale = ar.do("amax", ar.do("abs", values), axis=1, keepdims=True)
                    safe = ar.do("where", scale > 0, scale, ar.do("ones_like", scale))
                    norms = scale * ar.do("linalg.norm", _divide_real(values, safe), axis=1, keepdims=True)
                    values = _divide_real(values, ar.do("where", norms > 0, norms, ar.do("ones_like", norms)))
                current.update((prefix, value) for (prefix, _), value in zip(paths, values))
            previous = current

        virtual = ar.do("stack", [previous[path] if path else seeds[boundary + offset]
                                  for path, _ in columns], axis=1)
        local = ar.do("stack", [physical(label) for _, label in columns], axis=1)
        products = (local[:, None, :] * virtual[None, :, :] if from_right
                    else ar.do("conj", virtual)[:, None, :] * local[None, :, :])
        return _reshape(products, (-1, len(columns)))

    # Only the string plans are cached. Each batch uses the current cores.
    environments.at(bond, bond + 2)
    return project(patterns[0], bond, False), project(patterns[1], bond + 1, True)


def _check_local_trace_data(before, after, *, norm, epsilon, n,
                            preservation_check="raise", _warned=None):
    if preservation_check == "off":
        return ()
    errors = []
    reference = max((log for _, log in before), default=-math.inf)
    if not math.isfinite(reference):
        reference = math.log(norm) if norm else 0.
    tolerance = 128 * n * epsilon
    for j, ((a, la), (b, lb)) in enumerate(zip(before, after)):
        # Saturating the exponential only concerns already enormous failures.
        aa = a * math.exp(min(80., la - reference))
        bb = b * math.exp(min(80., lb - reference))
        error = _float(_norm(aa - bb))
        if not np.isfinite(error):
            raise FloatingPointError(f"DMT window {j} produced nonfinite local-marginal data.")
        if error > tolerance:
            errors.append(_preservation_failure(preservation_check, "marginal",
                f"DMT cannot preserve local marginals at this precision "
                f"(window {j}, scaled defect {error:.3g} > {tolerance:.3g}). "
                "Increase max_bond; for single precision, try float64/complex128.", _warned))
    return tuple(errors)


def _refined_split(m, lv, rv, ql, qr, paper, *, max_bond, bond, diagnostics, **options):
    """Build the same optimized report in either orthonormal coordinate system."""
    from ._dmt_refine import refine_bond

    result = refine_bond(m, lv, rv, ql, qr, paper, max_bond=max_bond, bond=bond, **options)
    if result is None:
        return None
    left, right, discarded, method, sweeps, rank_cost = result
    violation, relative = _constraints(left, right, m, lv, rv) if diagnostics else (None, None)
    return left, right, PauliDMTBondReport(
        bond, min(m.shape), ql.shape[1], qr.shape[1], None, left.shape[1], discarded,
        0., violation, relative, method, sweeps, protected_rank_cost=rank_cost,
        residual_rank_budget=None if rank_cost is None else max_bond - rank_cost,
    )


def _try_direct_schur(m, lv, rv, rtol, *, variant, schmidt, max_bond, cutoff,
                      cutoff_mode, reserve_rank, **options):
    # Only a square cut has the same complete coordinates on both sides
    # before and after the Schmidt transform. Reuse prior tier work, if any.
    if not (
        variant == "density" and m.shape[0] == m.shape[1] > max_bond
        and (cutoff == 0. or cutoff_mode == "rel")
        and (schmidt is None or schmidt.target is None or "factors" not in vars(schmidt.target))
        and ar.infer_backend(m) in {"numpy", "torch"}
        and ar.get_dtype_name(m) in {"float64", "complex128"}
        and not any(_has_torch_grad(x) for x in (m, lv, rv))
    ):
        return None
    if ar.infer_backend(m) == "torch":
        from torch.linalg import LinAlgError
    else:
        from numpy.linalg import LinAlgError
    try:
        ql, qr = _basis(lv, rtol, require_gap=True), _basis(rv, rtol, require_gap=True)
        # A failed trial must never reject a protection tier. Leave tight
        # budgets and rank-sharing decisions to the full solver.
        if ql is None or qr is None or ql.shape[1] + qr.shape[1] > max_bond - reserve_rank:
            return None
        return _refined_split(
            m, lv, rv, ql, qr, None, direct=True, max_bond=max_bond, cutoff=cutoff,
            cutoff_mode=cutoff_mode, reserve_rank=reserve_rank, **options,
        )
    except LinAlgError:
        # A decomposition in Schmidt coordinates may still converge.
        return None


def _protected_residual(m, ql, qr, a=None, b=None, tau=None):
    """Free block of the operator or connected density, in Schmidt coordinates."""
    c = m if tau is None else m - (m @ b) @ ((_dag(a) @ m) / tau)
    residual = c - ql @ (_dag(ql) @ c)
    return residual - (residual @ qr) @ _dag(qr)


def _split_scaled(matrix, left_vectors, right_vectors, *, max_bond, cutoff,
                  variant, absorb, bond, diagnostics, cutoff_mode="rel", _strict_basis=False,
                  _fully_protected=False, truncation="paper",
                  max_refinement_sweeps=8, norm_limit=None, _schmidt=None, reserve_rank=0):
    # Protect the physical trace directions in the *original* canonical bond
    # basis, before doing any lossy SVD. An initial global-norm support cutoff
    # loses resolved local data on long chains (notably normalized mixtures).
    rtol = max(matrix.shape) * _epsilon(matrix)
    k = min(matrix.shape)
    lv, rv, m = left_vectors, right_vectors, matrix
    support_error = 0.0
    if variant == "density":
        a, b = lv[:, :1], rv[:, :1]
        tau = _dag(a) @ m @ b
        denominator = _float(_norm(a)) * _float(_norm(m)) * _float(_norm(b))
        if abs(tau.item()) <= 32 * rtol * denominator or denominator == 0:
            raise ValueError(
                "density DMT requires a numerically resolved nonzero trace. "
                "Increase max_bond or precision if the trace should be nonzero; "
                "use variant='operator' for genuinely traceless operators."
            )
    if k <= max_bond and (cutoff == 0.0 or _fully_protected):
        left, right = _qr(m) if absorb == "right" else _lq(m)
        violation, relative = _constraints(left, right, m, lv, rv) if diagnostics else (None, None)
        return left, right, PauliDMTBondReport(
            bond, k, 0, 0, 0, k, 0.0, support_error,
            violation, relative,
        )
    if truncation == "optimized":
        options = dict(max_bond=max_bond, bond=bond, cutoff=cutoff, cutoff_mode=cutoff_mode,
                       absorb=absorb, max_sweeps=max_refinement_sweeps, diagnostics=diagnostics,
                       norm_limit=norm_limit, reserve_rank=reserve_rank)
        direct = _try_direct_schur(m, lv, rv, rtol, variant=variant, schmidt=_schmidt, **options)
        if direct is not None:
            return direct

    # Identify every protected direction in the full Schmidt support.
    schmidt = _SchmidtCut(matrix, left_vectors, right_vectors) if _schmidt is None else _schmidt
    u, s, vh, m, lv, rv = schmidt.projected
    if variant == "density":
        a, b = lv[:, :1], rv[:, :1]
        tau = _dag(a) @ m @ b
    basis_rtol = rtol
    if not _strict_basis and truncation != "optimized":
        condition = _float(s[0] / s[-1]) if _float(s[-1]) else 1.0
        basis_rtol = min(1., 64 * rtol * max(1., condition))
    ql, qr = schmidt.bases(basis_rtol)
    p, q = ql.shape[1], qr.shape[1]
    if k <= max_bond and (p == k or q == k):
        # A complete protected side leaves no unprotected block to truncate.
        # Reconstructing it anyway adds avoidable roundoff, notably at chain
        # edges when a positive/automatic cutoff disables the early QR path.
        left, right = _qr(matrix) if absorb == "right" else _lq(matrix)
        violation, relative = _constraints(left, right, matrix, left_vectors, right_vectors) if diagnostics else (None, None)
        return left, right, PauliDMTBondReport(
            bond, k, p, q, 0, k, 0.0, support_error,
            violation, relative,
        )
    if k <= max_bond and p + q >= max_bond:
        # An already fitting operator is feasible even when the conservative
        # protected-plus-residual rank construction has no available budget.
        left, right = _qr(matrix) if absorb == "right" else _lq(matrix)
        violation, relative = _constraints(left, right, matrix, left_vectors, right_vectors) if diagnostics else (None, None)
        return left, right, PauliDMTBondReport(
            bond, k, p, q, 0, k, 0.0, support_error,
            violation, relative,
        )
    if truncation == "optimized":
        try:
            pl, pr, _ = _split_scaled(
                matrix, left_vectors, right_vectors, max_bond=max_bond, cutoff=cutoff,
                cutoff_mode=cutoff_mode, variant=variant, absorb=absorb, bond=bond,
                diagnostics=False, _strict_basis=True, _schmidt=schmidt, reserve_rank=reserve_rank,
            )
            paper = _dag(u) @ pl, pr @ _dag(vh)
        except _ProtectedBudgetError:
            paper = None
        left, right, report = _refined_split(m, lv, rv, ql, qr, paper, **options)
        return u @ left, right @ vh, report
    # The two trace constraints share one disconnected outer product.
    # Paired Symmray cuts protect the left endpoint of each crossing pair,
    # so the only right constraint is the trace.
    shared_trace = truncation == "paired" and variant == "density"
    budget = max_bond - p - q + int(shared_trace)
    if budget < 0:
        # A redundantly represented low-rank input may already fit. Accept
        # its SVD only if both the matrix and the original physical trace
        # data are preserved, rather than blindly rounding its support.
        rank = min(max_bond, s.shape[0])
        uc, sc, vc = u[:, :rank], s[:rank], vh[:rank]
        discarded = _float(_norm(s[rank:]))
        left, right = (uc, sc[:, None] * vc) if absorb == "right" else (uc * sc, vc)
        violation, relative = _constraints(left, right, matrix, left_vectors, right_vectors)
        if discarded <= rtol * _float(_norm(matrix)) and relative <= 64 * rtol:
            return left, right, PauliDMTBondReport(
                bond, k, p, q, 0, sc.shape[0], 0., discarded,
                violation if diagnostics else None, relative if diagnostics else None,
            )
        # This is a conservative construction bound, not a proof that no
        # lower-rank matrix completion satisfying the constraints exists.
        raise _ProtectedBudgetError(bond, p, q, max_bond)
    if budget < reserve_rank:
        # The optimized caller can still try a cheaper Schur completion.
        raise _ProtectedBudgetError(bond, p, q, max_bond - reserve_rank)
    residual = (_protected_residual(m, ql, qr, a, b, tau) if variant == "density"
                else _protected_residual(m, ql, qr))
    if budget:
        ur, sr, vr, discarded = _svd(residual, max_bond=budget, cutoff=cutoff,
                                     cutoff_mode=cutoff_mode)
        # Keep roundoff in the residual SVD from leaking into protected data.
        ur = ur - ql @ (_dag(ql) @ ur)
        vr = vr - (vr @ qr) @ _dag(qr)
        residual_left, residual_right = ur * sr, vr
        residual_rank = sr.shape[0]
    else:
        residual_left, residual_right = m[:, :0], m[:0, :]
        residual_rank, discarded = 0, _float(_norm(residual))
    if shared_trace:
        # _basis places the identity first. The extra left columns protect
        # only connected correlations, since the anchor already carries both
        # half-chain marginals. Never split the anchor by a second SVD.
        row = (_dag(a) @ m) / tau
        extra = ql[:, 1:]
        connected_rows = _dag(extra) @ m - (_dag(extra) @ m @ b) @ row
        x = _cat((m @ b, extra, residual_left), axis=1)
        y = _cat((row, connected_rows, residual_right), axis=0)
    else:
        km = m @ qr - ql @ (_dag(ql) @ m @ qr)
        fixed_right = _dag(qr)
        if variant == "density":
            row = _dag(a) @ m
            row = row - (row @ qr) @ _dag(qr)
            fixed_right = fixed_right + (_dag(qr) @ b) @ row / tau
        x = _cat((ql, km, residual_left), axis=1)
        y = _cat((_dag(ql) @ m, fixed_right, residual_right), axis=0)
    # In the zero-operator case at least one zero channel is still needed
    # for a valid tensor train. Normal cases have at most p+q+budget factors.
    if x.shape[1] == 0:
        x, y = m[:, :1] * 0, m[:1, :]
    left, right, final_support_error = _refactor(x, y, absorb)
    support_error = float(np.hypot(support_error, final_support_error))
    # Check the original physical constraint vectors, including directions
    # deemed dependent. Contract thin factors rather than materializing M'.
    violation, relative = _constraints(left, right, m, lv, rv)
    resolution = 64 * rtol * _float(_norm(m)) * max(
        1.0, _float(_norm(lv)), _float(_norm(rv)),
    )
    if not _strict_basis and (violation > resolution or relative > 16 * rtol):
        return _split_scaled(
            matrix, left_vectors, right_vectors, max_bond=max_bond,
            cutoff=cutoff, cutoff_mode=cutoff_mode, variant=variant, absorb=absorb, bond=bond,
            diagnostics=diagnostics, _strict_basis=True, _schmidt=schmidt, reserve_rank=reserve_rank,
        )
    report = PauliDMTBondReport(
        bond, k, p, q, residual_rank, left.shape[1], discarded,
        support_error, violation if diagnostics else None,
        relative if diagnostics else None,
        protected_rank_cost=max_bond - budget, residual_rank_budget=budget,
    )
    return u @ left, right @ vh, report


def _options(max_bond, cutoff, cutoff_mode, variant, dtype):
    if isinstance(max_bond, bool) or not isinstance(max_bond, Integral) or max_bond < 1:
        raise ValueError("max_bond must be a positive integer.")
    if cutoff == "auto":
        cutoff = dtype_auto_cutoff(dtype)
    try:
        cutoff = float(cutoff)
    except (TypeError, ValueError) as exc:
        raise ValueError("cutoff must be 'auto' or a finite nonnegative number.") from exc
    if not np.isfinite(cutoff) or cutoff < 0:
        raise ValueError("cutoff must be finite and nonnegative.")
    if variant not in {"density", "operator"}:
        raise ValueError("variant must be 'density' or 'operator'.")
    if cutoff_mode is None or (isinstance(cutoff_mode, str) and cutoff_mode.strip().lower() == "auto"):
        cutoff_mode = "rel"
    elif isinstance(cutoff_mode, str):
        cutoff_mode = cutoff_mode.strip().lower().replace("-", "_")
    if not isinstance(cutoff_mode, str) or cutoff_mode not in {"rel", "abs", "sum1", "rsum1", "sum2", "rsum2"}:
        raise ValueError("cutoff_mode must be 'auto', 'rel', 'abs', 'sum1', 'rsum1', 'sum2' or 'rsum2'.")
    return int(max_bond), cutoff, cutoff_mode, variant


class _TraceEnvironments:
    """Lazily valid normalized identity prefixes and suffixes; no state copy."""

    def __init__(self, cores, trace_vector=None):
        self.cores = cores
        self.trace_vector = trace_vector
        self.projection_plans = {}
        self.left = [None] * (len(cores) + 1)
        self.right = [None] * (len(cores) + 1)
        one = _create_like("ones", 1, cores[0])
        self.left[0], self.right[-1] = one, one
        self.left_valid, self.right_valid = 0, len(cores)

    def projection_plan(self, patterns, boundary, from_right):
        # Keep only the latest immutable geometry at each cut and side.
        # Workspace copies may share these plans, never projected vectors.
        key = boundary, from_right
        cached = self.projection_plans.get(key)
        if cached is None or cached[0] != patterns:
            cached = patterns, _region_projection_plan(patterns, boundary, from_right)
            self.projection_plans[key] = cached
        return cached[1]

    def invalidate(self, start, stop):
        self.left_valid = min(self.left_valid, start)
        self.right_valid = max(self.right_valid, stop)

    def at(self, start, stop):
        for i in range(self.left_valid, start):
            self.left[i + 1] = _unit(self.left[i] @ _traced(self.cores[i], self.trace_vector))
        self.left_valid = max(start, self.left_valid)
        for i in range(self.right_valid - 1, stop - 1, -1):
            self.right[i] = _unit(_traced(self.cores[i], self.trace_vector) @ self.right[i + 1])
        self.right_valid = min(stop, self.right_valid)
        return self.left[start], self.right[stop]


def _resolve_truncation(truncation, regions):
    if truncation is None:
        return "protected-svd" if regions is None else "optimized"
    return "protected-svd" if truncation == "paper" else truncation


def _refinement_options(truncation, max_refinement_sweeps, region_selection,
                        constraint_mode="strict", constraint_weight=100., *, symmetric=False):
    if truncation in {"paired", "paired-optimized", "paired-stabilized"}:
        if not symmetric:
            raise ValueError(f"{truncation} truncation requires a Symmray MPO.")
    elif truncation not in {"protected-svd", "optimized"}:
        raise ValueError("truncation must be 'protected-svd' or 'optimized'.")
    if (isinstance(max_refinement_sweeps, bool) or not isinstance(max_refinement_sweeps, Integral)
            or max_refinement_sweeps < 0):
        raise ValueError("max_refinement_sweeps must be a nonnegative integer.")
    if region_selection not in {"smallest", "min_cover", "rank_aware"}:
        raise ValueError("region_selection must be 'smallest', 'min_cover' or 'rank_aware'.")
    if constraint_mode not in {"strict", "relaxed"}:
        raise ValueError("constraint_mode must be 'strict' or 'relaxed'.")
    if (isinstance(constraint_weight, bool) or not isinstance(constraint_weight, Real)
            or not np.isfinite(constraint_weight) or constraint_weight < 0):
        raise ValueError("constraint_weight must be a finite nonnegative number.")


@dataclass(frozen=True)
class _RegionTier:
    """Cumulative protection inventory with its own structural caches.

    A retry changes the strings requested at the same cut. Separate caches
    keep a fallback from evicting the plans for more extensive protection.
    Only site and label indices may be shared across tensor updates.
    """

    regions: tuple
    patterns: tuple | None
    projection_plans: dict = field(default_factory=dict, compare=False)
    candidate_plans: dict = field(default_factory=dict, compare=False)


class _PauliDMTWorkspace:
    """Owned cores and persistent canonical/trace state for local sweeps.

    The Pauli default traces physical label zero. The ordinary MPO adapter
    supplies owned fused cores and their real matrix-unit trace covector.
    """

    def __init__(self, operator=None, *, max_bond, cutoff=0.0, cutoff_mode="rel", variant="density",
                 diagnostics=False, trace_guard="auto", regions=None,
                 _cores=None, _trace_vector=None, truncation=None, max_refinement_sweeps=8,
                 region_selection="smallest", constraint_mode="strict", constraint_weight=100.,
                 check_regions=True, preservation_check="raise", measure_errors=False,
                 _measure_bond_errors=True, protected_observables=(), observable_side="auto",
                 track_overlap=False, rdm_check_every=None, diagnostic_regions=None,
                 pauli_weight=1., region_tiers=(), tier_string_limit=None, tier_reserve_fraction=0.,
                 _observable_basis=None):
        from ._dmt_observables import normalize_observables

        protected_observables = normalize_observables(protected_observables)
        if not isinstance(check_regions, bool):
            raise ValueError("check_regions must be True or False.")
        if not isinstance(measure_errors, bool):
            raise ValueError("measure_errors must be True or False.")
        self.preservation_check = _preservation_policy(preservation_check)
        self.check_regions = check_regions and preservation_check != "off"
        self.measure_errors = measure_errors
        if not isinstance(track_overlap, bool):
            raise ValueError("track_overlap must be True or False.")
        self.track_overlap = track_overlap
        self._hs_overlap_log = 0. if track_overlap else None
        self._hs_error_sum = 0. if track_overlap else None
        self._measure_bond_errors = _measure_bond_errors
        self.window_errors = None
        self.warned_checks = set()
        truncation = _resolve_truncation(truncation, regions)
        _refinement_options(truncation, max_refinement_sweeps, region_selection,
                            constraint_mode, constraint_weight)
        self.truncation, self.max_refinement_sweeps = truncation, int(max_refinement_sweeps)
        self.region_selection = region_selection
        self.constraint_mode, self.constraint_weight = constraint_mode, float(constraint_weight)
        self.relative_density_error = None
        self.relaxation_warned = False
        if not (isinstance(trace_guard, bool) or trace_guard == "auto"):
            raise ValueError("trace_guard must be 'auto', True or False.")
        if operator is not None and operator.boundary != "open":
            raise NotImplementedError("DMT currently requires an open PauliMPO.")
        self.cores = list(operator.to_pauli_cores(copy=True) if _cores is None else _cores)
        self.trace_vector = _trace_vector
        self.physical_dim = self.cores[0].shape[2]
        self.pauli_units = _trace_vector is None
        self.regions = _normalize_regions(regions, len(self.cores), allow_empty=bool(protected_observables))
        if (isinstance(pauli_weight, bool) or not isinstance(pauli_weight, Real)
                or not math.isfinite(pauli_weight) or pauli_weight <= 0):
            raise ValueError("pauli_weight must be a finite positive number.")
        self.pauli_weight = float(pauli_weight)
        self.rdm_check_every = rdm_check_every
        self.gate_count = 0
        self.window_sample = None
        self.diagnostic_regions = _normalize_regions(diagnostic_regions, len(self.cores))
        if rdm_check_every is not None:
            if (isinstance(rdm_check_every, bool) or not isinstance(rdm_check_every, Integral)
                    or rdm_check_every <= 0 or variant != "density"):
                raise ValueError("rdm_check_every requires a positive integer and variant='density'.")
            if self.diagnostic_regions is None:
                k = min(3, len(self.cores))
                self.diagnostic_regions = self.regions or tuple(
                    tuple(range(j, j+k)) for j in range(len(self.cores)-k+1))
        elif self.diagnostic_regions is not None:
            raise ValueError("diagnostic_regions requires rdm_check_every.")
        self.region_candidate_plans = {}
        backends = {ar.infer_backend(a) for a in self.cores}
        if len(backends) != 1 or "symmray" in backends:
            raise TypeError("DMT requires homogeneous dense backend arrays.")
        if "cupy" in backends:
            from ..backends.config import _patch_unhashable_device_namespace_key

            _patch_unhashable_device_namespace_key()
        if any(ar.get_dtype_name(a) not in {"float32", "float64", "complex64", "complex128"}
               for a in self.cores):
            raise TypeError("DMT requires floating-point or complex coefficient cores.")
        if len({ar.get_dtype_name(a) for a in self.cores}) != 1:
            raise TypeError("DMT requires homogeneous core dtypes.")
        dtype = ar.get_dtype_name(self.cores[0])
        real_dtype = np.float32 if dtype in {"float32", "complex64"} else np.float64
        if self.pauli_weight != 1.:
            # A two-site similarity transformation can contain both
            # alpha**2 and its reciprocal on the storage backend.
            minimum = math.sqrt(np.finfo(real_dtype).tiny)
            if not minimum <= self.pauli_weight <= 1. / minimum:
                raise ValueError(f"pauli_weight exceeds the two-site scaling range for {dtype}.")
        if constraint_mode == "relaxed":
            # The relaxed metric and its inverse must both be representable
            # on the native backend; otherwise a finite Python scalar can
            # become zero/infinity after conversion to a lower-precision dtype.
            maximum = 1. / float(np.finfo(real_dtype).tiny) - 1.
            if float(constraint_weight) > maximum:
                raise ValueError(
                    f"constraint_weight is too large for {dtype}; "
                    f"use a value no larger than {maximum:.3g}."
                )
        self.max_bond, self.cutoff, self.cutoff_mode, self.variant = _options(
            max_bond, cutoff, cutoff_mode, variant, ar.get_dtype_name(self.cores[0]),
        )

        def plan(inventory):
            if inventory is None or region_selection == "rank_aware":
                return None
            # A balanced cut of a large window can have thousands of strings.
            # Defer such plans to actual splits. Exact pairs need none, and
            # a protected-budget failure may stop the sweep at its first cut.
            if all(self.physical_dim ** (len(r) // 2) <= self.max_bond for r in inventory):
                return _region_patterns(inventory, len(self.cores), self.physical_dim, selection=region_selection)
            return None

        self.region_patterns = plan(self.regions)
        self.tiers = []
        inventory = self.regions
        for extra in _tier_groups(self.regions, region_tiers, len(self.cores), constraint_mode):
            # A larger protected marginal fixes each contained marginal by
            # partial trace. Keep earlier groups intact for lower-tier retries.
            inventory = _maximal_regions(inventory + extra)
            self.tiers.append(_RegionTier(inventory, plan(inventory)))
        self.tier_string_limit = tier_string_limit
        self.reserve_rank = _tier_limits(
            self.max_bond, tier_reserve_fraction, tier_string_limit, has_tiers=bool(self.tiers),
            preplanned=all(tier.patterns is not None for tier in self.tiers),
        )
        self.original_bonds = _core_bond_dimensions(self.cores)
        self.diagnostics = diagnostics or constraint_mode == "relaxed"
        self.reports = []
        self.update_errors = []
        self.eye = _create_like("eye", self.physical_dim, self.cores[0])
        if not self.pauli_units:
            # Householder columns span matrix units with the trace direction
            # first. Appending trace to all matrix units instead is redundant:
            # its exact zero singular value can poison SVD backward formulas.
            # Rotate only protection vectors, never the stored MPO cores.
            v = self.eye[:, 0] - _unit(_trace_vector)
            denominator = ar.do("sum", ar.do("abs", v) ** 2)
            safe = ar.do("where", denominator > 0, denominator,
                         ar.do("ones_like", denominator))
            self.eye = self.eye - 2 * _einsum("p,q->pq", v, ar.do("conj", v)) / safe
        self.protected_physical = self.eye
        # One exact preparation, then move only as far as the next active pair.
        # Trust only a gauge bound to these actual cores/version tokens;
        # an arbitrary user-written info dictionary is not such a proof.
        known_center = (operator._known_canonical_center()
                        if operator is not None and _cores is None else None)
        self.center = len(self.cores) - 1 if known_center is None else known_center
        self.environments = _TraceEnvironments(self.cores, _trace_vector)
        self.observable_log_scale = 0.
        self.scale_exponent = 0
        self.set_protected_observables(protected_observables, side=observable_side, basis=_observable_basis)
        if self.pauli_units and variant == "density" and len(self.cores) >= -np.finfo(real_dtype).minexp - 16:
            self._prepare_long_density(known_center, np.finfo(real_dtype))
            self.observable_log_scale = self.scale_exponent * math.log(2.)
        elif known_center is None:
            self.move_center(0)
        if variant == "density":
            left, right = self.environments.at(self.center, self.center + 1)
            a = self.cores[self.center]
            value = left @ _traced(a, _trace_vector) @ right
            bound = _float(_norm(left)) * _float(_norm(a)) * _float(_norm(right))
            if abs(value.item()) <= 32 * max(a.shape) * _epsilon(a) * bound:
                raise ValueError(
                    "density DMT requires a numerically resolved nonzero trace. "
                    "Increase precision if the trace should be nonzero; "
                    "use variant='operator' for genuinely traceless operators."
                )
        if preservation_check == "off":
            self.monitor_trace = False
        elif trace_guard == "auto":
            # A connected density calculation declares nonzero trace. For raw
            # operators, do not divide by a trace that is only roundoff noise.
            self.monitor_trace = variant == "density" or (
                _trace_fraction(self.cores, _trace_vector, center=self.center) > 8 * _epsilon(self.cores[0])
            )
        else:
            self.monitor_trace = trace_guard

    def _prepare_long_density(self, known_center, limits):
        """Extract a fixed binary exponent before the QR sweep loses precision."""
        # A normalized, almost mixed Pauli product can shrink by a factor
        # of two per site. Inspect blocks only during initial preparation,
        # leaving headroom for a whole block before reaching subnormals.
        while True:
            a = self.cores[self.center]
            peak = _float(ar.do("max", ar.do("abs", a)))
            finished = known_center is not None or self.center == 0
            if 0 < peak < math.inf:
                exponent = math.frexp(peak)[1]
                if exponent < limits.minexp + 32 or (finished and self.scale_exponent):
                    # Exact powers of two preserve the dtype and gradient.
                    # Keep the multiplier itself representable as well.
                    shift = max(exponent, int(limits.minexp))
                    self.cores[self.center] = a * math.ldexp(1., -shift)
                    self.scale_exponent += shift
                    self._invalidate(self.center, self.center + 1)
            if finished:
                return
            self.move_center(max(0, self.center - 16))

    def snapshot_cores(self):
        """Restore a small overall scale without quantizing a single center."""
        if not self.scale_exponent:
            return self.cores
        n = len(self.cores)
        # Spread integer powers evenly. A prefix then differs from its
        # share of the total exponent by less than one binary digit.
        e = self.scale_exponent
        return [a * math.ldexp(1., (i + 1) * e // n - i * e // n)
                for i, a in enumerate(self.cores)]

    def set_protected_observables(self, observables, *, side="auto", basis=None):
        from ._dmt_observables import normalize_observables, prepare_observables

        observables = normalize_observables(observables)
        if side not in {"auto", "left", "right", "both", "scalar"}:
            raise ValueError("observable_side must be 'auto', 'left', 'right', 'both' or 'scalar'.")
        if observables and self.constraint_mode != "strict":
            raise ValueError("Exact protected_observables require constraint_mode='strict'.")
        self.observable_side = side
        self.observable_environments = prepare_observables(
            observables, self.cores, pauli_units=self.pauli_units, basis=basis,
            pauli_weight=self.pauli_weight,
            previous=getattr(self, "observable_environments", ()))
        self.observable_errors = None

    def _invalidate(self, start, stop):
        self.environments.invalidate(start, stop)
        for environment in self.observable_environments:
            environment.invalidate(start, stop)

    def move_center(self, target):
        # Commit each exact step so a later QR failure retains valid metadata.
        while self.center != target:
            following = self.center + (1 if target > self.center else -1)
            self._factor_interval(self.center, following)
            self.center = following

    def _factor_interval(self, start, target, *, bridge_width=1):
        """Transport the gauge exactly, optionally carrying implicit identity channels."""
        p = self.physical_dim
        for i in range(start, target):
            a = self.cores[i]
            dl, dr, _ = a.shape
            q, r = _qr(_reshape(_transpose(a, (0, 2, 1)), (dl * p, dr)))
            self.cores[i] = _transpose(_reshape(q, (dl, p, q.shape[1])), (0, 2, 1))
            # Fuse spectator legs so the gauge contraction uses backend GEMM
            # rather than a general einsum (costly for long, high-rank chains).
            neighbor = self.cores[i + 1]
            if bridge_width > 1 and i + 1 != target:
                # Store physical-before-bond, ready to reshape for the next QR.
                matrix = _identity_product(r, neighbor, bridge_width)
                self.cores[i + 1] = _transpose(_reshape(matrix, (r.shape[0], p, -1)), (0, 2, 1))
            else:
                matrix = r @ _reshape(neighbor, (dr, -1))
                self.cores[i + 1] = _reshape(matrix, (r.shape[0], neighbor.shape[1], p))
            self._invalidate(i, i + 2)
        for i in range(start, target, -1):
            a = self.cores[i]
            dl, dr, _ = a.shape
            left, right = _lq(_reshape(_transpose(a, (0, 2, 1)), (dl, p * dr)))
            self.cores[i] = _transpose(_reshape(right, (right.shape[0], p, dr)), (0, 2, 1))
            neighbor = self.cores[i - 1]
            if bridge_width > 1 and i - 1 != target:
                # A[a,b,p] L[b,x,c] -> (a*x,c,p) with x in the columns of L.
                matrix = (_reshape(_transpose(neighbor, (0, 2, 1)), (-1, neighbor.shape[1]))
                          @ _reshape(left, (neighbor.shape[1], -1)))
                matrix = _reshape(matrix, (neighbor.shape[0], p, bridge_width, left.shape[1]))
                matrix = _reshape(_transpose(matrix, (0, 2, 1, 3)), (-1, p, left.shape[1]))
                self.cores[i - 1] = _transpose(matrix, (0, 2, 1))
            else:
                matrix = _reshape(_transpose(neighbor, (0, 2, 1)), (-1, dl)) @ left
                self.cores[i - 1] = _transpose(
                    _reshape(matrix, (neighbor.shape[0], p, left.shape[1])), (0, 2, 1),
                )
            self._invalidate(i - 1, i + 1)

    def copy(self):
        """Copy mutable sweep metadata; array updates always replace cores."""
        workspace = copy(self)
        workspace.cores = list(self.cores)
        workspace.environments = copy(self.environments)
        workspace.environments.cores = workspace.cores
        workspace.environments.left = list(self.environments.left)
        workspace.environments.right = list(self.environments.right)
        workspace.original_bonds = _core_bond_dimensions(workspace.cores)
        workspace.reports = []
        workspace.update_errors = []
        workspace.warned_checks = set(self.warned_checks)
        workspace.region_candidate_plans = dict(self.region_candidate_plans)
        workspace.observable_environments = tuple(e.copy(workspace.cores) for e in self.observable_environments)
        workspace.observable_errors = None
        workspace.relative_density_error = None
        workspace.window_errors = None
        workspace.window_sample = None
        return workspace

    def _marginal_panels(self, cores):
        if self.regions is None:
            return _local_trace_data(cores, self.trace_vector)
        if not self.regions:
            return []
        return _region_trace_data(cores, self.regions, self.trace_vector)

    def _rdm_errors(self, before, after):
        sizes = ((min(3, len(self.cores)),) * len(before) if self.regions is None
                 else tuple(map(len, self.regions)))
        # Restore the 2**(N-k) trace factor and the 2**(k/2) Pauli norm.
        # These errors retain the storage weights. Only sample_density
        # removes those weights and normalizes the two traces separately.
        log_scales = ((len(self.cores) - .5 * size + self.scale_exponent) * math.log(2.) if self.pauli_units else 0.
                      for size in sizes)
        errors = _rdm_error_norms(before, after, log_scales)
        return (max(errors), math.hypot(*errors) / math.sqrt(len(errors))) if errors else (0., 0.)

    def _global_error(self, coefficient_error):
        log_scale = (.5 * len(self.cores) + self.scale_exponent) * math.log(2.) if self.pauli_units else 0.
        return _rescale_norm(coefficient_error, log_scale)

    def _measure_update(self, target, actual, before, after):
        # Canonicalize the difference itself to resolve small errors without
        # subtracting nearly equal overlaps. Exterior cores, if omitted, are
        # common isometries.
        error = self._global_error(_canonical_difference_norm(target, actual))
        self.window_errors = (*self._rdm_errors(before, after), error)

    def _check_window_regions(self, before, norm):
        after = self._marginal_panels(self.cores)
        if self.constraint_mode == 'strict':
            self.check_marginals(before, after, norm=norm)
        else:
            self.relative_density_error = _relative_density_defect(before, after)
        return after

    def apply_window(self, start, operator_cores, *, absorb="right", update="interval",
                     _cap_spectators=False):
        """Apply a physical transfer MPO and compress its affected interval.

        Transfer cores have axes (left, right, output, input). Outside the
        window the existing mixed canonical gauge is reused. Mutates this
        workspace: callers needing rollback must operate on ``copy()``.
        """
        operators = list(operator_cores)
        stop = start + len(operators) - 1
        if absorb == "auto":
            absorb = "right" if abs(self.center - start) <= abs(self.center - stop) else "left"
        p = self.physical_dim
        if (isinstance(start, bool) or not isinstance(start, Integral)
                or not operators or not 0 <= start <= stop < len(self.cores)
                or absorb not in {"left", "right"} or update not in {'interval', 'full'}):
            raise ValueError("Invalid DMT window or absorption direction.")
        sample = self._sample_due()
        # These diagnostics need all post-transfer cores before QR. Otherwise
        # compiled two-site gates can transport their shared bridge lazily.
        capture = self.measure_errors or sample or self.check_regions or self.observable_environments
        bridge = None
        if (not capture and len(operators) > 2 and all(op is operators[1] for op in operators[2:-1])
                and getattr(operators[1], "device", None) == getattr(self.cores[0], "device", None)):
            bridge = operators[1]
        bridge_width = None
        bond = 1
        previous = None
        for op in operators:
            if (len(op.shape) != 4 or op.shape[0] != bond or tuple(op.shape[2:]) != (p, p)
                    or ar.infer_backend(op) != ar.infer_backend(self.cores[0])
                    or ar.get_dtype_name(op) != ar.get_dtype_name(self.cores[0])):
                raise ValueError("Transfer cores must have matching bonds, physical shape, backend and dtype.")
            # Repeated identity bridges share storage. Recheck them on each
            # application since callers can mutate externally supplied cores.
            if op is not previous:
                finite = ar.do("all", ar.do("isfinite", op))
                if op is bridge and bool(finite & _fixed_identity_bridge(op)):
                    bridge_width = op.shape[0]
                elif not bool(finite):
                    raise ValueError("Transfer cores must be finite.")
            previous = op
            bond = op.shape[1]
        if bond != 1:
            raise ValueError("Transfer MPO must have open boundary bonds of dimension one.")
        near, far = (start, stop) if absorb == "right" else (stop, start)
        self.move_center(near)
        groups = None
        if bridge_width == 4 and p == 4 and update == "interval":
            from ._dmt_zz import prepare_blocks

            groups = prepare_blocks(self, operators, start, stop, far)
        for i, op in enumerate(operators, start):
            if bridge_width is not None and start < i < stop:
                continue
            a = self.cores[i]
            self.cores[i] = _reshape(_einsum("abp,xyqp->axbyq", a, op),
                                     (a.shape[0] * op.shape[0], a.shape[1] * op.shape[1], p))
        self._invalidate(start, stop + 1)
        # Cached maps also define the local guards. Check their scalar target
        # independently, without paying for a complete regional-density scan.
        # A one-site interval action performs no post-target factorization or
        # truncation. Its finite/resolved-density check below is sufficient;
        # two identical full-chain trace contractions would add no check.
        implicit_bridge = (start, stop) if bridge_width is not None else None
        target_trace = (_trace_scalar_data(self.cores, self.trace_vector, implicit_bridge=implicit_bridge)
                        if self.monitor_trace and (len(operators) > 1 or update == 'full') else None)
        # A one-site interval with no spectator sweep leaves the exact
        # post-transfer cores untouched. Both expectation reads are identical.
        observable_before = (tuple(e.read(self.cores, reuse=True) for e in self.observable_environments)
                             if len(operators) > 1 or update == 'full' or _cap_spectators else ())
        # A transfer is one gate even when it crosses several bonds. Each
        # split replaces cores, so references preserve the exact post-gate
        # target without copying its expanded tensors for the whole sweep.
        target_cores = tuple(self.cores) if self.measure_errors or sample else None
        before = self._marginal_panels(self.cores) if self.check_regions else None
        # Thin QR/LQ limits bonds to the dimensions supported by the cores.
        # Keep the entire represented target for the protected splits below.
        if groups is not None:
            from ._dmt_zz import factor_blocks

            factor_blocks(self.cores, far, near, groups)
            self._invalidate(start, stop + 1)
        elif bridge_width is None:
            self._factor_interval(far, near)
        else:
            self._factor_interval(far, near, bridge_width=bridge_width)
        self.center = near
        norm = _float(_norm(self.cores[near]))
        if not np.isfinite(norm):
            raise FloatingPointError('DMT transfer produced a nonfinite canonical center.')
        if len(operators) == 1 and self.variant == 'density':
            left, right = self.environments.at(near, near + 1)
            a = self.cores[near]
            trace = left @ _traced(a, self.trace_vector) @ right
            bound = _float(_norm(left))*norm*_float(_norm(right))
            if abs(trace.item()) <= 32*max(a.shape)*_epsilon(a)*bound:
                raise ValueError('density DMT requires a numerically resolved nonzero trace.')
        bonds = range(start, stop) if absorb == "right" else range(stop - 1, start - 1, -1)
        if update == 'full':
            bonds = range(len(self.cores)-1) if absorb == 'right' else range(len(self.cores)-2, -1, -1)
        checks = self.check_regions
        # With tiers, different bonds can protect different inventories.
        # The final mandatory-region check cannot verify optional groups
        # retained only on individual cuts.
        if self.constraint_mode == 'strict' and not self.tiers:
            self.check_regions = False
        try:
            for i in bonds:
                self.split_pair(i, absorb=absorb, _reuse_square=groups is not None)
        finally:
            self.check_regions = checks
        if target_trace is not None:
            actual_trace = _trace_scalar_data(self.cores, self.trace_vector)
            error = _relative_scalar_defect(target_trace, actual_trace)
            if not np.isfinite(error) or error > 32 * math.sqrt(_epsilon(self.cores[0])):
                message = _preservation_failure(
                    self.preservation_check, "trace",
                    f"DMT window [{start}, {stop}] changed its target trace "
                    f"(fresh relative defect {error:.3g}).", self.warned_checks)
                if self.reports:
                    last = self.reports[-1]
                    self.reports[-1] = replace(
                        last, preservation_errors=last.preservation_errors + (message,))
                else:
                    self.update_errors.append(message)
        if before is not None:
            after = self._check_window_regions(before, norm)
        # An ordinary MPO can arrive with oversized spectator bonds. Cap
        # them after the exact action and include that sweep in its report.
        cap_spectators = _cap_spectators and any(a.shape[1] > self.max_bond for a in self.cores[:-1])
        if cap_spectators:
            self.compress_sweep()
            if before is not None:
                after = self._check_window_regions(before, norm)
        if observable_before:
            from ._dmt_observables import observable_errors

            self.observable_errors = observable_errors(
                observable_before, tuple(e.read(self.cores, reuse=True) for e in self.observable_environments),
                log_scale=self.observable_log_scale)
        if self.measure_errors:
            if all(a is b for a, b in zip(target_cores, self.cores)):
                self.window_errors = (0., 0., 0.)
            else:
                if before is None:
                    before = self._marginal_panels(target_cores)
                    after = self._marginal_panels(self.cores)
                active = slice(start, stop + 1) if update == 'interval' and not cap_spectators else slice(None)
                self._measure_update(target_cores[active], self.cores[active], before, after)
        if sample:
            self.window_sample = sample_density(target_cores, self.cores, self.center,
                                                self.diagnostic_regions, self.gate_count + 1, self.pauli_weight,
                                                self.scale_exponent)
        self.gate_count += 1

    def _sample_due(self):
        return self.rdm_check_every is not None and (self.gate_count + 1) % self.rdm_check_every == 0

    def _use_tier(self, tier):
        """Switch geometry only. Trace environments still describe the same cores."""
        self.regions = tier.regions
        self.region_patterns = tier.patterns
        self.environments.projection_plans = tier.projection_plans
        self.region_candidate_plans = tier.candidate_plans

    def split_pair(self, bond, transfer=None, *, absorb="right", density_norm_limit=None,
                   _reuse_square=False):
        p = self.physical_dim
        if not bond <= self.center <= bond + 1:
            self.move_center(bond if self.center < bond else bond + 1)
        a, b = self.cores[bond:bond + 2]
        dl, dr = a.shape[0], b.shape[1]
        left_map = right_map = None
        if transfer is None:
            # Reuse the canonical pair's existing bond, avoiding an enlarged
            # (4 chi)-square SVD when no physical gate increased its rank.
            am = _reshape(_transpose(a, (0, 2, 1)), (dl * p, a.shape[1]))
            bm = _reshape(_transpose(b, (0, 2, 1)), (b.shape[0], dr * p))
            # On the fixed block sweep the opposite core is isometric. A
            # square center already spans the full row/column coordinates,
            # so its outer map can stay the implicit identity (None).
            if self.center == bond:
                if _reuse_square and am.shape[0] == am.shape[1]:
                    matrix = am
                else:
                    left_map, matrix = _qr(am)
                right_map = bm
            else:
                if _reuse_square and bm.shape[0] == bm.shape[1]:
                    matrix = bm
                else:
                    matrix, right_map = _lq(bm)
                left_map = am
        else:
            theta = _einsum("abp,bcq->apqc", a, b)
            theta = _einsum("PQpq,apqb->aPQb", _reshape(transfer, (p, p, p, p)), theta)
            matrix = _reshape(theta, (p * dl, p * dr))
        # Every retry sees the same pair. Only the protected vectors and
        # their projections change. Keep no factorization across writes.
        target = _SplitTarget(matrix, bond)
        args = bond, transfer, absorb, density_norm_limit, target, left_map, right_map
        if not self.tiers:
            return self._split_pair(*args)
        # A budget rejection happens before tensor writeback. Retry the
        # same target with one fewer optional group, never a relaxed SVD.
        base = _RegionTier(self.regions, self.region_patterns, self.environments.projection_plans,
                           self.region_candidate_plans)
        rejected = []
        try:
            for level in range(len(self.tiers), -1, -1):
                group = self.tiers[level-1] if level else base
                if level and self.tier_string_limit is not None:
                    # Count both trace columns before projecting. Numerical
                    # ranks may be smaller. The mandatory tier always runs.
                    count = sum(map(len, group.patterns[bond]))
                    if count > self.tier_string_limit:
                        rejected.append((level, "strings", count))
                        continue
                self._use_tier(group)
                try:
                    # Mandatory regions take precedence even when the reserve
                    # cannot be met. Report the shortfall on the accepted cut.
                    report = self._split_pair(*args, reserve_rank=self.reserve_rank if level else 0)
                except _ProtectedBudgetError as exc:
                    if not level:
                        raise
                    reason = ("reserve" if self.max_bond - self.reserve_rank < exc.required_bond <= self.max_bond
                              else "budget")
                    rejected.append((level, reason, exc.required_bond))
                    continue
                self.reports[-1] = replace(report, protection_tier=level, requested_reserve=self.reserve_rank,
                                           tier_rejections=tuple(rejected))
                return self.reports[-1]
        finally:
            self._use_tier(base)

    def _split_pair(self, bond, transfer, absorb, density_norm_limit, target, left_map, right_map,
                    *, reserve_rank=0):
        p = self.physical_dim
        dl, dr = self.cores[bond].shape[0], self.cores[bond+1].shape[1]
        matrix = target.matrix
        # An exact zero-cutoff factorization cannot change a requested
        # marginal. Keep its trace/finite guards but avoid constructing the
        # potentially exponential region maps when no diagnostics need them.
        exact_pair = (not self.diagnostics and self.cutoff == 0.0
                      and min(matrix.shape) <= self.max_bond)
        rank_aware = self.regions is not None and self.region_selection == "rank_aware" and not exact_pair
        if self.regions is None or exact_pair:
            left_env, right_env = self.environments.at(bond, bond + 2)
            eye = self.protected_physical[:, :1] if exact_pair else self.protected_physical
            lv = _reshape(_einsum("a,pm->apm", ar.do("conj", left_env), eye), (dl * p, eye.shape[1]))
            rv = _reshape(_einsum("pm,b->pbm", eye, right_env), (dr * p, eye.shape[1]))
        elif rank_aware:
            from ._dmt_region_selection import rank_aware_plan, rank_aware_vectors

            cached = self.region_candidate_plans.get(bond)
            if cached is None or cached[0] != self.regions:
                # Routing can change the physical site sets at the same cut.
                # Retain only its latest immutable plan, bounding cache size
                # by chain length rather than by the number of routed gates.
                cached = self.regions, rank_aware_plan(self.regions, bond, p)
                self.region_candidate_plans[bond] = cached
            lv, rv = rank_aware_vectors(
                self.cores, bond, self.regions, self.eye, self.environments,
                target, left_map, right_map, plan=cached[1],
            )
        else:
            patterns = (self.region_patterns[bond] if self.region_patterns is not None else
                        _region_pattern(self.regions, bond, p, selection=self.region_selection))
            lv, rv = _region_vectors(self.cores, bond, patterns, self.eye, self.environments)
        if not rank_aware:
            lv, rv = _project_vectors(lv, rv, left_map, right_map)
        observable_vectors = []
        if self.observable_environments and not exact_pair:
            from ._dmt_observables import augment_vectors

            for environment in self.observable_environments:
                ol, opr, logarithm = environment.vectors(bond)
                if left_map is not None:
                    ol = _array_like(_dag(left_map), ol) @ ol
                if right_map is not None:
                    opr = _array_like(right_map, opr) @ opr
                observable_vectors.append((ol, opr, logarithm))
            if self.observable_side != "scalar":
                lv, rv = augment_vectors(lv, rv, observable_vectors, matrix=matrix, side=self.observable_side)
        left, right, report = _split(
            target, lv, rv, max_bond=self.max_bond, cutoff=self.cutoff,
            cutoff_mode=self.cutoff_mode, nsites=len(self.cores) if self.pauli_units else 0,
            variant=self.variant,
            absorb=absorb, bond=bond, diagnostics=self.diagnostics,
            truncation=self.truncation, max_refinement_sweeps=self.max_refinement_sweeps,
            constraint_mode=self.constraint_mode, constraint_weight=self.constraint_weight,
            monitor_trace=self.monitor_trace,
            preservation_check=self.preservation_check, _warned=self.warned_checks,
            density_norm_limit=density_norm_limit, reserve_rank=reserve_rank,
            scalar_observables=observable_vectors if self.observable_side == "scalar" else (),
            log_scale=self.scale_exponent * math.log(2.),
            # At an open boundary the corresponding trace environment is
            # scalar, so the four physical directions span that entire side.
            _fully_protected=self.regions is None and transfer is not None and (
                bond == 0 or bond + 2 == len(self.cores)),
        )
        if observable_vectors:
            from ._dmt_observables import observable_errors

            before, after, failures = [], [], []
            for index, (ol, opr, logarithm) in enumerate(observable_vectors):
                expected = _einsum("au,au->", ar.do("conj", ol), _array_like(matrix, ol) @ opr).item()
                actual = _einsum("uk,ku->", _dag(ol) @ _array_like(left, ol), _array_like(right, opr) @ opr).item()
                if not cmath.isfinite(expected) or not cmath.isfinite(actual):
                    raise FloatingPointError("DMT produced nonfinite protected observable data.")
                logarithm = _float(logarithm)
                before.append((expected, logarithm))
                after.append((actual, logarithm))
                bound = _float(_norm(matrix)) * _float(_norm(ol)) * _float(_norm(opr))
                defect = abs(actual - expected) / (bound or 1.)
                if self.preservation_check != "off" and defect > 128 * len(self.cores) * _epsilon(matrix):
                    failures.append(_preservation_failure(self.preservation_check, "observable",
                        f"DMT cannot preserve observable {index} at bond {bond} (scaled defect {defect:.3g}).", self.warned_checks))
            report = replace(report, protected_observable_errors=observable_errors(
                                 before, after, log_scale=self.observable_log_scale),
                             preservation_errors=report.preservation_errors + tuple(failures))
        # The split has passed the rank budget and has not written either
        # core. Defer diagnostic QR and marginal scans until here so a
        # rejected tier pays for neither. For an adjacent gate the exact
        # target is in the matrix. Interval gates already updated the cores.
        check_regions = self.check_regions
        measure_errors = self.measure_errors and self._measure_bond_errors
        sample = transfer is not None and self._sample_due()
        if check_regions or measure_errors or sample:
            target_cores = list(self.cores)
            if transfer is not None:
                exact_left, exact_right = _qr(matrix)
                exact_rank = exact_left.shape[1]
                target_cores[bond] = _transpose(_reshape(exact_left, (dl, p, exact_rank)), (0, 2, 1))
                target_cores[bond + 1] = _transpose(_reshape(exact_right, (exact_rank, p, dr)), (0, 2, 1))
            if check_regions or measure_errors:
                before_regions = self._marginal_panels(target_cores)
        if self.track_overlap:
            # The exterior cores and the thin QR/LQ maps are isometries.
            # Compare the factors before expanding into the site tensors.
            distance, log_overlap = _center_distances(matrix, left @ right)
            global_error = self._global_error(distance)
        elif measure_errors:
            global_error = self._global_error(_float(_norm(left @ right - matrix)))
        if left_map is not None:
            left = left_map @ left
        if right_map is not None:
            right = right @ right_map
        rank = left.shape[1]
        new_left = _transpose(_reshape(left, (dl, p, rank)), (0, 2, 1))
        new_right = _transpose(_reshape(right, (rank, p, dr)), (0, 2, 1))
        if check_regions or measure_errors or sample:
            candidate = list(self.cores)
            candidate[bond], candidate[bond + 1] = new_left, new_right
        if check_regions or measure_errors:
            after_regions = self._marginal_panels(candidate)
        if sample:
            checkpoint = sample_density(target_cores, candidate, bond + (absorb == "right"),
                                        self.diagnostic_regions, self.gate_count + 1, self.pauli_weight,
                                        self.scale_exponent)
            report = replace(report, rdm_sample=checkpoint)
        if measure_errors:
            peak, rms = self._rdm_errors(before_regions, after_regions)
            report = replace(report, max_local_rdm_error=peak, rms_local_rdm_error=rms,
                             global_hs_error=global_error)
        if check_regions:
            if self.constraint_mode == "strict":
                errors = _check_local_trace_data(before_regions, after_regions,
                                        norm=_float(_norm(matrix)), epsilon=_epsilon(matrix),
                                        n=len(self.cores), preservation_check=self.preservation_check,
                                        _warned=self.warned_checks)
                report = replace(report, preservation_errors=report.preservation_errors + errors)
            else:
                self.relative_density_error = _relative_density_defect(before_regions, after_regions)
                report = replace(report, relative_density_error=self.relative_density_error)
        if report.constraints_relaxed and not self.relaxation_warned:
            warnings.warn(
                "DMT local-density constraints were relaxed to respect max_bond; "
                "inspect the compression report for density errors.", RuntimeWarning, stacklevel=3,
            )
            self.relaxation_warned = True
        if self.track_overlap:
            # Only record accepted splits. A trial interval owns a shallow
            # workspace copy, so failed intervals cannot advance these scalars.
            self._hs_error_sum += global_error
            if log_overlap is None or self._hs_overlap_log is None:
                self._hs_overlap_log = None
            else:
                self._hs_overlap_log += log_overlap
            report = replace(
                report, global_hs_error=global_error,
                squared_hs_overlap=None if log_overlap is None else math.exp(log_overlap),
                hs_overlap_product=self._overlap_product(), hs_error_sum=self._hs_error_sum,
            )
        self.cores[bond], self.cores[bond + 1] = new_left, new_right
        self._invalidate(bond, bond + 2)
        self.center = bond + (absorb == "right")
        if transfer is not None:
            self.gate_count += 1
        self.reports.append(report)
        return report

    def compress_sweep(self, *, density_norm_limit=None):
        """Cap all bonds, deferring redundant strict-region scans to the caller."""
        check_regions = self.check_regions
        if self.constraint_mode == "strict":
            # The complete input/output check is stronger than checking only
            # the last split. Keep bond guards, and retain relaxed per-bond
            # scans because their density-error reports are requested data.
            self.check_regions = False
        try:
            for bond in range(len(self.cores) - 1):
                self.split_pair(bond, density_norm_limit=density_norm_limit)
        finally:
            self.check_regions = check_regions

    def _overlap_product(self):
        return None if self._hs_overlap_log is None else math.exp(self._hs_overlap_log)

    def report(self, *, summary=None):
        errors = self.window_errors
        if errors is None and len(self.reports) == 1:
            split = self.reports[0]
            errors = (split.max_local_rdm_error, split.rms_local_rdm_error, split.global_hs_error)
        peak, rms, global_error = errors if errors is not None else (None, None, None)
        return PauliDMTReport(
            self.variant, self.max_bond, self.cutoff, self.original_bonds,
            _core_bond_dimensions(self.cores), tuple(self.reports), self.cutoff_mode,
            self.constraint_mode, self.relative_density_error, self.preservation_check, self.check_regions,
            tuple(self.update_errors),
            max_local_rdm_error=peak, rms_local_rdm_error=rms, global_hs_error=global_error,
            hs_overlap_product=self._overlap_product(), hs_error_sum=self._hs_error_sum,
            pauli_weight=self.pauli_weight, summary=summary,
            rdm_samples=((self.window_sample,) if self.window_sample is not None else
                         tuple(b.rdm_sample for b in self.reports if b.rdm_sample is not None)),
            protected_observable_errors=(self.observable_errors if self.observable_errors is not None else tuple(
                max((b.protected_observable_errors[i] for b in self.reports if b.protected_observable_errors), default=0.)
                for i in range(len(self.observable_environments)))),
        )

    def check_marginals(self, before, after, *, norm):
        errors = _check_local_trace_data(
            before, after, norm=norm, epsilon=_epsilon(self.cores[0]), n=len(self.cores),
            preservation_check=self.preservation_check, _warned=self.warned_checks,
        )
        if errors and self.reports:
            last = self.reports[-1]
            self.reports[-1] = replace(last, preservation_errors=last.preservation_errors + errors)
        elif errors:
            self.update_errors.extend(errors)


def _compress_checked(workspace, original, *, density_norm_limit=None):
    """Apply a protected sweep with an optional independent marginal check."""
    read_panels = workspace.check_regions or workspace.measure_errors
    before = workspace._marginal_panels(original) if read_panels else None
    observable_before = tuple(e.read(original) for e in workspace.observable_environments)
    if workspace.scale_exponent:
        # The standalone reference still holds the original scale. Bring
        # its log-normalized panels into the workspace's units for checks.
        log_scale = workspace.scale_exponent * math.log(2.)
        if before is not None:
            before = [(a, log - log_scale) for a, log in before]
        observable_before = tuple((a, log - log_scale) for a, log in observable_before)
    norm = _float(_norm(workspace.cores[workspace.center]))
    if density_norm_limit is None:
        workspace.compress_sweep()
    else:
        workspace.compress_sweep(density_norm_limit=density_norm_limit)
    if workspace.check_regions:
        after = workspace._check_window_regions(before, norm)
    elif workspace.measure_errors:
        after = workspace._marginal_panels(workspace.cores)
    if workspace.measure_errors:
        workspace._measure_update(original, workspace.cores, before, after)
    if observable_before:
        from ._dmt_observables import observable_errors

        workspace.observable_errors = observable_errors(
            observable_before, tuple(e.read(workspace.cores) for e in workspace.observable_environments),
            log_scale=workspace.observable_log_scale)


def _native_gate(gate, like, mode, nsites):
    if mode not in {"conjugate", "heisenberg"}:
        raise ValueError("DMT gates support mode='conjugate' or 'heisenberg'.")
    if nsites not in (1, 2):
        raise ValueError("Dense DMT gates require one or two sites.")
    shape = (2**nsites,) * 2
    if tuple(ar.shape(gate)) not in {shape, (2,) * (2 * nsites)}:
        raise ValueError(f"DMT requires a {nsites}-qubit gate with shape {shape} or equivalent qubit axes.")
    # Match precision/device using Pepsy's converter, with a complex sample
    # because Pauli Y and a unitary gate can be complex even for real cores.
    from .pauli_mpo import _complexify
    sample = like[(slice(1),) * like.ndim]
    gate = _array_like(gate, _complexify(sample))
    if gate.ndim == 4:
        gate = _reshape(gate, shape)
    return _dag(gate) if mode == "heisenberg" else gate


def _gate_transfer(gate, like, mode, *, reverse=False):
    """A local dimension-four superoperator; never embed it along the chain."""
    gate = _native_gate(gate, like, mode, 2)
    if reverse:
        gate = _reshape(_transpose(_reshape(gate, (2,) * 4), (1, 0, 3, 2)), (4, 4))
    basis = _pauli_basis_tensor(like=gate)
    basis = _reshape(_einsum("aij,bkl->abikjl", basis, basis), (16, 4, 4))
    transformed = _einsum("ij,bjk,lk->bil", gate, basis, ar.do("conj", gate))
    transfer = _einsum("aij,bji->ab", basis, transformed) / 4
    # Conjugation is Hermiticity-preserving, so its coefficients in this
    # Hermitian basis are real, including for non-Hermitian input operators.
    transfer = ar.do("real", transfer)
    return _array_like(transfer, like) if _is_complex_array(like) else transfer


def _join_transfer_endpoints(left, right, where, like):
    """Each intermediate site transports the same channel and physical identity."""
    gap = abs(where[1] - where[0]) - 1
    bridge = ()
    if gap:
        identity = _create_like("eye", left.shape[0], like)
        physical = identity if left.shape[0] == 4 else _create_like("eye", 4, like)
        bridge = (identity[:, :, None, None] * physical[None, None, :, :],) * gap
    return (left[None], *bridge, right[:, None])


@lru_cache(maxsize=32)
def _zz_basis(alpha):
    """Local maps I, Z(.)Z, {Z,.}/2 and [Z,.]/(2i) in weighted Pauli units."""
    maps = np.zeros((4, 4, 4))
    maps[0] = np.eye(4)
    maps[1] = np.diag([1., -1., -1., 1.])
    if alpha is None:
        # Matrix units use the real commutator [Z,.]/2 instead.
        maps[2] = np.diag([1., 0., 0., -1.])
        maps[3] = np.diag([0., 1., -1., 0.])
    else:
        maps[2, 3, 0], maps[2, 0, 3] = alpha, 1. / alpha
        maps[3, 2, 1], maps[3, 1, 2] = 1., -1.
    return maps


def _zz_transfer_mpo(gate, where, like, alpha):
    """Analytic conjugation by diag(a,b,b,a), including scaled ZZ rotations."""
    # An exact structure check keeps small symmetry-breaking entries. A
    # trainable dense gate can have derivatives outside this subspace.
    if getattr(gate, "requires_grad", False):
        return None
    diag = ar.do("diag", gate)
    if not bool((diag[0] == diag[3]) & (diag[1] == diag[2])
                & ar.do("all", gate == ar.do("diag", diag))):
        return None
    # U = u II + v ZZ has Schmidt values 2|u| and 2|v|. Use the same
    # numerical rank rule as the generic split, before squaring them.
    u, v = (diag[0] + diag[1]) * .5, (diag[0] - diag[1]) * .5
    a, b = abs(u), abs(v)
    eps = 4 * _epsilon(gate)
    # Own the constant buffer even when a converter can share NumPy memory.
    left = _array_like(_zz_basis(alpha).copy(), like)
    if bool(b <= eps * a):
        return _join_transfer_endpoints(left[:1], a**2 * left[:1], where, like)
    if bool(a <= eps * b):
        return _join_transfer_endpoints(left[1:2], b**2 * left[1:2], where, like)
    ident, parity, d, f = left
    cross = v * ar.do("conj", u)
    if alpha is None:
        t = cross + ar.do("conj", cross)
        s = cross - ar.do("conj", cross)
        last = s * d + t * f
    else:
        t, s = 2 * ar.do("real", cross), -2 * ar.do("imag", cross)
        last = s * d - t * f
    right = ar.do("stack", (a**2 * ident, b**2 * parity, t * d + s * f, last))
    return _join_transfer_endpoints(left, right, where, like)


def _gate_transfer_mpo(gate, where, like, mode, alpha, factorization):
    """Compile one conjugation in storage units, independent of the state rank."""
    from ._cluster_factorization import normalize_factorization

    factorization = normalize_factorization(factorization)
    gate = _native_gate(gate, like, mode, len(where))
    if not bool(ar.do("all", ar.do("isfinite", gate))):
        raise ValueError("DMT gate must be finite.")
    if len(where) == 2 and factorization == "auto":
        zz = _zz_transfer_mpo(gate, where, like, alpha)
        if zz is not None:
            return min(where), zz
    basis = _pauli_basis_tensor(like=gate)
    scale = np.array([1., alpha, alpha, alpha])
    weights = _array_like(scale[:, None] / scale, like)

    def endpoint(factors, sign):
        # F[kl] represents P -> A_k P A_l†. For each Pauli entry,
        # F[lk] = conj(F[kl]). The real part is symmetric and the imaginary
        # part antisymmetric, so the two mixed terms cancel in the sum
        # over k,l. Opposite signs retain exactly Re(sum F[kl] G[kl]).
        panel = _einsum("kij,bjt,lst->klbis", factors, basis, ar.do("conj", factors))
        f = _einsum("asi,klbis->klab", basis, panel) / 2
        real = ar.do("real", f) + sign * ar.do("imag", f)
        return _array_like(_reshape(real, (-1, 4, 4)), like) * weights

    if len(where) == 1:
        return where[0], (endpoint(gate[None], 0)[None],)

    return min(where), _two_site_transfer_mpo(gate, where, like, endpoint, factorization)


def _two_site_transfer_mpo(gate, where, like, endpoint, factorization="auto"):
    """Factor a native two-qubit conjugation and emit its cores in the caller's basis."""
    # Group output and input at each endpoint. Resolve the rank of the
    # gate before conjugation squares its smallest Schmidt coefficient.
    axes = (0, 2, 1, 3) if where[0] < where[1] else (1, 3, 0, 2)
    matrix = _reshape(_transpose(_reshape(gate, (2,) * 4), axes), (4, 4))
    if factorization == "fixed":
        from ._cluster_factorization import fixed_split

        left, right = fixed_split(matrix)
    else:
        trainable = getattr(matrix, "requires_grad", False)
        u, s, vh, _ = _svd(matrix.detach() if trainable else matrix)
        rank = _rank_above(s, 4 * _epsilon(s) * s[0])
        if not rank:
            # The zero map has zero first derivative under conjugation.
            # Keep a one-channel graph connected to trainable gate entries.
            left, right = matrix[:, :1], matrix[:1, :]
        elif trainable:
            if rank == 1:
                warnings.warn(
                    "Trainable product gate detected. Automatic compilation assumes constant "
                    "operator Schmidt rank and can miss entangling derivatives at rank changes "
                    "such as a zero-angle ZZ rotation. Use factorization='fixed' to differentiate "
                    "the transfer itself. Subsequent singular state QR steps may be unstable.",
                    RuntimeWarning, stacklevel=4,
                )
            # M V spans range(M) locally at fixed rank. Keep V constant and
            # differentiate the full-rank QR instead of singular vectors,
            # whose derivatives are undefined for repeated Schmidt values.
            left, _ = _qr(matrix @ _dag(vh[:rank]))
            right = _dag(left) @ matrix
        else:
            root = ar.do("sqrt", s[:rank])
            left, right = u[:, :rank] * root, root[:, None] * vh[:rank]
    left = endpoint(_reshape(_transpose(left, (1, 0)), (-1, 2, 2)), 1)
    right = endpoint(_reshape(right, (-1, 2, 2)), -1)
    return _join_transfer_endpoints(left, right, where, like)


def compress_dmt(operator, *, max_bond, cutoff=0.0, cutoff_mode="rel", variant="density",
                 inplace=False, return_report=False, regions=None, truncation=None,
                 max_refinement_sweeps=8, region_selection="smallest", constraint_mode="strict",
                 constraint_weight=100., check_regions=True, preservation_check="raise", protected_observables=(), observable_side="auto"):
    workspace = _PauliDMTWorkspace(
        operator, max_bond=max_bond, cutoff=cutoff, cutoff_mode=cutoff_mode, variant=variant,
        # Density traces get the cheap scalar guard even if full checks are
        # disabled. Raw operators avoid an unnecessary trace classification.
        diagnostics=return_report, trace_guard=variant == "density", regions=regions,
        truncation=truncation, max_refinement_sweeps=max_refinement_sweeps,
        region_selection=region_selection,
        constraint_mode=constraint_mode, constraint_weight=constraint_weight,
        check_regions=check_regions, preservation_check=preservation_check,
        protected_observables=protected_observables, observable_side=observable_side,
    )
    _compress_checked(workspace, operator.to_pauli_cores(copy=False) if workspace.check_regions or workspace.observable_environments else None)
    return _finish(operator, workspace, inplace, return_report)


def _finish(operator, workspace, inplace, return_report):
    result = type(operator).from_pauli_cores(workspace.snapshot_cores(), copy=False)
    report = workspace.report()
    result.compression_report = report
    if inplace:
        operator._cores, operator._terms = result._cores, None
        operator.compression_report = report
        result = operator
    if workspace.scale_exponent:
        result._invalidate_canonicalization()
    else:
        result._record_canonical_center(workspace.center)
    return (result, report) if return_report else result


def gate_dmt(operator, gate, where, *, max_bond, cutoff=0.0, cutoff_mode="rel", variant="density",
             mode="conjugate", inplace=False, return_report=False, trace_guard="auto", regions=None,
             truncation=None, max_refinement_sweeps=8, region_selection="smallest",
             constraint_mode="strict", constraint_weight=100., check_regions=False,
             preservation_check="raise", protected_observables=(), observable_side="auto"):
    where = _normalize_where(where, operator.nsites)
    workspace = _PauliDMTWorkspace(
        operator, max_bond=max_bond, cutoff=cutoff, cutoff_mode=cutoff_mode, variant=variant,
        diagnostics=return_report, trace_guard=trace_guard, regions=regions,
        truncation=truncation, max_refinement_sweeps=max_refinement_sweeps,
        region_selection=region_selection,
        constraint_mode=constraint_mode, constraint_weight=constraint_weight,
        check_regions=check_regions, preservation_check=preservation_check,
        protected_observables=protected_observables, observable_side=observable_side,
    )
    like = workspace.cores[0]
    if len(where) == 2 and abs(where[1] - where[0]) == 1:
        transfer = _gate_transfer(gate, like, mode, reverse=where[0] > where[1])
        workspace.split_pair(min(where), transfer)
    else:
        start, cores = _gate_transfer_mpo(gate, where, like, mode, 1., "auto")
        workspace.apply_window(start, cores, absorb="auto")
    return _finish(operator, workspace, inplace, return_report)
