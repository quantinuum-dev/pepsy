"""Physical checkpoints for a density MPO stored in a diagonal Pauli metric."""

from dataclasses import dataclass, replace
import math

import autoray as ar
import numpy as np

from .pauli_mpo import _array_like, _divide_real, _host_array, _pauli_basis_tensor


@dataclass(frozen=True)
class PauliDMTSample:
    """Physical density checks at one accepted gate, numbered from one.

    Zip ``regions``, ``rdm_errors`` and ``min_eigenvalues`` in the returned
    order. Each error compares the two trace-one marginals immediately
    before and after compressing this gate. Eigenvalues and purity describe
    the normalized output. ``trace`` preserves its original scale.
    """

    gate: int
    regions: tuple[tuple[int, ...], ...]
    pauli_weight: float
    trace: float
    purity: float
    rdm_errors: tuple[float, ...]
    min_eigenvalues: tuple[float, ...]

    @property
    def max_rdm_error(self):
        return max(self.rdm_errors)

    @property
    def min_eigenvalue(self):
        return min(self.min_eigenvalues)


@dataclass(frozen=True)
class PauliDMTSummary:
    """Lifetime diagnostics for accepted gates, with no stored tensor history.

    Loss counts refer to sampled gates, once per gate across all regions.
    The tolerance labels the samples only. Split distances use the storage
    metric while RDM extrema and purity use normalized physical densities.
    Missing measurements remain None.
    """

    positivity_tol: float
    pauli_weight: float
    gates: int = 0
    splits: int = 0
    samples: int = 0
    initial_trace: float | complex | None = None
    last_trace: float | None = None
    max_relative_trace_error: float | None = None
    preservation_failures: int = 0
    hs_error_sum: float | None = None
    hs_overlap_product: float | None = None
    max_split_hs_error: float | None = None
    min_squared_hs_overlap: float | None = None
    max_protected_rank_cost: int | None = None
    min_residual_rank_budget: int | None = None
    tier_rejections: int = 0
    reserve_shortfalls: int = 0
    max_rdm_error: float | None = None
    max_rdm_error_gate: int | None = None
    max_rdm_error_region: tuple[int, ...] | None = None
    min_eigenvalue: float | None = None
    min_eigenvalue_gate: int | None = None
    min_eigenvalue_region: tuple[int, ...] | None = None
    negative_samples: int = 0
    first_negative_gate: int | None = None
    first_negative_region: tuple[int, ...] | None = None
    min_purity: float | None = None
    max_purity: float | None = None
    excess_purity_samples: int = 0
    first_excess_purity_gate: int | None = None
    positivity_loss_samples: int = 0

    @property
    def first_positivity_loss_gate(self):
        """First observed negative RDM or excess purity, if any."""
        return min((g for g in (self.first_negative_gate, self.first_excess_purity_gate)
                    if g is not None), default=None)

    def __str__(self):
        parts = [f"gates={self.gates}", f"splits={self.splits}", f"failed_checks={self.preservation_failures}"]
        if self.max_relative_trace_error is not None:
            parts.append(f"max_trace_defect={self.max_relative_trace_error:.3g}")
        if self.max_split_hs_error is not None:
            parts.append(f"max_split_error={self.max_split_hs_error:.3g}")
        if self.hs_error_sum is not None:
            parts.append(f"error_sum={self.hs_error_sum:.3g}")
        if self.pauli_weight != 1.:
            parts.append(f"pauli_weight={self.pauli_weight:g}")
        if self.samples:
            parts.extend((f"max_rdm_error={self.max_rdm_error:.3g}", f"min_eigenvalue={self.min_eigenvalue:.3g}",
                          f"purity=[{self.min_purity:.4g}, {self.max_purity:.4g}]",
                          f"positivity_loss={self.positivity_loss_samples}/{self.samples}"))
            if self.positivity_loss_samples:
                parts.append(f"first_loss_gate={self.first_positivity_loss_gate}")
        return " ".join(parts)

    def _updated(self, splits, sample, update_errors=()):
        # Called once per accepted physical action, including one-site
        # transfers with no splits. Old reports retain their own snapshot.
        fields = dict(gates=self.gates + 1, splits=self.splits + len(splits),
                      preservation_failures=self.preservation_failures + len(update_errors),
                      tier_rejections=self.tier_rejections, reserve_shortfalls=self.reserve_shortfalls)

        def record(name, value, compare):
            if value is None:
                return
            previous = fields.get(name, getattr(self, name))
            fields[name] = value if previous is None else compare(previous, value)

        for bond in splits:
            fields["preservation_failures"] += len(bond.preservation_errors)
            fields["tier_rejections"] += len(bond.tier_rejections)
            fields["reserve_shortfalls"] += bool(bond.reserve_shortfall)
            record("max_relative_trace_error", bond.trace_relative_error, max)
            record("max_split_hs_error", bond.global_hs_error, max)
            record("min_squared_hs_overlap", bond.squared_hs_overlap, min)
            record("max_protected_rank_cost", bond.protected_rank_cost, max)
            record("min_residual_rank_budget", bond.residual_rank_budget, min)
        if splits:
            fields.update(hs_error_sum=splits[-1].hs_error_sum, hs_overlap_product=splits[-1].hs_overlap_product)
        if sample is not None:
            fields.update(samples=self.samples + 1, last_trace=sample.trace)
            record("min_purity", sample.purity, min)
            record("max_purity", sample.purity, max)
            excess = sample.purity > 1 + self.positivity_tol
            if excess:
                fields.update(excess_purity_samples=self.excess_purity_samples + 1,
                              first_excess_purity_gate=self.first_excess_purity_gate or sample.gate)
            error, minimum = sample.max_rdm_error, sample.min_eigenvalue
            if self.max_rdm_error is None or error > self.max_rdm_error:
                fields.update(max_rdm_error=error, max_rdm_error_gate=sample.gate,
                              max_rdm_error_region=sample.regions[sample.rdm_errors.index(error)])
            region = sample.regions[sample.min_eigenvalues.index(minimum)]
            if self.min_eigenvalue is None or minimum < self.min_eigenvalue:
                fields.update(min_eigenvalue=minimum, min_eigenvalue_gate=sample.gate, min_eigenvalue_region=region)
            if minimum < -self.positivity_tol:
                fields.update(negative_samples=self.negative_samples + 1,
                              first_negative_gate=self.first_negative_gate or sample.gate,
                              first_negative_region=self.first_negative_region or region)
            if excess or minimum < -self.positivity_tol:
                fields["positivity_loss_samples"] = self.positivity_loss_samples + 1
        return replace(self, **fields)


def initial_trace(cores, scale_exponent):
    """Measure a physical trace once at preparation with log-scaled environments."""
    from ._pauli_dmt import _region_trace_data, _rescale_norm

    (panel, log_scale), = _region_trace_data(cores, ((0,),))
    identity = complex(panel[0].item())
    scale = log_scale + (len(cores) + scale_exponent) * math.log(2.)
    real = math.copysign(_rescale_norm(abs(identity.real), scale), identity.real)
    if not identity.imag:
        return real
    return complex(real, math.copysign(_rescale_norm(abs(identity.imag), scale), identity.imag))


def _physical_purity(cores, center, alpha, log_identity):
    from ._pauli_dmt import _float, _norm

    if alpha == 1.:
        # All other tensors are isometries in the stored metric.
        log_norm_sq = 2 * math.log(_float(_norm(cores[center])))
    else:
        # Undoing the string weights destroys those isometries. One
        # rescaled double-layer sweep avoids constructing a dense operator.
        inverse = _array_like(np.array([1., 1/alpha, 1/alpha, 1/alpha]), cores[0])
        env = _array_like(np.ones((1, 1)), cores[0])
        scales = []
        for i, core in enumerate(cores):
            if i == center:
                # This is the only non-isometric core. Its square can
                # underflow even for a trace-one product density matrix.
                factor = ar.do("max", ar.do("abs", core))
                core = _divide_real(core, factor)
                scales.extend((factor, factor))
            a = ar.do("transpose", core * inverse, (2, 0, 1))
            env = ar.do("sum", ar.do("conj", ar.do("transpose", a, (0, 2, 1))) @ (env @ a), axis=0)
            scale = ar.do("max", ar.do("abs", env))
            env = _divide_real(env, scale)
            scales.append(scale)
        # A long float32 sum drifts before the trace normalization cancels
        # it. Read the scalar scales together and sum their logs in double
        # precision, keeping the double-layer contractions on the device.
        factors = _host_array(ar.do("stack", scales))
        if not np.isfinite(factors).all() or np.any(factors <= 0):
            raise FloatingPointError("Unresolved physical Pauli norm at a DMT checkpoint.")
        log_norm_sq = math.fsum(map(math.log, factors))
    # For physical coefficients c on N sites, Tr(rho) = 2**N c_I and
    # ||rho||_F**2 = 2**N sum |c_P|**2. Combine their logs before exp
    # since c_I can underflow even when the normalized purity is near one.
    exponent = log_norm_sq - len(cores) * math.log(2.) - 2 * log_identity
    if not math.isfinite(exponent):
        raise FloatingPointError("Nonfinite physical Pauli norm at a DMT checkpoint.")
    return math.exp(exponent) if exponent <= math.log(np.finfo(float).max) else math.inf


def _physical_coefficients(panel, size, alpha):
    """Recover trace-one Pauli expectations in I, X, Y, Z order on each leg."""
    # Dividing by the identity cancels the panel's common log normalization.
    values = np.asarray(_host_array(panel), dtype=np.complex128)
    if not values[0] or not np.isfinite(values).all():
        raise FloatingPointError("Sampled DMT marginal has unresolved trace or nonfinite data.")
    coeff = (values / values[0]).reshape((4,) * size)
    if alpha != 1.:
        # Each nonidentity leg contributes one factor of alpha. Updating
        # these views avoids materializing the full tensor of string weights.
        for axis in range(size):
            coeff.swapaxes(0, axis)[1:] /= alpha
    return coeff


def _to_matrix(coeff):
    # Transform one leg at a time. Avoid caching a dense 4**k by 4**k basis.
    n = coeff.ndim
    for _ in range(n):
        coeff = np.tensordot(coeff, _pauli_basis_tensor() / 2, axes=(0, 0))
    axes = tuple(range(0, 2*n, 2)) + tuple(range(1, 2*n, 2))
    return coeff.transpose(axes).reshape(2**n, 2**n)


def sample_density(target, actual, center, regions, gate, alpha, scale_exponent=0):
    """Measure the full gate once, independent of the protected inventory."""
    from ._pauli_dmt import _epsilon, _region_trace_data, _rescale_norm

    after = _region_trace_data(actual, regions)
    before = (after if all(x is y for x, y in zip(target, actual))
              else _region_trace_data(target, regions))
    errors, eigs = [], []
    tolerance = 256 * len(actual) * _epsilon(actual[0])
    for region, (a, _), (b, _) in zip(regions, before, after, strict=True):
        k = len(region)
        y = _physical_coefficients(b, k, alpha)
        x = y if a is b else _physical_coefficients(a, k, alpha)
        # Orthogonality gives ||delta rho||_F = ||delta <P>||_2 / sqrt(2**k).
        # Only the output spectrum needs a dense matrix on these k sites.
        errors.append(float(np.linalg.norm(x-y) / 2**(k/2)))
        if np.max(np.abs(y.imag)) > tolerance * np.max(np.abs(y)):
            raise ValueError("DMT density sampling requires Hermitian reduced operators.")
        eigs.append(float(np.linalg.eigvalsh(_to_matrix(y.real))[0]))
    # All regions have the same global all-identity coefficient. Recover
    # it from one existing panel without a separate full-chain trace.
    panel, log_scale = after[0]
    identity = complex(panel[0].item())
    if abs(identity.imag) > tolerance * abs(identity):
        raise ValueError("DMT density sampling requires a real trace.")
    log_identity = math.log(abs(identity)) + log_scale
    # The external binary scale cancels in normalized RDMs and purity.
    trace_log = log_identity + (len(actual) + scale_exponent) * math.log(2.)
    trace = math.copysign(_rescale_norm(1., trace_log), identity.real)
    purity = _physical_purity(actual, center, alpha, log_identity)
    return PauliDMTSample(gate, regions, alpha, trace, purity, tuple(errors), tuple(eigs))
