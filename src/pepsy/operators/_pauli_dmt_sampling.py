"""Physical checkpoints for a density MPO stored in a diagonal Pauli metric."""

from dataclasses import dataclass
import math

import autoray as ar
import numpy as np

from .pauli_mpo import _array_like, _host_array, _pauli_basis_tensor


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
        log_norm_sq = 0.
        for i, core in enumerate(cores):
            if i == center:
                # This is the only non-isometric core. Its square can
                # underflow even for a trace-one product density matrix.
                factor = ar.do("max", ar.do("abs", core))
                core = core / factor
                log_norm_sq = log_norm_sq + 2 * ar.do("log", factor)
            a = ar.do("transpose", core * inverse, (2, 0, 1))
            env = ar.do("sum", ar.do("conj", ar.do("transpose", a, (0, 2, 1))) @ (env @ a), axis=0)
            scale = ar.do("max", ar.do("abs", env))
            env = env / scale
            log_norm_sq = log_norm_sq + ar.do("log", scale)
        log_norm_sq = _float(log_norm_sq)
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


def sample_density(target, actual, center, regions, gate, alpha):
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
    trace = math.copysign(_rescale_norm(1., log_identity + len(actual)*math.log(2.)), identity.real)
    purity = _physical_purity(actual, center, alpha, log_identity)
    return PauliDMTSample(gate, regions, alpha, trace, purity, tuple(errors), tuple(eigs))
