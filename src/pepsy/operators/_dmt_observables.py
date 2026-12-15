"""Native MPO covectors for exact observable protection at canonical cuts.

Only immutable observable cores are shared. Environments follow changed state
ranges; numerical vectors and rank decisions never survive a tensor write.
"""

from copy import copy
import math

import autoray as ar
from quimb.tensor import MatrixProductOperator

from .pauli_mpo import (
    PauliMPO, _array_like, _complexify, _copy_array, _create_like, _einsum,
    _is_complex_array, _pauli_basis_tensor, _reshape, _transpose,
)


def normalize_observables(observables):
    if isinstance(observables, (PauliMPO, MatrixProductOperator)):
        return (observables,)
    try:
        result = tuple(observables)
    except TypeError as exc:
        raise TypeError("protected_observables must be an MPO or an iterable of MPOs.") from exc
    if any(not isinstance(op, (PauliMPO, MatrixProductOperator)) for op in result):
        raise TypeError("Each protected observable must be a PauliMPO or Quimb MPO; weighted penalties use observables instead.")
    return result


def _normalize(value):
    from ._pauli_dmt import _norm

    peak = ar.do("max", ar.do("abs", value))
    safe_peak = ar.do("where", peak > 0, peak, ar.do("ones_like", peak))
    value = value / safe_peak
    scale = _norm(value)
    safe = ar.do("where", scale > 0, scale, ar.do("ones_like", scale))
    return value / safe, ar.do("log", safe_peak) + ar.do("log", safe)


def prepare_observables(observables, cores, *, pauli_units, basis=None):
    from .mpo_dmt import _extract_cores

    prepared = []
    n, backend = len(cores), ar.infer_backend(cores[0])
    for operator in normalize_observables(observables):
        if isinstance(operator, PauliMPO) and pauli_units:
            if operator.nsites != n or operator.boundary != "open":
                raise ValueError("Protected observables must have the same open chain as the state.")
            raw, logarithm = operator.to_pauli_cores(copy=False), 0.
            physical = False
        else:
            mpo = operator.to_mpo() if isinstance(operator, PauliMPO) else operator
            raw, _, d = _extract_cores(mpo)
            if mpo.L != n or d * d != cores[0].shape[-1]:
                raise ValueError("Protected observables must match the state's length and physical dimensions.")
            logarithm, physical = float(mpo.exponent) * math.log(10.), True
        if not math.isfinite(logarithm):
            raise ValueError("Protected observable exponents must be finite.")
        if any(ar.infer_backend(a) not in {"numpy", backend} for a in raw):
            raise TypeError("Protected observables must use NumPy or the state's backend.")
        complex_data = physical and (pauli_units or basis is not None) or any(_is_complex_array(a) for a in raw)
        sample = _complexify(cores[0]) if complex_data else cores[0]
        weights = []
        for a in raw:
            a = _array_like(a, sample)
            if not bool(ar.do("all", ar.do("isfinite", a))):
                raise ValueError("Protected observables must contain finite arrays.")
            a, scale = _normalize(a)
            logarithm = logarithm + scale
            if physical:
                d = math.isqrt(a.shape[-1])
                a = _reshape(a, (a.shape[0], a.shape[1], d, d))
                if pauli_units or basis is not None:
                    operators = _pauli_basis_tensor(like=sample) if pauli_units else _array_like(basis, sample)
                    a = _einsum("pst,abts->abp", operators, a)
                else:
                    a = _reshape(_transpose(a, (0, 1, 3, 2)), (a.shape[0], a.shape[1], d * d))
            else:
                # Raw Pauli coefficients contract with Tr(P_mu P_nu)=2 delta.
                logarithm = logarithm + math.log(2.)
            if not bool(ar.do("all", ar.do("isfinite", a))):
                raise ValueError("Protected observables must contain finite arrays.")
            a, scale = _normalize(a)
            logarithm = logarithm + scale
            weights.append(_copy_array(a))
        prepared.append(_ObservableEnvironments(cores, tuple(weights), logarithm))
    return tuple(prepared)


class _ObservableEnvironments:
    def __init__(self, cores, weights, logarithm):
        self.cores, self.weights, self.logarithm = cores, weights, logarithm
        n = len(cores)
        self.left, self.right = [None] * (n + 1), [None] * (n + 1)
        self.left_log, self.right_log = [None] * (n + 1), [None] * (n + 1)
        one = _create_like("ones", (1, 1), weights[0])
        zero = ar.do("sum", one.real) * 0
        self.left[0], self.right[n] = one, one
        self.left_log[0], self.right_log[n] = zero, zero
        self.left_valid, self.right_valid = 0, n

    def copy(self, cores):
        result = copy(self)
        result.cores = cores
        for name in ("left", "right", "left_log", "right_log"):
            setattr(result, name, list(getattr(self, name)))
        return result

    def invalidate(self, start, stop):
        self.left_valid = min(self.left_valid, start)
        self.right_valid = max(self.right_valid, stop)

    def _core(self, core):
        return _complexify(core) if _is_complex_array(self.weights[0]) else core

    def vectors(self, bond):
        for i in range(self.left_valid, bond):
            value, scale = _normalize(_einsum("au,abp,uvp->bv", self.left[i], self._core(self.cores[i]), self.weights[i]))
            self.left[i + 1], self.left_log[i + 1] = value, self.left_log[i] + scale
        self.left_valid = max(self.left_valid, bond)
        for i in range(self.right_valid - 1, bond + 1, -1):
            value, scale = _normalize(_einsum("abp,uvp,bv->au", self._core(self.cores[i]), self.weights[i], self.right[i + 1]))
            self.right[i], self.right_log[i] = value, self.right_log[i + 1] + scale
        self.right_valid = min(self.right_valid, bond + 2)
        left = _einsum("au,uvp->apv", self.left[bond], self.weights[bond])
        right = _einsum("uvp,bv->pbu", self.weights[bond + 1], self.right[bond + 2])
        left = ar.do("conj", _reshape(left, (-1, left.shape[-1])))
        right = _reshape(right, (-1, right.shape[-1]))
        return left, right, self.logarithm + self.left_log[bond] + self.right_log[bond + 2]

    def read(self, cores):
        from ._pauli_dmt import _float

        value = _create_like("ones", (1, 1), self.weights[0])
        logarithm = self.logarithm
        for a, w in zip(cores, self.weights):
            value, scale = _normalize(_einsum("au,abp,uvp->bv", value, self._core(a), w))
            logarithm = logarithm + scale
        return value.item(), _float(logarithm)


def augment_vectors(left, right, observable_vectors, *, matrix, side):
    from ._pauli_dmt import _basis, _cat, _epsilon

    def native(v):
        if not _is_complex_array(matrix) and _is_complex_array(v):
            v = _cat((ar.do("real", v), ar.do("imag", v)), 1)
        else:
            v = _array_like(v, matrix)
        # Virtual MPO gauges can rescale individual channels arbitrarily.
        # Protect their directions independently so a small channel cannot
        # disappear merely because a neighboring observable core compensates
        # it with a large inverse scale.
        peak = ar.do("max", ar.do("abs", v), axis=0)
        safe = ar.do("where", peak > 0, peak, ar.do("ones_like", peak))
        v = v / safe[None, :]
        norm2 = ar.do("sum", ar.do("abs", v)**2, axis=0)
        safe = ar.do("sqrt", ar.do("where", norm2 > 0, norm2, ar.do("ones_like", norm2)))
        return v / safe[None, :]

    for ol, opr, _ in observable_vectors:
        ol, opr = native(ol), native(opr)
        if side == "auto":
            rtol = max(matrix.shape) * _epsilon(matrix)
            lrank = _basis(_cat((left, ol), 1), rtol).shape[1]
            rrank = _basis(_cat((right, opr), 1), rtol).shape[1]
            # Compare added rank, not total rank, since the other side stays.
            lp = _basis(left, rtol).shape[1]
            rp = _basis(right, rtol).shape[1]
            chosen = "left" if lrank - lp <= rrank - rp else "right"
        else:
            chosen = side
        if chosen in {"left", "both"}:
            left = _cat((left, ol), 1)
        if chosen in {"right", "both"}:
            right = _cat((right, opr), 1)
    return left, right


def observable_errors(before, after):
    from ._pauli_dmt import _rescale_norm

    errors = []
    for (a, la), (b, lb) in zip(before, after):
        scale = max(la, lb)
        error = abs(a * math.exp(la - scale) - b * math.exp(lb - scale))
        errors.append(_rescale_norm(error, scale))
    return tuple(errors)
