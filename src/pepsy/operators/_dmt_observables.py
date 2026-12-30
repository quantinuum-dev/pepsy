"""Native MPO covectors for exact observable protection at canonical cuts.

Only immutable observable cores are shared. Environments follow changed state
ranges; numerical vectors and rank decisions never survive a tensor write.
"""

from copy import copy
from collections import OrderedDict
import math

import autoray as ar
from quimb.tensor import MatrixProductOperator

from .pauli_mpo import (
    PauliMPO, _array_like, _complexify, _copy_array, _create_like, _divide_real, _einsum,
    _is_complex_array, _pauli_basis_tensor, _reshape, _transpose,
)


class _PreparedObservable:
    """Owned fixed input plus bounded compiled weights; never state arrays."""

    __slots__ = ("_operator", "_variants")

    def __init__(self, operator):
        arrays = (operator.to_pauli_cores(copy=False) if isinstance(operator, PauliMPO)
                  else tuple(t.data for t in operator))
        for a in arrays:
            if getattr(a, "requires_grad", False):
                raise ValueError("Prepared DMT observables must be fixed; pass trainable observables directly.")
            if ar.infer_backend(a) == "jax":
                from jax.core import Tracer
                if isinstance(a, Tracer):
                    raise ValueError("Prepare fixed DMT observables outside JAX transformations.")
        if isinstance(operator, PauliMPO):
            self._operator = PauliMPO.from_pauli_cores(
                tuple(_copy_array(a) for a in arrays), boundary=operator.boundary)
        else:
            self._operator = operator.copy()
            self._operator.apply_to_arrays(_copy_array)
            # Numerical snapshots need no builder history, which can retain
            # mutable source objects or otherwise unnecessary parent graphs.
            for name in ("pepsy_first_degree", "pepsy_block_plan", "pepsy_pauli_mpo"):
                if hasattr(self._operator, name):
                    setattr(self._operator, name, None)
        self._variants = OrderedDict()

    def bind(self, cores, *, pauli_units, basis, pauli_weight=1., previous=None):
        sample = cores[0]
        backend = ar.infer_backend(sample)
        cacheable = basis is None
        inference = False
        if backend == "torch":
            import torch
            # Inference tensors cannot later be saved by a differentiable
            # contraction. Keep those constant weights in a separate variant.
            inference = torch.is_inference_mode_enabled()
        elif backend == "jax":
            from jax.core import Tracer
            cacheable = cacheable and not any(isinstance(a, Tracer) for a in cores)
        # The same physical observable has different covectors in two
        # Pauli metrics, even when device, dimensions and dtype agree.
        key = (backend, ar.get_dtype_name(sample), str(getattr(sample, "device", None)),
               len(cores), sample.shape[-1], pauli_units, inference, pauli_weight)
        value = self._variants.get(key) if cacheable else None
        if value is None:
            environment, = prepare_observables(
                (self._operator,), cores, pauli_units=pauli_units, basis=basis, pauli_weight=pauli_weight)
            value = environment.weights, environment.logarithm
            if cacheable:
                self._variants[key] = value
                if len(self._variants) > 4:
                    self._variants.popitem(last=False)
            return environment
        self._variants.move_to_end(key)
        if (previous is not None and previous.cores is cores and previous.weights is value[0]
                and previous.logarithm is value[1]):
            # This workspace already invalidates changed state/gauge ranges.
            # Fixed weights can retain its valid prefixes/suffixes; never bind
            # another state's numerical environments just because weights match.
            return previous
        # Only immutable observable data is reused. A new state always gets
        # fresh environments; no numerical protection vectors are cached.
        return _ObservableEnvironments(cores, *value)


def prepare_dmt_observables(observables):
    """Freeze fixed MPO inputs for repeated DMT protection calls.

    Returns opaque snapshots accepted by ``protected_observables`` (or its
    replay-prefixed option). Source edits do not affect these snapshots.
    Matching backend/dtype/device and matrix-unit/Pauli coordinates reuse
    normalized weights, compiled lazily on first use, with four variants per
    observable. Custom physical bases compile afresh. Numerical directions
    rebuild; valid workspace environments retain changed-range invalidation.
    Trainable observables must use ordinary inputs instead; differentiation
    through the evolving state remains supported.
    """
    return tuple(o if isinstance(o, _PreparedObservable) else _PreparedObservable(o)
                 for o in normalize_observables(observables))


def normalize_observables(observables):
    if isinstance(observables, (PauliMPO, MatrixProductOperator, _PreparedObservable)):
        return (observables,)
    try:
        result = tuple(observables)
    except TypeError as exc:
        raise TypeError("protected_observables must be an MPO or an iterable of MPOs.") from exc
    if any(not isinstance(op, (PauliMPO, MatrixProductOperator, _PreparedObservable)) for op in result):
        raise TypeError("Each protected observable must be a PauliMPO, Quimb MPO or prepared snapshot; weighted penalties use observables instead.")
    return result


def _normalize(value):
    peak = ar.do("max", ar.do("abs", value))
    safe_peak = ar.do("where", peak > 0, peak, ar.do("ones_like", peak))
    value = _divide_real(value, safe_peak)
    # Entries are already bounded by one. A second max/rescaling pass is
    # unnecessary before the L2 norm, including for zero/subnormal inputs.
    scale = ar.do("linalg.norm", value)
    safe = ar.do("where", scale > 0, scale, ar.do("ones_like", scale))
    return value / safe, ar.do("log", safe_peak) + ar.do("log", safe)


def _contract_left(environment, core, weight):
    # Contract the state bond first, then the observable bond. A simultaneous
    # three-input einsum can otherwise sum over both bonds at every output
    # entry on NumPy. Native matrix products also retain device and gradients.
    dl, dr, physical = core.shape
    wl, wr, _ = weight.shape
    value = _transpose(environment, (1, 0)) @ _reshape(core, (dl, dr * physical))
    value = _reshape(_transpose(_reshape(value, (wl, dr, physical)), (1, 0, 2)),
                     (dr, wl * physical))
    return value @ _reshape(_transpose(weight, (0, 2, 1)), (wl * physical, wr))


def _contract_right(environment, core, weight):
    return _contract_left(environment, _transpose(core, (1, 0, 2)),
                          _transpose(weight, (1, 0, 2)))


def _balance_channels(cores):
    # A whole-core normalization can underflow a small virtual channel even
    # when the next core compensates it exactly. Equilibrate each bond before
    # normalizing cores. Form the common geometric mean in log space: neither
    # the product of the peaks nor their ratio need be representable.
    cores = list(cores)

    def peaks(bond):
        left, right = cores[bond:bond + 2]
        lp = ar.do("max", ar.do("abs", left), axis=(0, 2))
        rp = ar.do("max", ar.do("abs", right), axis=(1, 2))
        return (ar.do("where", lp > 0, lp, ar.do("ones_like", lp)),
                ar.do("where", rp > 0, rp, ar.do("ones_like", rp)))

    # Undo the largest reciprocal gauge first. Chain-order equilibration can
    # instead spread its scale into neighboring bonds and underflow entries
    # before reaching the compensating endpoint.
    scores = []
    for bond in range(len(cores) - 1):
        ls, rs = peaks(bond)
        score = ar.do("max", ar.do("abs", ar.do("log", ls) - ar.do("log", rs)))
        scores.append(score)
    # Read only one small integer planning vector, rather than synchronizing
    # a device once per bond. Reverse first to preserve descending-bond ties.
    backend = ar.infer_backend(cores[0])
    if len(scores) > 1 and backend in {"numpy", "torch", "jax"}:
        options = {"kind": "stable"} if backend == "numpy" else {"stable": True}
        indices = ar.do("argsort", -ar.do("stack", scores[::-1]), **options).tolist()
        order = [len(scores) - 1 - i for i in indices]
    elif len(scores) > 1:
        from ._pauli_dmt import _float
        # Other dense backends keep the established scalar planning route;
        # do not assume their argsort accepts NumPy/Torch stability options.
        order = sorted(range(len(scores)), key=lambda i: (_float(scores[i]), i), reverse=True)
    else:
        order = list(range(len(scores)))
    preserved = []
    for bond in order:
        left, right = cores[bond:bond + 2]
        ls, rs = peaks(bond)
        common = ar.do("exp", .5 * ar.do("log", ls) + .5 * ar.do("log", rs))
        # Keep zero endpoints in the same invertible change of gauge;
        # deleting their partner would lose derivatives at those zeros.
        cores[bond] = _divide_real(left, ls[None, :, None]) * common[None, :, None]
        cores[bond + 1] = _divide_real(right, rs[:, None, None]) * common[:, None, None]
        preserved.extend((ar.do("all", (left == 0) | (cores[bond] != 0)),
                          ar.do("all", (right == 0) | (cores[bond + 1] != 0))))
    if preserved and not bool(ar.do("all", ar.do("stack", preserved))):
        raise FloatingPointError("Protected observable channel balancing underflows at this precision.")
    return cores


def prepare_observables(observables, cores, *, pauli_units, basis=None, previous=(), pauli_weight=1.):
    from .mpo_dmt import _extract_cores

    prepared = []
    n, backend = len(cores), ar.infer_backend(cores[0])
    for index, operator in enumerate(normalize_observables(observables)):
        if isinstance(operator, _PreparedObservable):
            old = previous[index] if index < len(previous) else None
            prepared.append(operator.bind(
                cores, pauli_units=pauli_units, basis=basis, previous=old, pauli_weight=pauli_weight))
            continue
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
        native = [_array_like(a, sample) for a in raw]
        finite = [ar.do("all", ar.do("isfinite", a)) for a in native]
        if not bool(ar.do("all", ar.do("stack", finite))):
            raise ValueError("Protected observables must contain finite arrays.")
        # Alignment to a lower-precision state can itself erase an observable
        # before the normalization guards see it. Convert nonzero masks too;
        # unlike the coefficients, their zero/one values are representable.
        lost = [ar.do("any", (a == 0) & (_array_like(source != 0, sample) != 0))
                for source, a in zip(raw, native)]
        if bool(ar.do("any", ar.do("stack", lost))):
            raise FloatingPointError("Protected observable conversion underflows at this precision.")
        weights, preserved, finite = [], [], []
        metric = (_array_like([1., pauli_weight, pauli_weight, pauli_weight], sample)
                  if pauli_weight != 1. else None)
        for a in _balance_channels(native):
            original = a
            a, scale = _normalize(original)
            preserved.append(ar.do("all", (original == 0) | (a != 0)))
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
            if metric is not None:
                # Observables are supplied in physical units. A covector
                # needs the inverse of the state's Pauli-string weighting.
                original = a
                a = a / metric
                preserved.append(ar.do("all", (original == 0) | (a != 0)))
            original = a
            a, scale = _normalize(original)
            preserved.append(ar.do("all", (original == 0) | (a != 0)))
            logarithm = logarithm + scale
            weights.append(_copy_array(a))
            finite.append(ar.do("all", ar.do("isfinite", a)))
        if not bool(ar.do("all", ar.do("stack", finite))):
            raise ValueError("Protected observables must contain finite arrays.")
        if not bool(ar.do("all", ar.do("stack", preserved))):
            raise FloatingPointError("Protected observable normalization underflows at this precision.")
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
            value, scale = _normalize(_contract_left(self.left[i], self._core(self.cores[i]), self.weights[i]))
            self.left[i + 1], self.left_log[i + 1] = value, self.left_log[i] + scale
        self.left_valid = max(self.left_valid, bond)
        for i in range(self.right_valid - 1, bond + 1, -1):
            value, scale = _normalize(_contract_right(self.right[i + 1], self._core(self.cores[i]), self.weights[i]))
            self.right[i], self.right_log[i] = value, self.right_log[i + 1] + scale
        self.right_valid = min(self.right_valid, bond + 2)
        left = _einsum("au,uvp->apv", self.left[bond], self.weights[bond])
        right = _einsum("uvp,bv->pbu", self.weights[bond + 1], self.right[bond + 2])
        left = ar.do("conj", _reshape(left, (-1, left.shape[-1])))
        right = _reshape(right, (-1, right.shape[-1]))
        return left, right, self.logarithm + self.left_log[bond] + self.right_log[bond + 2]

    def read(self, cores, *, reuse=False):
        from ._pauli_dmt import _float

        # Only interval replay owns and invalidates these exteriors. Keep
        # standalone comparisons (including saved input cores) independent.
        cached = reuse and cores is self.cores
        start = self.left_valid if cached else 0
        stop = max(start, self.right_valid) if cached else len(cores)
        value = self.left[start]
        logarithm = self.logarithm + self.left_log[start]
        for i in range(start, stop):
            value, scale = _normalize(_contract_left(value, self._core(cores[i]), self.weights[i]))
            logarithm = logarithm + scale
        if stop < len(cores):
            # Both environments already contain the observable covectors.
            # Close bilinearly, including for non-Hermitian measurements.
            value, scale = _normalize(ar.do("sum", value * self.right[stop]))
            logarithm = logarithm + self.right_log[stop] + scale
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
        v = _divide_real(v, safe[None, :])
        norm2 = ar.do("sum", ar.do("abs", v)**2, axis=0)
        safe = ar.do("sqrt", ar.do("where", norm2 > 0, norm2, ar.do("ones_like", norm2)))
        return v / safe[None, :]

    if side == "auto" and observable_vectors:
        rtol = max(matrix.shape) * _epsilon(matrix)
        lp, rp = _basis(left, rtol).shape[1], _basis(right, rtol).shape[1]
    for ol, opr, _ in observable_vectors:
        ol, opr = native(ol), native(opr)
        if side == "auto":
            lrank = _basis(_cat((left, ol), 1), rtol).shape[1]
            rrank = _basis(_cat((right, opr), 1), rtol).shape[1]
            # Compare added rank, not total rank, since the other side stays.
            chosen = "left" if lrank - lp <= rrank - rp else "right"
            # Only the chosen side changes. Reuse its just-computed rank
            # within this immutable cut, never across tensor/gauge writes.
            if chosen == "left":
                lp = lrank
            else:
                rp = rrank
        else:
            chosen = side
        if chosen in {"left", "both"}:
            left = _cat((left, ol), 1)
        if chosen in {"right", "both"}:
            right = _cat((right, opr), 1)
    return left, right


def correct_observables(matrix, left, right, lv, rv, vectors, *, absorb, bond):
    """Restore scalar expectations in the free part of the canonical center."""
    from ._dmt_refine import _pinv
    from ._pauli_dmt import _basis, _dag, _epsilon, _float, _norm

    # Write the candidate as U C with U isometric. Taking the adjoint
    # exchanges the two protected maps and conjugates each equation.
    if absorb == "left":
        matrix, left, right = _dag(matrix), _dag(right), _dag(left)
        lv, rv = rv, lv
        vectors = [(r, l, scale) for l, r, scale in vectors]
    rtol = max(matrix.shape) * _epsilon(matrix)
    ql = _basis(_dag(left) @ lv, rtol)
    qr = _basis(rv, rtol)
    residual = matrix - left @ right
    rows, targets = [], []
    for ol, opr, _ in vectors:
        # tr(ol^H M opr) is linear in M. Project its gradient onto
        # corrections D with lv^H U D = 0 and D rv = 0. Equilibrate
        # before projecting so redundant measurements stay at roundoff.
        l, r = _normalize(ol)[0], _normalize(opr)[0]
        u = _array_like(left, l)
        g = _dag(u) @ l
        a = _array_like(ql, l)
        b = _array_like(qr, r)
        g = g - a @ (_dag(a) @ g)
        h = r - b @ (_dag(b) @ r)
        row = _reshape(ar.do("conj", g @ _dag(h)), (-1,))
        target = ar.do("sum", ar.do("conj", l) * (_array_like(residual, l) @ r))
        if not _is_complex_array(matrix) and _is_complex_array(row):
            rows.extend((row.real, row.imag))
            targets.extend((target.real, target.imag))
        else:
            rows.append(row)
            targets.append(target)
    # Thin SVD handles duplicate observables without squaring the condition
    # number. A missing direction can make this fixed-isometry solve infeasible.
    design = ar.do("stack", rows)
    rhs = ar.do("stack", targets)
    change = _pinv(design, 8 * rtol, scale=1.) @ rhs
    # Remove roundoff amplified by small singular values before writeback.
    delta = _reshape(change, right.shape)
    delta = delta - ql @ (_dag(ql) @ delta)
    delta = delta - (delta @ qr) @ _dag(qr)
    error = _float(_norm(design @ _reshape(delta, (-1,)) - rhs))
    if not error <= 32 * rtol * _float(_norm(matrix)):
        raise FloatingPointError(
            f"DMT bond {bond} cannot resolve scalar observable constraints in the "
            "retained space. Increase max_bond or use observable_side='auto'.")
    right = right + delta
    return (_dag(right), _dag(left)) if absorb == "left" else (left, right)


def observable_errors(before, after, *, log_scale=0.):
    from ._pauli_dmt import _rescale_norm

    errors = []
    for (a, la), (b, lb) in zip(before, after):
        scale = max(la, lb)
        error = abs(a * math.exp(la - scale) - b * math.exp(lb - scale))
        # Ordinary MPOs contribute a separate external state exponent.
        # Combine it before exponentiating: large opposite scales may cancel.
        errors.append(_rescale_norm(error, scale + log_scale))
    return tuple(errors)
