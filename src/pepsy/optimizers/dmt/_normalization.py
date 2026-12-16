"""Native, scale-safe normalization of owned DMT input states."""

from math import exp, fsum, isfinite, log

import autoray as ar
import numpy as np
import quimb.tensor as qtn


def _component_max(array):
    scale = ar.do("max", ar.do("abs", array.real))
    if ar.get_dtype_name(array).startswith("complex"):
        scale = ar.do("maximum", scale, ar.do("max", ar.do("abs", array.imag)))
    return scale


def _divide_real(array, scale):
    # NumPy's complex division can overflow its intermediate reciprocal for
    # finite subnormal scales. Divide components before rebuilding the value.
    if ar.get_dtype_name(array).startswith("complex"):
        return array.real / scale + 1j * (array.imag / scale)
    return array / scale


def _safe_scale(array):
    scale = _component_max(array)
    # Keep validation at the final scalar readout, without one device sync
    # per core. Invalid/zero inputs propagate to the final trace or norm check.
    valid = (scale > 0) & ar.do("isfinite", scale)
    return ar.do("where", valid, scale, ar.do("ones_like", scale)), valid


def rescale_dmt_evolution(mpo, dtype):
    """Remove unsafe positive core scales from a normalized MPO action."""
    from ._fit import _working_arrays

    mpo = mpo.copy()
    mpo.exponent = 0.
    context, convert = _working_arrays(mpo, (mpo,), preserve_numpy=True)

    with context:
        mpo.apply_to_arrays(convert)
        tensors = mpo.tensors
        native_dtype = ar.get_dtype_name(tensors[0].data)
        complex_cores = native_dtype.startswith("complex")
        components, valid = zip(*(_safe_scale(tensor.data) for tensor in tensors))
        scales = ar.do("stack", components)
        log_magnitudes = ar.do("log", scales)
        if complex_cores:
            # Measure the modulus after component scaling so neither large
            # complex entries nor long chains of unit phases trigger spurious
            # overflow from the scale check itself.
            magnitudes = ar.do("stack", tuple(
                ar.do("max", ar.do("abs", _divide_real(tensor.data, scale)))
                for tensor, scale in zip(tensors, components, strict=True)
            ))
            relative_scales = ar.do("where", ar.do("stack", valid), magnitudes, ar.do("ones_like", scales))
            log_magnitudes = log_magnitudes + ar.do("log", relative_scales)
        # Contractions can combine several cores before their compensating
        # factors, and a density overlap can contain four copies of the MPO.
        precision = np.finfo(dtype or native_dtype)
        unsafe = ar.do("sum", ar.do("abs", log_magnitudes)) > -.25 * log(precision.tiny)
        divisors = ar.do("where", unsafe, scales, ar.do("ones_like", scales))
        if complex_cores:
            relative_divisors = ar.do("where", unsafe, relative_scales, ar.do("ones_like", scales))
        for i, tensor in enumerate(tensors):
            array = _divide_real(tensor.data, divisors[i])
            if complex_cores:
                array = array / relative_divisors[i]
            tensor.modify(data=array)
    return mpo


def normalize_dmt_input(state):
    """Return a trace-one MPO or unit-norm MPS without changing its ranks.

    Only positive scalar factors move between cores. Rescaled directional
    environments keep both tiny mixed-state coefficients and extreme input
    amplitudes representable; no QR, SVD, dense state or RDM is constructed.
    The external positive exponent cancels from the normalized state.
    """
    from ._fit import _working_arrays

    state = state.copy()
    state.exponent = 0.
    context, convert = _working_arrays(state, (state,), preserve_numpy=True)
    operator = isinstance(state, qtn.MatrixProductOperator)
    if operator and any(state.phys_dim(i, which="upper") != state.phys_dim(i, which="lower") for i in range(state.L)):
        raise ValueError("A density MPO requires equal ket and bra dimensions.")
    quantity = "positive real trace" if operator else "positive norm"

    with context:
        state.apply_to_arrays(convert)
        sample = state.tensors[0].data
        environment = ar.do("ones_like", sample.reshape(-1)[:1])
        if not operator:
            environment = environment.reshape(1, 1)
        valid = True
        divisors = []
        for site in range(state.L):
            tensor = state[site]
            left = tuple(qtn.bonds(state[site - 1], tensor)) if site else ()
            right = tuple(qtn.bonds(tensor, state[site + 1])) if site < state.L - 1 else ()
            physical = (state.upper_ind(site), state.lower_ind(site)) if operator else (state.site_ind(site),)
            scale, finite_core = _safe_scale(tensor.data)
            valid = valid & finite_core
            data = _divide_real(tensor.data, scale)
            tensor.modify(data=data, left_inds=None)
            core = tensor.transpose(*left, *right, *physical).data
            shape = (state.ind_size(left[0]) if left else 1, state.ind_size(right[0]) if right else 1)
            if operator:
                core = core.reshape(*shape, state.phys_dim(site, which="upper"), state.phys_dim(site, which="lower"))
                traced = ar.do("einsum", "abpp->ab", core)
                environment = environment @ traced
            else:
                core = core.reshape(*shape, state.phys_dim(site))
                mixed = ar.do("tensordot", environment, core, axes=((1,), (0,)))
                environment = ar.do("tensordot", core.conj(), mixed, axes=((0, 2), (0, 2)))
            scale, finite_environment = _safe_scale(environment)
            valid = valid & finite_environment
            environment = _divide_real(environment, scale)
            divisors.append(scale if operator else ar.do("sqrt", scale))
        final = environment.reshape(-1)[0]
        # A finite trace alone does not detect NaNs on traced-out off-diagonal
        # entries. Combine the native per-core flags in this single readout.
        zero = ar.do("zeros_like", final.real)
        real = ar.do("where", valid & (final.real > 0), final.real, zero)
        imaginary = final.imag if operator and ar.get_dtype_name(final).startswith("complex") else zero
        divisors[-1] = divisors[-1] * (real if operator else ar.do("sqrt", real))
        stacked = ar.do("stack", divisors)
        minimum = ar.do("min", stacked)
        real, imaginary, minimum = ar.do("stack", (real, imaginary, minimum)).tolist()
        if not isfinite(real) or real <= 0.:
            raise ValueError(f"The DMT input must have a finite, {quantity}.")
        precision = np.finfo(ar.get_dtype_name(sample))
        if abs(imaginary) > 64 * state.L * precision.eps * real:
            raise ValueError("The density MPO input must have a finite, positive real trace.")
        if minimum < precision.tiny:
            # A trace environment can be tiny while its core still carries
            # order-one traceless entries. Spread the scale before dividing
            # to keep those entries finite. Logs avoid an underflowing product.
            if minimum <= 0.:
                raise ValueError("The DMT input normalization scale is unrepresentable.")
            shared = exp(fsum(log(value) for value in stacked.tolist()) / state.L)
            if shared < precision.tiny:
                raise ValueError("The DMT input normalization scale is unrepresentable.")
            divisors = (shared,) * state.L
        for site, divisor in enumerate(divisors):
            tensor = state[site]
            tensor.modify(data=_divide_real(tensor.data, divisor), left_inds=None)
    return state
