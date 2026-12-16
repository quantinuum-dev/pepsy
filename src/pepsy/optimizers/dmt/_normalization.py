"""Native, scale-safe normalization of owned DMT input states."""

from math import isfinite

import autoray as ar
import numpy as np
import quimb.tensor as qtn

from ...backends.convert import to_float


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


def normalize_dmt_input(state, *, copy=True):
    """Return a trace-one MPO or unit-norm MPS without changing its ranks.

    Only positive scalar factors move between cores. Rescaled directional
    environments keep both tiny mixed-state coefficients and extreme input
    amplitudes representable; no QR, SVD, dense state or RDM is constructed.
    The external positive exponent cancels from the normalized state.
    """
    from ._fit import _working_arrays

    state = state.copy() if copy else state
    state.exponent = 0.
    context, convert = _working_arrays(state, (state,), preserve_numpy=True)
    operator = isinstance(state, qtn.MatrixProductOperator)
    if operator and any(state.phys_dim(i, which="upper") != state.phys_dim(i, which="lower") for i in range(state.L)):
        raise ValueError("A density MPO requires equal ket and bra dimensions.")
    quantity = "positive real trace" if operator else "positive norm"

    def checked(scale):
        value = to_float(scale)
        if not isfinite(value) or value <= 0:
            raise ValueError(f"The DMT input must have a finite, {quantity}.")
        return scale

    with context:
        state.apply_to_arrays(convert)
        sample = state.tensors[0].data
        environment = ar.do("ones_like", sample.reshape(-1)[:1])
        if not operator:
            environment = environment.reshape(1, 1)
        valid = True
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
            divisor = scale if operator else ar.do("sqrt", scale)
            tensor.modify(data=_divide_real(data, divisor), left_inds=None)
        final = environment.reshape(-1)[0]
        # A finite trace alone does not detect NaNs on traced-out off-diagonal
        # entries. Combine the native per-core flags in this single readout.
        real = checked(ar.do("where", valid, final.real, ar.do("zeros_like", final.real)))
        if operator:
            tolerance = 64 * state.L * np.finfo(ar.get_dtype_name(sample)).eps
            imaginary = to_float(final.imag) if ar.get_dtype_name(final).startswith("complex") else 0.
            if abs(imaginary) > tolerance * to_float(real):
                raise ValueError("The density MPO input must have a finite, positive real trace.")
        divisor = real if operator else ar.do("sqrt", real)
        tensor.modify(data=_divide_real(tensor.data, divisor), left_inds=None)
    return state
