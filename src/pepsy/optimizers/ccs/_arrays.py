"""State-derived array placement for dense coherent cores."""

import autoray as ar
import numpy as np

from pepsy.backends import (
    backend_infer,
    backend_signatures_compatible,
    get_default_array_backend,
    infer_backend_converter_from_sample,
    infer_backend_signature,
)


def snapshot(array):
    """Own storage while retaining Torch's autograd history."""
    return array.clone() if ar.infer_backend(array) == "torch" else array.copy()


def indices(like, values):
    """Integer indexing on the state device. A scalar stop requests arange."""
    kwargs = {"device": like.device} if ar.infer_backend(like) == "torch" else {}
    op = "arange" if isinstance(values, int) else "asarray"
    return ar.do(op, values, like=like, **kwargs)


def _supported(array):
    if ar.infer_backend(array) not in ("numpy", "torch"):
        raise TypeError("Coherent cores support dense NumPy and Torch arrays.")


class CoreArrays:
    """Resolve one complex state dtype and its corresponding real precision."""

    def __init__(self, initial, to_backend):
        if to_backend is not None and not callable(to_backend):
            raise TypeError("to_backend must be callable or None.")
        named = isinstance(initial, str)
        raw = np.ones(1, dtype=complex) if named else initial
        if not hasattr(raw, "shape"):
            raw = np.asarray(raw)
        _supported(raw)
        self.source_eps = np.finfo(
            np.float32 if ar.get_dtype_name(raw) in ("float32", "complex64") else np.float64
        ).eps
        converter = to_backend
        if converter is None and ar.infer_backend(raw) == "numpy":
            converter = get_default_array_backend()
        if converter is not None:
            # Probe with a real scalar to avoid ever passing a complex ket
            # through a converter configured for real-valued tensors.
            seed = converter(ar.do("ones", (1,), like=raw.real))
            _supported(seed)
            if ar.infer_backend(raw) == "torch" and ar.infer_backend(seed) != "torch":
                raise TypeError("A native Torch state requires a Torch converter.")
        else:
            seed = ar.do("ones", (1,), like=raw)
        dtype = ar.get_dtype_name(seed)
        precision = "complex64" if dtype in ("float16", "float32", "complex64") else "complex128"
        self.sample = ar.astype(seed, precision)
        self.info = backend_infer(self.sample)
        self.signature = infer_backend_signature(self.sample)
        self.complex = infer_backend_converter_from_sample(self.sample)
        self._real = infer_backend_converter_from_sample(self.sample.real)
        self.eps = np.finfo(precision).eps
        self.itemsize = np.dtype(precision).itemsize

    def real(self, value, name):
        """Place a real parameter without silently losing an imaginary part."""
        if not hasattr(value, "shape"):
            value = np.asarray(value)
        _supported(value)
        if "complex" in ar.get_dtype_name(value):
            raise ValueError(f"{name} must be real.")
        if ar.infer_backend(value) == "torch" and self.info["backend"] != "torch":
            raise TypeError(f"{name} requires a Torch state or to_backend converter.")
        return self._real(value)

    def check_gate(self, gate, index):
        if not backend_signatures_compatible(infer_backend_signature(gate), self.signature):
            raise TypeError(
                f"Gate {index} must match the state backend, dtype and device. "
                "Prepare dense gates with sim.to_backend(gate)."
            )
