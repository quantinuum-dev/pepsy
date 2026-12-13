"""Backend configuration and optional autodiff registrations."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace

import autoray as ar
import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - optional dependency
    torch = None

__all__ = [
    "build_backend", "backend_torch", "backend_numpy", "backend_cupy", "backend_jax",
    "TorchLinalgConfig", "get_torch_linalg_config",
    "register_torch_linalg", "register_jax_linalg", "reg_native_svd_torch",
    "reg_native_svd_jax", "reg_rel_svd_torch", "reg_real_svd_torch",
    "reg_complex_svd_torch", "reg_real_qr_torch", "reg_complex_qr_torch",
    "reg_rel_svd_jax", "reg_real_svd_jax", "reg_complex_svd_jax",
    "reset_linalg_registrations",
    "reg_stop_gradient_torch", "stop_grad", "set_default_array_backend",
    "get_default_array_backend", "set_default_grad_backend",
    "get_default_grad_backend", "reset_default_backends",
]

_DEFAULT_ARRAY_BACKEND = None
_DEFAULT_GRAD_BACKEND = None
_ACTIVE_TORCH_LINALG_CONFIG = None


@dataclass(frozen=True)
class TorchLinalgConfig:
    """Explicit policy for Pepsy's process-global Torch linalg dispatch.

    ``register()`` installs the complete policy: SVD forward selection,
    stabilized SVD reverse-mode differentiation when requested, QR
    differentiation, and optional Quimb raw-block split drivers. Keeping these
    decisions in one immutable object is important because Autoray and Quimb
    registrations are process-global.

    Parameters
    ----------
    mode : {"complex", "real"}, default="complex"
        Select the stabilized SVD/QR rule when ``stabilized=True``.
    stabilized : bool, default=False
        Use Pepsy's relative-regularized SVD VJP and the configured QR policy.
        Set this to ``True`` for Torch autodiff through difficult or
        rank-deficient tensor-network splits. The default uses native Torch
        factorization and derivatives. Eager forward-only complex CPU splits
        can retry ill-scaled inputs in the same native routines.
    svd_driver : {"auto", "gesvdj", "gesvda", "gesvd"}, default="gesvd"
        CUDA cuSOLVER driver. Pepsy defaults to the exact ``"gesvd"`` route;
        ``"auto"`` leaves the choice to Torch and ``"gesvdj"`` remains an
        explicit exact alternative. The approximate ``"gesvda"`` driver
        requires ``allow_approximate=True``. This option has no effect on
        CPU tensors.
    cpu_svd : {"torch", "scipy_gesdd", "scipy_gesvd"}, default="torch"
        CPU forward SVD implementation. SciPy choices are useful for explicit
        LAPACK experimentation and forward-only MPS runs. With
        ``stabilized=True``, the custom backward remains available.
    cpu_qr : {"torch", "scipy_pivoted"}, default="torch"
        Explicit CPU QR implementation. ``scipy_pivoted`` is forward-only,
        accepts 2D float32/64 or complex64/128 matrices, and absorbs the column
        permutation into R. It preserves Q @ R and the Q isometry, but R is
        not generally triangular. Inputs requiring gradients are rejected.
        CUDA tensors retain the configured Torch route.
    svd_fallback : {"auto", "none", "scipy_gesdd", "scipy_gesvd"}, default="auto"
        Backend used after a Torch SVD failure. ``"auto"`` means no fallback
        for native SVD and ``"scipy_gesvd"`` for stabilized SVD.
    svd_gap_rtol : float, default=1e-6
        Relative gap threshold for the stabilized SVD derivative. Smaller
        values reduce damping but can amplify roundoff near degeneracy; check
        complete objective derivatives independently.
    allow_approximate : bool, default=False
        Safety acknowledgement required for CUDA's approximate ``gesvda``.
    qr_rank_policy : {"warn", "native", "adaptive", "error"}, default="warn"
        Rank-deficiency response for stabilized QR VJPs. ``"warn"`` reports
        the condition and uses the finite regularized rule, ``"native"``
        accepts Torch's native fallback silently, and ``"error"`` stops the
        optimization. ``"adaptive"`` preserves finite native VJPs and uses
        a warned regularized fallback for exactly singular pivots or
        nonfinite native results.
        The policy is captured during the forward pass.
    qr_rank_tol_factor : float, default=1.0
        Scale-relative multiplier used by the stabilized real QR rule.
    quimb_split_drivers : bool, default=False
        Also install the configured safe SVD/QR split drivers into Quimb's
        raw-block registry. Raw Symmray blocks bypass Autoray, so this must be
        ``True`` for Torch-autodiff PEPS/Symmray workflows. Dense workflows
        normally leave it disabled.

    Notes
    -----
    Autoray and Quimb registrations are process-global. Prefer
    ``config.register()`` at application startup, or ``with
    config.activated():`` for a scoped experiment.
    """

    mode: str = "complex"
    stabilized: bool = False
    svd_driver: str = "gesvd"
    cpu_svd: str = "torch"
    svd_fallback: str = "auto"
    allow_approximate: bool = False
    qr_rank_policy: str = "warn"
    qr_rank_tol_factor: float = 1.0
    quimb_split_drivers: bool = False
    svd_gap_rtol: float = 1.0e-6
    cpu_qr: str = "torch"

    def __post_init__(self):
        mode = str(self.mode).strip().lower()
        svd_driver = "gesvd" if self.svd_driver is None else str(self.svd_driver)
        cpu_svd = "torch" if self.cpu_svd is None else str(self.cpu_svd)
        svd_fallback = "auto" if self.svd_fallback is None else str(self.svd_fallback)
        qr_rank_policy = str(self.qr_rank_policy).strip().lower()
        object.__setattr__(self, "mode", mode)
        object.__setattr__(self, "svd_driver", svd_driver)
        object.__setattr__(self, "cpu_svd", cpu_svd)
        object.__setattr__(self, "svd_fallback", svd_fallback)
        object.__setattr__(self, "qr_rank_policy", qr_rank_policy)
        object.__setattr__(self, "cpu_qr", str(self.cpu_qr))
        self.validate()

    def validate(self):
        """Validate this policy and return ``self`` for fluent setup."""
        if self.mode not in {"complex", "real"}:
            raise ValueError("mode must be 'complex' or 'real'")
        if self.svd_driver not in {"auto", "gesvdj", "gesvda", "gesvd"}:
            raise ValueError(
                "svd_driver must be one of: auto, gesvdj, gesvda, gesvd"
            )
        if self.cpu_svd not in {"torch", "scipy_gesdd", "scipy_gesvd"}:
            raise ValueError(
                "cpu_svd must be one of: torch, scipy_gesdd, scipy_gesvd"
            )
        if self.svd_fallback not in {
            "auto", "none", "scipy_gesdd", "scipy_gesvd"
        }:
            raise ValueError(
                "svd_fallback must be one of: auto, none, scipy_gesdd, scipy_gesvd"
            )
        if self.svd_driver == "gesvda" and not self.allow_approximate:
            raise ValueError(
                "svd_driver='gesvda' is approximate; pass "
                "allow_approximate=True to enable it explicitly."
            )
        if self.qr_rank_policy not in {"warn", "native", "adaptive", "error"}:
            raise ValueError("qr_rank_policy must be one of: warn, native, adaptive, error")
        if self.cpu_qr not in {"torch", "scipy_pivoted"}:
            raise ValueError("cpu_qr must be 'torch' or 'scipy_pivoted'")
        try:
            qr_factor = float(self.qr_rank_tol_factor)
        except (TypeError, ValueError) as exc:
            raise TypeError("qr_rank_tol_factor must be a positive finite number") from exc
        if not np.isfinite(qr_factor) or qr_factor <= 0.0:
            raise ValueError("qr_rank_tol_factor must be a positive finite number")
        object.__setattr__(self, "qr_rank_tol_factor", qr_factor)
        try:
            svd_gap_rtol = float(self.svd_gap_rtol)
        except (TypeError, ValueError) as exc:
            raise TypeError("svd_gap_rtol must be a positive finite number") from exc
        if not np.isfinite(svd_gap_rtol) or svd_gap_rtol <= 0:
            raise ValueError("svd_gap_rtol must be a positive finite number")
        object.__setattr__(self, "svd_gap_rtol", svd_gap_rtol)
        return self

    @property
    def resolved_svd_fallback(self):
        """Return the concrete fallback selected by ``svd_fallback``."""
        if self.svd_fallback != "auto":
            return self.svd_fallback
        return "scipy_gesvd" if self.stabilized else "none"

    @property
    def approximate(self):
        """Whether this policy permits an approximate CUDA SVD driver."""
        return self.svd_driver == "gesvda"

    @property
    def exact(self):
        """Whether the selected SVD driver is a non-approximate algorithm."""
        return not self.approximate

    def to_dict(self):
        """Return JSON-friendly policy fields and resolved decisions."""
        return {
            "mode": self.mode,
            "stabilized": self.stabilized,
            "svd_driver": self.svd_driver,
            "cpu_svd": self.cpu_svd,
            "cpu_qr": self.cpu_qr,
            "svd_fallback": self.svd_fallback,
            "resolved_svd_fallback": self.resolved_svd_fallback,
            "allow_approximate": self.allow_approximate,
            "approximate": self.approximate,
            "exact": self.exact,
            "qr_rank_policy": self.qr_rank_policy,
            "qr_rank_tol_factor": self.qr_rank_tol_factor,
            "quimb_split_drivers": self.quimb_split_drivers,
        }

    def describe(self):
        """Return policy fields together with available runtime backends."""
        info = self.to_dict()
        info["torch_version"] = None if torch is None else torch.__version__
        info["cuda_available"] = bool(torch is not None and torch.cuda.is_available())
        try:
            from . import linalg_torch as lr  # pylint: disable=import-outside-toplevel

            info["scipy_available"] = lr.scipy_linalg is not None
        except ImportError:  # pragma: no cover - optional dependency
            info["scipy_available"] = False
        return info

    def register(self):
        """Install the SVD, QR, and optional Quimb split policy.

        This is intentionally the one high-level registration operation. It
        keeps the forward SVD choice, the autodiff SVD rule, and the QR rule
        on the same policy instead of allowing separate registrations to
        silently disagree.
        """
        _install_torch_linalg_config(self)
        return self

    @contextmanager
    def activated(self):
        """Temporarily install this policy and restore the previous policy."""
        previous = get_torch_linalg_config()
        if not self.quimb_split_drivers:
            from . import linalg_torch as lr  # pylint: disable=import-outside-toplevel

            lr.reset_quimb_torch_split_drivers()
        self.register()
        try:
            yield self
        finally:
            if previous is None:
                reset_linalg_registrations(backend="torch")
            else:
                if not previous.quimb_split_drivers:
                    from . import linalg_torch as lr  # pylint: disable=import-outside-toplevel

                    lr.reset_quimb_torch_split_drivers()
                previous.register()


def get_torch_linalg_config():
    """Return the last Pepsy Torch linalg policy, or ``None`` if unknown."""
    return _ACTIVE_TORCH_LINALG_CONFIG


def _ensure_torch_cpu_linalg_for_simulation():
    """Install forward recovery for native dispatch without replacing custom rules."""
    from . import linalg_torch as lr

    raw_qr = ar.get_lib_fn("torch", "linalg.qr") is torch.linalg.qr
    svd = ar.get_lib_fn("torch", "linalg.svd")
    raw_svd = svd is torch.linalg.svd or (
        getattr(svd, "__wrapped__", None) is torch.linalg.svd
        and getattr(svd, "__globals__", {}).get("__name__") == "autoray.autoray"
    )
    if raw_qr and raw_svd and get_torch_linalg_config() is None:
        TorchLinalgConfig(svd_driver="auto").register()
    elif raw_qr or raw_svd:
        # An advanced caller can override just one Autoray function. Keep that
        # explicit mapping, and leave any configured driver intact.
        if raw_qr:
            lr.reg_complex_qr_torch()
        if raw_svd:
            options = get_torch_linalg_config() or TorchLinalgConfig(svd_driver="auto")
            lr.reg_native_svd_torch(svd_driver=options.svd_driver, cpu_svd=options.cpu_svd)
    lr.ensure_quimb_torch_qr_phase()


def _register_tn_autodiff_linalg(backend, *states, torch_config=None):
    """Install tensor-network derivative rules before constructing a trace."""
    backend = str(backend).strip().lower()
    if backend == 'jax':
        register_jax_linalg(stabilized=True)
    elif backend == 'torch':
        complex_data = False
        block_data = False
        for state in states:
            for tensor in getattr(state, 'tensors', ()):
                data = tensor.data
                blocks = getattr(data, 'blocks', None)
                block_data |= blocks is not None
                for sample in blocks.values() if blocks is not None else (data,):
                    complex_data |= 'complex' in str(getattr(sample, 'dtype', '')).lower()
        config = torch_config or TorchLinalgConfig(
            mode='complex' if complex_data else 'real', stabilized=True,
            quimb_split_drivers=block_data,
        )
        if block_data and not config.quimb_split_drivers:
            config = replace(config, quimb_split_drivers=True)
        config.register()

def _patch_unhashable_device_namespace_key():
    """Bypass broken legacy namespace caching without changing device objects."""
    try:
        import autoray  # pylint: disable=import-outside-toplevel
        import autoray.autoray as ar_core  # pylint: disable=import-outside-toplevel
    except ImportError:  # pragma: no cover
        return

    if getattr(ar_core, "_pepsy_unhashable_device_patch", False):
        return

    original_get_namespace = getattr(ar_core, "get_namespace", None)
    if original_get_namespace is None:
        return

    # Only the namespace cache key is exercised; no arrays are allocated.
    # Modern Autoray normalizes unhashable keys while preserving the device.
    try:
        original_get_namespace(like="numpy", device=[])
    except TypeError:
        pass
    else:
        return

    def _safe_get_namespace(like=None, device=None, dtype=None, submodule=None):
        try:
            return original_get_namespace(
                like=like, device=device, dtype=dtype, submodule=submodule,
            )
        except TypeError:
            inferred_device = device
            if inferred_device is None and like is not None and not isinstance(like, str):
                inferred_device = getattr(like, "device", None)
            try:
                hash(inferred_device)
            except TypeError:
                # Use Autoray's public namespace class without its old cache.
                # A string cache key must never become the creation device.
                return ar_core.AutoNamespace(
                    like=like, device=device, dtype=dtype, submodule=submodule,
                )
            raise

    ar_core.get_namespace = _safe_get_namespace
    autoray.get_namespace = _safe_get_namespace

    try:
        import quimb.tensor.decomp as qtn_decomp  # pylint: disable=import-outside-toplevel

        qtn_decomp.get_namespace = _safe_get_namespace
    except Exception:  # pragma: no cover
        pass

    ar_core._pepsy_unhashable_device_patch = True


def _patch_backend_string_namespace_key():
    """Keep explicit backend names distinct on legacy Autoray releases.

    Some releases key all string requests by ``str`` rather than their value,
    causing a NumPy contraction to select Torch operations, or vice versa.
    Only the affected string-dispatch cache is replaced; array dispatch and
    modern implementations retain their existing behavior.
    """
    import sys
    import autoray
    import autoray.autoray as core

    if getattr(core, "_pepsy_backend_string_namespace_patch", False):
        return
    original = core.get_namespace
    # Namespace objects load numerical functions lazily: this does not import
    # Torch, and the two backend names cannot intentionally share dispatch.
    if original(like="numpy") is not original(like="torch"):
        return
    cache = {}

    def get_namespace(like=None, device=None, dtype=None, submodule=None):
        if not isinstance(like, str):
            return original(like=like, device=device, dtype=dtype, submodule=submodule)
        key = (like, device, dtype, submodule)
        try:
            hash(key)
        except TypeError:
            # Preserve the existing unhashable-device capability check/shim.
            return original(like=like, device=device, dtype=dtype, submodule=submodule)
        if key not in cache:
            cache[key] = core.AutoNamespace(like, device, dtype, submodule)
        return cache[key]

    core.get_namespace = autoray.get_namespace = get_namespace
    # These modules import the function directly, so updating Autoray alone
    # would leave their contraction/decomposition dispatch on the old cache.
    for name, module in tuple(sys.modules.items()):
        if name.startswith(("quimb.", "cotengra.")):
            factory = getattr(module, "get_namespace", None)
            if factory is original or getattr(factory, "__module__", None) == "autoray.autoray":
                module.get_namespace = get_namespace
    core._pepsy_backend_string_namespace_patch = True


def _validate_backend_callable(name, fn):
    if fn is not None and not callable(fn):
        raise TypeError(f"{name} must be callable or None")


def set_default_array_backend(array_backend):
    """Set package-wide default array backend caster.

    Parameters
    ----------
    array_backend : callable | None
        Function mapping arrays to a target backend. ``None`` clears default.
    """
    _validate_backend_callable("array_backend", array_backend)
    global _DEFAULT_ARRAY_BACKEND  # pylint: disable=global-statement
    _DEFAULT_ARRAY_BACKEND = array_backend


def get_default_array_backend():
    """Return package-wide default array backend caster, or ``None``."""
    return _DEFAULT_ARRAY_BACKEND


def set_default_grad_backend(grad_backend):
    """Set package-wide default gradient backend caster.

    Parameters
    ----------
    grad_backend : callable | None
        Function mapping arrays to trainable backend tensors.
    """
    _validate_backend_callable("grad_backend", grad_backend)
    global _DEFAULT_GRAD_BACKEND  # pylint: disable=global-statement
    _DEFAULT_GRAD_BACKEND = grad_backend


def get_default_grad_backend():
    """Return package-wide default gradient backend caster, or ``None``."""
    return _DEFAULT_GRAD_BACKEND


def reset_default_backends():
    """Clear package-wide backend defaults."""
    global _DEFAULT_ARRAY_BACKEND  # pylint: disable=global-statement
    global _DEFAULT_GRAD_BACKEND  # pylint: disable=global-statement
    _DEFAULT_ARRAY_BACKEND = None
    _DEFAULT_GRAD_BACKEND = None


def backend_torch(device="cpu", dtype=None, requires_grad=False):
    """Return a converter that materializes arrays as torch tensors.

    Existing Torch tensors keep their autograd history when
    ``requires_grad=False`` (the default); NumPy and other inputs remain
    ordinary non-trainable tensors. Set ``requires_grad=True`` to create or
    re-leaf converted inputs explicitly.

    Read-only NumPy inputs are copied before conversion so the returned
    tensor can be written safely. Writable NumPy inputs may share storage
    when the requested device and dtype permit it.
    """
    if torch is None:  # pragma: no cover - exercised in no-torch CI
        raise ImportError(
            "backend_torch requires optional dependency 'torch'. "
            "From a Pepsy checkout, run: python -m pip install '.[torch]'."
        )
    _ensure_dense_backend_dispatch("torch")

    def cast_array(x, device=device, dtype=dtype, requires_grad=requires_grad):

        # Symmray can use complex NumPy containers for real-valued blocks. If
        # their imaginary part is identically zero, remove it before asking
        # Torch for a real tensor. This preserves the requested float64 path
        # without emitting Torch's misleading "discards the imaginary part"
        # warning. Non-zero imaginary parts retain the historical conversion
        # behavior below.
        target_is_real = (
            dtype is not None
            and not torch.empty((), dtype=dtype).is_complex()
        )
        if target_is_real:
            if isinstance(x, torch.Tensor):
                if x.is_complex() and not bool(torch.any(x.imag != 0)):
                    x = x.real
            elif np.iscomplexobj(x):
                x_np = np.asarray(x)
                if not np.any(x_np.imag != 0):
                    x = x_np.real

        if isinstance(x, torch.Tensor):
            out = x.detach() if requires_grad else x

            if dtype is None:
                out = out.to(device=device)
            else:
                out = out.to(device=device, dtype=dtype)

        else:
            # Torch cannot enforce NumPy's read-only flag on shared storage.
            # Own a writable copy before exposing that memory as a tensor.
            if isinstance(x, np.ndarray) and not x.flags.writeable:
                x = x.copy()
            if dtype is None:
                out = torch.as_tensor(x, device=device)
            else:
                out = torch.as_tensor(x, dtype=dtype, device=device)

        # Trainable tensors must be floating or complex
        if requires_grad and not (out.is_floating_point() or out.is_complex()):
            out = out.to(dtype=torch.float64)

        if requires_grad:
            out.requires_grad_(True)
        # With ``requires_grad=False``, preserve an existing Torch tensor's
        # autograd history. This is the normal backend-conversion mode for
        # user-supplied trainable gates/vectors. Calling ``requires_grad_(False)``
        # after a dtype/device cast is illegal for a non-leaf tensor and would
        # contradict the graph-preserving contract.

        return out

    return cast_array


def build_backend(device="cpu", dtype=None, requires_grad=False, *, set_default=True):
    """Build the standard Torch array backend, defaulting to CPU.

    The existing :func:`backend_torch` name remains unchanged.  This helper is
    the concise public entry point for workflows that want one backend
    converter and one package-wide default::

        import pepsy as py
        to_backend = py.build_backend()  # Torch CPU

    Parameters are forwarded to :func:`backend_torch`.  By default the
    resulting converter is also installed as Pepsy's default array backend;
    pass ``set_default=False`` when only the returned converter should be
    used.  Explicit ``to_backend=`` / ``array_backend=`` arguments continue to
    take precedence in individual APIs.
    """

    converter = backend_torch(
        device=device,
        dtype=dtype,
        requires_grad=requires_grad,
    )
    if set_default:
        set_default_array_backend(converter)
    return converter


def backend_numpy(dtype=np.float64):
    """Return a converter that materializes arrays as NumPy arrays."""

    def cast_array(x, dtype=dtype):
        return np.array(x, dtype=dtype)

    return cast_array


def backend_cupy(device=None, dtype=None):
    """Return a converter that materializes arrays as CuPy arrays.

    Parameters
    ----------
    device : int | cupy.cuda.Device | None, optional
        Target CUDA device. If ``None``, use CuPy's current device.
    dtype : dtype-like | torch.dtype | None, optional
        Target CuPy dtype. If ``None``, infer from input. Torch dtypes are
        accepted and internally mapped to CuPy-compatible dtypes.
    """
    try:
        import cupy as cp  # pylint: disable=import-outside-toplevel
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "backend_cupy requires optional dependency 'cupy'. "
            "Install it with: pip install cupy-cuda12x (or your CUDA variant)."
        ) from exc

    _patch_unhashable_device_namespace_key()

    target_device = device
    if isinstance(target_device, int):
        target_device = cp.cuda.Device(target_device)

    if torch is not None and isinstance(dtype, torch.dtype):
        torch_to_cupy = {
            torch.complex128: cp.complex128,
            torch.complex64: cp.complex64,
            torch.float64: cp.float64,
            torch.float32: cp.float32,
            torch.float16: cp.float16,
            torch.int64: cp.int64,
            torch.int32: cp.int32,
            torch.int16: cp.int16,
            torch.int8: cp.int8,
            torch.uint8: cp.uint8,
            torch.bool: cp.bool_,
        }
        if dtype not in torch_to_cupy:
            raise ValueError(
                f"backend_cupy does not support torch dtype {dtype!r}."
            )
        dtype = torch_to_cupy[dtype]

    def cast_array(x, device=target_device, dtype=dtype):
        if device is None:
            return cp.asarray(x, dtype=dtype)
        with device:
            return cp.asarray(x, dtype=dtype)

    return cast_array


def _ensure_dense_backend_dispatch(backend):
    """Initialize namespace isolation and missing native detachment dispatch."""
    _patch_backend_string_namespace_key()
    if backend == "cupy":
        _patch_unhashable_device_namespace_key()
    if backend not in {"torch", "jax", "cupy"}:
        return
    try:
        ar.get_lib_fn(backend, "stop_gradient")
    except (ImportError, AttributeError):
        if backend == "torch":
            import torch as torch_lib

            function = torch_lib.detach
        elif backend == "jax":
            import jax

            function = jax.lax.stop_gradient
        else:
            def function(array):
                return array

        ar.register_function(backend, "stop_gradient", function)


def backend_jax(device="cpu", dtype=None):
    """Return a converter that materializes arrays as JAX arrays.

    Parameters
    ----------
    device : str | jax.Device | None, optional
        Target device. Strings ``"cpu"``, ``"cuda"``/``"gpu"`` (optionally with
        an index, e.g. ``"cuda:1"``) are resolved against ``jax.devices``. A
        ``jax.Device`` instance is used as-is. ``None`` leaves placement to
        JAX's default.
    dtype : str | jax.numpy.dtype | None, optional
        Target dtype, e.g. ``"float64"`` or ``jnp.complex128``. ``None`` infers
        from the input.

    Notes
    -----
    JAX arrays are immutable and have no ``requires_grad`` flag; gradients in
    JAX flow via tracing (``jax.grad`` / ``jax.value_and_grad``). This
    converter therefore does not expose a ``requires_grad`` argument.
    """
    try:
        import jax  # pylint: disable=import-outside-toplevel
        import jax.numpy as jnp  # pylint: disable=import-outside-toplevel
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "backend_jax requires optional dependency 'jax'. "
            "Install it with: pip install jax (or jax[cuda12])."
        ) from exc

    def _resolve_device(dev):
        if dev is None or not isinstance(dev, str):
            return dev
        s = dev.lower()
        if ":" in s:
            kind, idx_s = s.split(":", 1)
            idx = int(idx_s)
        else:
            kind, idx = s, 0
        if kind == "cuda":
            kind = "gpu"
        try:
            return jax.devices(kind)[idx]
        except (RuntimeError, IndexError) as err:
            raise ValueError(
                f"backend_jax: device {dev!r} not available; "
                f"jax.devices() = {jax.devices()}"
            ) from err

    _ensure_dense_backend_dispatch("jax")
    target_device = _resolve_device(device)
    if dtype is None:
        target_dtype = None
    else:
        # Canonicalize dtypes under current JAX x64 policy so requests like
        # float64/complex128 do not emit truncation warnings when x64 is off.
        target_dtype = jax.dtypes.canonicalize_dtype(jnp.dtype(dtype))

    def cast_array(x, device=target_device, dtype=target_dtype):
        # Coerce non-JAX inputs to a NumPy-compatible form through Autoray so
        # Torch, CuPy, and other registered backends share one host boundary.
        try:
            if ar.infer_backend(x) != "jax":
                x = ar.to_numpy(x)
        except Exception:
            # Let JAX handle custom array-likes that Autoray cannot infer.
            pass
        arr = jnp.asarray(x, dtype=dtype)
        if device is not None:
            arr = jax.device_put(arr, device)
        return arr

    return cast_array


def _install_torch_linalg_config(config):
    """Install one validated Torch linalg policy."""
    if torch is None:  # pragma: no cover - exercised in no-torch CI
        raise ImportError(
            "Torch linalg configuration requires optional dependency 'torch'. "
            "From a Pepsy checkout, run: python -m pip install '.[torch]'."
        )
    from ..backends import linalg_torch as lr  # pylint: disable=import-outside-toplevel

    # SVD registration: native Torch is the fast/default path, while the
    # stabilized classes provide finite reverse-mode derivatives at repeated
    # or tiny singular values. ``svd_driver`` and ``cpu_svd`` only select the
    # forward decomposition; they do not silently change the tensor dtype.
    fallback = config.resolved_svd_fallback
    # Keep the ordinary and raw-block QR paths on the same rank policy. The
    # native complex path does not need the policy itself, but its stabilized
    # Quimb counterpart does.
    lr._configure_qr_rank_policy(  # pylint: disable=protected-access
        config.qr_rank_policy,
        config.qr_rank_tol_factor,
    )
    if config.stabilized:
        if config.mode == "complex":
            lr.reg_rel_svd_torch(
                svd_driver=config.svd_driver,
                cpu_svd=config.cpu_svd,
                svd_fallback=fallback,
            )
        else:
            lr.reg_real_svd_torch(
                svd_driver=config.svd_driver,
                cpu_svd=config.cpu_svd,
                svd_fallback=fallback,
            )
        # QR registration: both real and complex stabilized rules use finite
        # rank-deficient VJPs. Native Torch remains the fast default when
        # stabilization is disabled.
        if config.mode == "real":
            lr.reg_real_qr_torch(
                rank_policy=config.qr_rank_policy,
                rank_tol_factor=config.qr_rank_tol_factor,
            )
        else:
            lr.reg_complex_qr_torch(
                stabilized=True,
                rank_policy=config.qr_rank_policy,
                rank_tol_factor=config.qr_rank_tol_factor,
            )
    else:
        lr.reg_native_svd_torch(
            svd_driver=config.svd_driver,
            cpu_svd=config.cpu_svd,
        )
        lr.reg_complex_qr_torch()

    if config.cpu_qr != "torch":
        lr.reg_cpu_qr_torch(config.cpu_qr)

    # Quimb registration: raw Symmray blocks bypass Autoray, so PEPS
    # autodiff needs the same stabilized SVD/QR choices installed in Quimb's
    # ``svd_truncated`` and ``qr_stabilized`` registries as well.
    if config.quimb_split_drivers:
        lr.reg_quimb_torch_split_drivers(
            mode=config.mode,
            svd_driver=config.svd_driver,
            cpu_svd=config.cpu_svd,
            cpu_qr=config.cpu_qr,
            # Quimb's optional raw-block driver is the stabilized custom
            # split path even when the ordinary Autoray path is native.
            # Keep its automatic fallback, but honor any explicit policy.
            svd_fallback=(
                "scipy_gesvd" if config.svd_fallback == "auto" and not config.stabilized else fallback
            ),
            qr_rank_policy=config.qr_rank_policy,
            qr_rank_tol_factor=config.qr_rank_tol_factor,
        )

    global _ACTIVE_TORCH_LINALG_CONFIG  # pylint: disable=global-statement
    _ACTIVE_TORCH_LINALG_CONFIG = config


def register_torch_linalg(
    mode="complex",
    *,
    stabilized=False,
    svd_driver="gesvd",
    cpu_svd="torch",
    svd_fallback="auto",
    svd_gap_rtol=1.0e-6,
    allow_approximate=False,
    qr_rank_policy="warn",
    qr_rank_tol_factor=1.0,
    quimb_split_drivers=False,
    cpu_qr="torch",
):
    """Configure the canonical Torch linalg rules used by Pepsy.

    This is the public configuration entry point. The lower-level
    ``reg_*_torch`` helpers are retained for advanced and compatibility uses;
    do not combine them in ordinary PEPS workflows.

    Parameters
    ----------
    mode : {"complex", "real"}, default="complex"
        Select the real or complex stabilized rule when ``stabilized=True``.
    stabilized : bool, default=False
        Keep native Torch SVD/QR by default. Set this to ``True`` to install
        Pepsy's relative-regularized SVD and validated real-QR rules.
    svd_driver : {"auto", "gesvdj", "gesvda", "gesvd"}, default="gesvd"
        CUDA cuSOLVER driver. Pepsy defaults to the exact ``"gesvd"`` route.
        ``"gesvda"`` is approximate and requires
        ``allow_approximate=True``. CPU tensors ignore this option.
    cpu_svd : {"torch", "scipy_gesdd", "scipy_gesvd"}, default="torch"
        CPU SVD implementation. SciPy choices are forward-only for native
        ``stabilized=False`` registration, and require SciPy at runtime.
    cpu_qr : {"torch", "scipy_pivoted"}, default="torch"
        Explicit forward-only CPU QR policy; see :class:`TorchLinalgConfig`.
        The pivoted option preserves paired factors but does not produce a
        triangular R. CUDA behavior is unchanged.
    svd_fallback : {"auto", "none", "scipy_gesdd", "scipy_gesvd"}, default="auto"
        SVD failure fallback. ``"auto"`` means ``"none"`` for native SVD and
        ``"scipy_gesvd"`` for stabilized SVD.
    svd_gap_rtol : float, default=1e-6
        Relative gap threshold for stabilized SVD derivatives. Smaller values
        reduce damping but can amplify numerical noise near degeneracy.
    allow_approximate : bool, default=False
        Explicitly acknowledge the accuracy tradeoff of ``svd_driver="gesvda"``.
    qr_rank_policy : {"warn", "native", "adaptive", "error"}, default="warn"
        Response to rank-deficient inputs when stabilized QR is active.
    qr_rank_tol_factor : float, default=1.0
        Multiplier for the scale-aware real-QR rank threshold.
    quimb_split_drivers : bool, default=False
        Also register Pepsy's stable Torch drivers for Quimb's
        ``qr_stabilized`` and ``svd_truncated`` split paths. Enable this for
        Torch-autodiff PEPS workflows with native Symmray blocks. The drivers
        use the same ``mode`` and a zero-safe QR phase convention
        ``phase(0)=1``. It is opt-in because this is a process-global Quimb
        registration. Passing ``False`` leaves any previously installed Quimb
        drivers unchanged; use :func:`reset_linalg_registrations` to restore
        Quimb's defaults explicitly.
    """
    config = TorchLinalgConfig(
        mode=mode,
        stabilized=stabilized,
        svd_driver=svd_driver,
        cpu_svd=cpu_svd,
        svd_fallback=svd_fallback,
        svd_gap_rtol=svd_gap_rtol,
        allow_approximate=allow_approximate,
        qr_rank_policy=qr_rank_policy,
        qr_rank_tol_factor=qr_rank_tol_factor,
        quimb_split_drivers=quimb_split_drivers,
        cpu_qr=cpu_qr,
    )
    return config.register()


def register_jax_linalg(*, stabilized=False, qr_rank_policy="native"):
    """Register JAX SVD and an explicit QR derivative policy in Autoray.

    Parameters
    ----------
    stabilized : bool, default=False
        Keep native thin SVD by default. Set this to ``True`` to install the
        full-spectrum VJP that restores Quimb's truncated cotangents and uses
        a bounded relative extension at unresolved spectral gaps. The forward
        SVD remains native; cutting a degenerate multiplet is still nonsmooth.
    qr_rank_policy : {"native", "adaptive"}, default="native"
        ``adaptive`` retains finite native reduced-QR derivatives and uses a
        relative-regularized extension at singular/nonfinite QR charts.
        This does not resolve degeneracies of the SVD itself.
    """
    if qr_rank_policy not in ("native", "adaptive"):
        raise ValueError("qr_rank_policy must be native or adaptive")
    try:
        __import__("jax")
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "register_jax_linalg requires optional dependency 'jax'. "
            "Install it with: pip install jax jaxlib."
        ) from exc
    from ..backends import linalg_jax as lr  # pylint: disable=import-outside-toplevel

    if stabilized:
        lr.reg_complex_svd_jax()
    else:
        lr.reg_native_svd_jax()
    qr_function = lr.qr_jax if qr_rank_policy == "adaptive" else lr._NATIVE_QR
    if ar.get_lib_fn("jax", "linalg.qr") is not qr_function:
        ar.register_function("jax", "linalg.qr", qr_function)


def reset_linalg_registrations(backend="all"):
    """Restore native linalg mappings and clear Pepsy registration caches.

    Parameters
    ----------
    backend : {"torch", "jax", "all"}, default="all"
        Which optional backend registration cache to reset. ``"all"`` skips
        optional backends that are not installed.
    """
    if backend not in {"torch", "jax", "all"}:
        raise ValueError("backend must be one of: all, jax, torch")

    if backend in {"torch", "all"}:
        if torch is None:
            if backend == "torch":
                raise ImportError(
                    "reset_linalg_registrations(backend='torch') requires "
                    "optional dependency 'torch'."
                )
        else:
            from ..backends import linalg_torch as lr  # pylint: disable=import-outside-toplevel

            lr.reset_torch_linalg_registrations()
            lr.reset_quimb_torch_split_drivers()
            global _ACTIVE_TORCH_LINALG_CONFIG  # pylint: disable=global-statement
            _ACTIVE_TORCH_LINALG_CONFIG = TorchLinalgConfig()

    if backend in {"jax", "all"}:
        try:
            __import__("jax")
        except ImportError:
            if backend == "jax":
                raise ImportError(
                    "reset_linalg_registrations(backend='jax') requires "
                    "optional dependency 'jax'."
                )
        else:
            from ..backends import linalg_jax as lr  # pylint: disable=import-outside-toplevel

            lr.reset_jax_linalg_registrations()


def reg_native_svd_torch():
    """Advanced compatibility helper; prefer ``register_torch_linalg``."""
    if torch is None:  # pragma: no cover - exercised in no-torch CI
        raise ImportError(
            "reg_native_svd_torch requires optional dependency 'torch'. "
            "From a Pepsy checkout, run: python -m pip install '.[torch]'."
        )
    from ..backends import linalg_torch as lr  # pylint: disable=import-outside-toplevel

    lr.reg_native_svd_torch(svd_driver="gesvd")
    global _ACTIVE_TORCH_LINALG_CONFIG  # pylint: disable=global-statement
    _ACTIVE_TORCH_LINALG_CONFIG = TorchLinalgConfig()


def reg_native_svd_jax():
    """Register native JAX thin SVD in autoray."""
    try:
        __import__("jax")
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "reg_native_svd_jax requires optional dependency 'jax'. "
            "Install it with: pip install jax jaxlib."
        ) from exc
    from ..backends import linalg_jax as lr  # pylint: disable=import-outside-toplevel

    lr.reg_native_svd_jax()


def reg_rel_svd_torch():
    """Advanced compatibility helper for stabilized Torch SVD.

    The registered autoray ``torch`` SVD uses Townsend's rectangular SVD
    reverse-mode update, compact relative stabilization of near-zero spectral
    denominators (exact reciprocals outside that region), and the phase/gauge
    correction for complex-valued SVDs.
    """
    if torch is None:  # pragma: no cover - exercised in no-torch CI
        raise ImportError(
            "reg_rel_svd_torch requires optional dependency 'torch'. "
            "From a Pepsy checkout, run: python -m pip install '.[torch]'."
        )
    from ..backends import linalg_torch as lr  # pylint: disable=import-outside-toplevel

    lr.reg_rel_svd_torch()
    global _ACTIVE_TORCH_LINALG_CONFIG  # pylint: disable=global-statement
    _ACTIVE_TORCH_LINALG_CONFIG = TorchLinalgConfig(
        mode="complex",
        stabilized=True,
    )


def reg_complex_svd_torch():
    """Advanced compatibility helper for the stabilized complex Torch SVD.

    Compatibility wrapper for :func:`reg_rel_svd_torch`.
    """
    if torch is None:  # pragma: no cover - exercised in no-torch CI
        raise ImportError(
            "reg_complex_svd_torch requires optional dependency 'torch'. "
            "From a Pepsy checkout, run: python -m pip install '.[torch]'."
        )
    from ..backends import linalg_torch as lr  # pylint: disable=import-outside-toplevel

    lr.reg_rel_svd_torch()
    global _ACTIVE_TORCH_LINALG_CONFIG  # pylint: disable=global-statement
    _ACTIVE_TORCH_LINALG_CONFIG = TorchLinalgConfig(
        mode="complex",
        stabilized=True,
    )


def reg_real_svd_torch():
    """Advanced compatibility helper for the stabilized real Torch SVD.

    This is the real counterpart of :func:`reg_rel_svd_torch`. It shares the
    robust forward path (``gesvd`` driver on CUDA plus a batched SciPy ``gesvd``
    fallback), the same Townsend rectangular reverse-mode update, and the
    compact relative stabilization of the singular-value denominators, while
    dropping the complex phase/gauge correction. It supports rectangular and
    batched real inputs.
    """
    if torch is None:  # pragma: no cover - exercised in no-torch CI
        raise ImportError(
            "reg_real_svd_torch requires optional dependency 'torch'. "
            "From a Pepsy checkout, run: python -m pip install '.[torch]'."
        )
    from ..backends import linalg_torch as lr  # pylint: disable=import-outside-toplevel

    lr.reg_real_svd_torch()
    global _ACTIVE_TORCH_LINALG_CONFIG  # pylint: disable=global-statement
    _ACTIVE_TORCH_LINALG_CONFIG = TorchLinalgConfig(
        mode="real",
        stabilized=True,
    )


def reg_complex_qr_torch():
    """Advanced compatibility helper; prefer ``register_torch_linalg``."""
    if torch is None:  # pragma: no cover - exercised in no-torch CI
        raise ImportError(
            "reg_complex_qr_torch requires optional dependency 'torch'. "
            "From a Pepsy checkout, run: python -m pip install '.[torch]'."
        )
    from ..backends import linalg_torch as lr  # pylint: disable=import-outside-toplevel

    lr.reg_complex_qr_torch()


def reg_real_qr_torch(*, rank_policy="warn", rank_tol_factor=1.0):
    """Advanced compatibility helper; prefer ``register_torch_linalg``."""
    if torch is None:  # pragma: no cover - exercised in no-torch CI
        raise ImportError(
            "reg_real_qr_torch requires optional dependency 'torch'. "
            "From a Pepsy checkout, run: python -m pip install '.[torch]'."
        )
    from ..backends import linalg_torch as lr  # pylint: disable=import-outside-toplevel

    lr.reg_real_qr_torch(
        rank_policy=rank_policy,
        rank_tol_factor=rank_tol_factor,
    )


def reg_complex_svd_jax():
    """Register complex JAX SVD custom-VJP rule in autoray."""
    try:
        __import__("jax")
    except ImportError as exc:  # pragma: no cover - exercised in no-jax CI
        raise ImportError(
            "reg_complex_svd_jax requires optional dependency 'jax'. "
            "Install it with: pip install jax jaxlib."
        ) from exc

    from ..backends import linalg_jax as lr  # pylint: disable=import-outside-toplevel

    lr.reg_complex_svd_jax()


def reg_rel_svd_jax():
    """Register JAX SVD with Pepsy's truncation-safe VJP rule in autoray."""
    try:
        __import__("jax")
    except ImportError as exc:  # pragma: no cover - exercised in no-jax CI
        raise ImportError(
            "reg_rel_svd_jax requires optional dependency 'jax'. "
            "Install it with: pip install jax jaxlib."
        ) from exc

    from ..backends import linalg_jax as lr  # pylint: disable=import-outside-toplevel

    lr.reg_rel_svd_jax()


def reg_real_svd_jax():
    """Register JAX SVD's truncation-safe VJP rule for real workloads."""
    try:
        __import__("jax")
    except ImportError as exc:  # pragma: no cover - exercised in no-jax CI
        raise ImportError(
            "reg_real_svd_jax requires optional dependency 'jax'. "
            "Install it with: pip install jax jaxlib."
        ) from exc

    from ..backends import linalg_jax as lr  # pylint: disable=import-outside-toplevel

    lr.reg_real_svd_jax()


def reg_stop_gradient_torch():
    """Register torch stop-gradient helper in autoray."""
    if torch is None:  # pragma: no cover - exercised in no-torch CI
        raise ImportError(
            "reg_stop_gradient_torch requires optional dependency 'torch'. "
            "From a Pepsy checkout, run: python -m pip install '.[torch]'."
        )
    from ..backends import linalg_torch as lr  # pylint: disable=import-outside-toplevel

    lr.reg_stop_gradient_torch()


def stop_grad(x):
    """Return ``x`` detached from autograd when the backend supports it.

    This is the public convenience wrapper for backend-agnostic code that
    otherwise would need to repeat ``ar.do("stop_gradient", x)`` boilerplate.
    """
    try:
        from ..backends import linalg_torch as lr  # pylint: disable=import-outside-toplevel

        return lr.stop_grad(x)
    except Exception:
        try:
            return ar.do("stop_gradient", x)
        except Exception:
            return x
