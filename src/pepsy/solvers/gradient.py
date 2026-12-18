"""Gradient-based parameter solvers used by sweep optimization."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from importlib import import_module
from typing import Any

import autoray as ar
import numpy as np
from tqdm.auto import tqdm

from .._internal.validation import normalize_integer

try:
    import torch
except ImportError:  # pragma: no cover - optional dependency
    torch = None

__all__ = [
    "SUPPORTED_SOLVERS",
    "GradSolverResult",
    "GradientOptimizer",
    "FDSolver",
    "optimize_packed_params",
]

SUPPORTED_SOLVERS = (
    "torch-adam",
    "torch-lbfgs",
    "torch-adamw",
    "torch-radam",
    "torch-nadam",
    "scipy",
    "nlopt",
    # Finite-difference (no autograd) backends
    "fd-adam",
    "fd-scipy",
    "fd-nlopt",
    # JAX / optax optimisers (optional deps: jax, optax)
    "jax-adam",
    "jax-adamw",
    "jax-sgd",
    "jax-rmsprop",
    "jax-lbfgs",
)

_TORCH_SOLVERS = {}
if torch is not None:
    _TORCH_SOLVERS = {
        "torch-adam": torch.optim.Adam,
        "torch-lbfgs": torch.optim.LBFGS,
        "torch-adamw": torch.optim.AdamW,
        "torch-radam": torch.optim.RAdam,
        "torch-nadam": torch.optim.NAdam,
    }

_JAX_SOLVER_NAMES = frozenset(
    {"jax-adam", "jax-adamw", "jax-sgd", "jax-rmsprop", "jax-lbfgs"}
)

_FD_SOLVER_MODULE = None


def _get_fd_solver_module():
    """Lazily import and cache the finite-difference backend module."""
    global _FD_SOLVER_MODULE  # cached module handle
    if _FD_SOLVER_MODULE is None:
        _FD_SOLVER_MODULE = import_module("pepsy.solvers.finite_difference")
    return _FD_SOLVER_MODULE

def _require_torch() -> None:
    if torch is None:  # pragma: no cover - exercised in no-torch CI
        raise ImportError(
            "pepsy.solvers.gradient requires optional dependency 'torch'. "
            "From a Pepsy checkout, run: python -m pip install '.[torch]'."
        )


def _require_jax():
    try:
        import jax  # pylint: disable=import-outside-toplevel
        import jax.numpy as jnp  # pylint: disable=import-outside-toplevel
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "jax-* solvers require optional dependency 'jax'. "
            "Install with: pip install jax jaxlib"
        ) from exc
    return jax, jnp


def _require_optax():
    try:
        import optax  # pylint: disable=import-outside-toplevel
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "jax-* solvers require optional dependency 'optax'. "
            "Install with: pip install optax"
        ) from exc
    return optax


# eq=False so the auto-generated __hash__ does not try to hash the mutable
# dict/list fields (which would raise TypeError). Instances fall back to
# identity equality and identity-based hashing, which is what we want for a
# result object that is produced once and consumed by reference.
@dataclass(frozen=True, eq=False)
class GradSolverResult:
    """Structured optimization result returned by :class:`GradientOptimizer`.

    This dataclass stores backend-agnostic outputs (parameters, loss history,
    convergence metadata, and evaluation counts). Field docs are derived from
    the dataclass members listed below.
    """

    # Backend-agnostic: holds torch.Tensor, jax.Array, np.ndarray, etc.
    params: dict[str, Any]
    history: list[float]
    solver: str
    n_steps: int
    best_loss: float
    final_loss: float
    convergence_reason: str = "maxiter"
    n_evals: int = -1

# ---------------------------------------------------------------------------
# Solver name resolution
# ---------------------------------------------------------------------------

# Map bare scipy shorthand names to the full scipy method string.
_SCIPY_SHORT_NAMES: dict[str, str] = {
    "lbfgs":        "L-BFGS-B",
    "l-bfgs-b":     "L-BFGS-B",
    "bfgs":         "BFGS",
    "cg":           "CG",
    "tnc":          "TNC",
    "slsqp":        "SLSQP",
    "trust-constr": "trust-constr",
    "trust_constr": "trust-constr",
    "cobyla":       "COBYLA",
    "nelder-mead":  "Nelder-Mead",
    "nelder_mead":  "Nelder-Mead",
}

# Bare torch short names that map to full "torch-*" solver names.
_TORCH_SHORT_NAMES: frozenset[str] = frozenset(
    {"adam", "adamw", "radam", "nadam", "lbfgs"}
)


def _resolve_solver(solver: str) -> tuple[str, str | None]:
    """Parse an extended solver string into ``(backend_name, algorithm_override)``.

    Accepts any of the following forms (case-insensitive prefix matching):

    - Exact ``SUPPORTED_SOLVERS`` names (``"nlopt"``, ``"scipy"``,
      ``"torch-adam"``, …)  →  ``(solver, None)``
    - ``"nlopt-ALGO"``   →  ``("nlopt", "ALGO")``
    - ``"scipy-METHOD"`` →  ``("scipy", METHOD_normalized)``
    - ``"fd-nlopt-ALGO"``   →  ``("fd-nlopt", "ALGO")``
    - ``"fd-scipy-METHOD"`` →  ``("fd-scipy", METHOD_normalized)``
    - Bare ``LD_*`` / ``LN_*`` / ``GD_*`` / ``GN_*`` nlopt names
      →  ``("nlopt", algo_upper)``
    - Bare scipy shorthands (``"lbfgs"``, ``"bfgs"``, ``"cg"``, …)
      →  ``("scipy", full_method_name)``
    - Bare torch short names (``"adam"``, ``"adamw"``, ``"radam"``, …)
      →  ``("torch-<name>", None)``

    The returned ``algorithm_override`` (when not ``None``) is injected into
    ``solver_options["algorithm"]`` by ``_optimize_dispatch`` if that key is
    not already present, so callers do not have to set it separately.
    """
    if not isinstance(solver, str):
        raise TypeError("solver must be a string")
    key = solver.strip().lower()

    # 1. Fast path: already an exact SUPPORTED_SOLVERS backend name.
    if key in SUPPORTED_SOLVERS:
        return key, None

    # 2. Explicit "nlopt-ALGO" prefix.
    if key.startswith("nlopt-"):
        algo = solver[6:].strip()  # preserve original case (NLopt is case-sensitive)
        return "nlopt", algo

    # 3. Explicit "scipy-METHOD" prefix.
    if key.startswith("scipy-"):
        suffix = key[6:]
        method = _SCIPY_SHORT_NAMES.get(suffix, solver[6:].strip())
        return "scipy", method

    # 4. Explicit finite-difference "fd-nlopt-ALGO" prefix.
    if key.startswith("fd-nlopt-"):
        algo = solver[9:].strip()  # preserve original case (NLopt is case-sensitive)
        return "fd-nlopt", algo

    # 5. Explicit finite-difference "fd-scipy-METHOD" prefix.
    if key.startswith("fd-scipy-"):
        suffix = key[9:]
        method = _SCIPY_SHORT_NAMES.get(suffix, solver[9:].strip())
        return "fd-scipy", method

    # 6. Bare nlopt algorithm names: LD_* / LN_* / GD_* / GN_*
    key_up = key.upper()
    if key_up[:3] in ("LD_", "LN_", "GD_", "GN_"):
        return "nlopt", key_up

    # 7. Bare scipy method shorthand.
    if key in _SCIPY_SHORT_NAMES:
        return "scipy", _SCIPY_SHORT_NAMES[key]

    # 8. Bare torch optimizer short name.
    if key in _TORCH_SHORT_NAMES:
        return f"torch-{key}", None

    supported = ", ".join(SUPPORTED_SOLVERS)
    raise ValueError(
        f"Unsupported solver={solver!r}. "
        f"Supported backend names: {supported}; "
        "or use an 'nlopt-ALGO' / 'scipy-METHOD' / 'torch-NAME' prefix, "
        "a bare LD_*/LN_* nlopt name, or a bare scipy shorthand."
    )


def _normalize_solver_name(solver: str) -> str:
    """Return the backend name for *solver*, resolving any extended syntax.

    Delegates to :func:`_resolve_solver`; kept for backward compatibility.
    """
    backend, _ = _resolve_solver(solver)
    return backend


def _ensure_fd_solver(solver: str, *, where: str = "solver") -> str:
    """Validate and normalize *solver* to an FD backend solver string.

    Accepted forms:
    - explicit FD names: ``fd-adam``, ``fd-scipy-*``, ``fd-nlopt-*``
    - NLopt forms, auto-mapped to FD-NLopt:
      ``LD_*``/``LN_*``/``GD_*``/``GN_*`` or ``nlopt-ALGO``
    """
    backend, algo = _resolve_solver(solver)
    if backend in {"fd-adam", "fd-scipy", "fd-nlopt"}:
        return solver
    if backend == "nlopt":
        if not algo:
            raise ValueError(
                f"{where}={solver!r} is missing an NLopt algorithm. "
                "Use e.g. 'LD_VAR2' or 'nlopt-LD_VAR2'."
            )
        return f"fd-nlopt-{algo}"
    if backend not in {"fd-adam", "fd-scipy", "fd-nlopt"}:
        raise ValueError(
            f"{where} must resolve to an FD solver "
            f"('fd-adam', 'fd-scipy', or 'fd-nlopt-*'), got {solver!r}."
        )
    return solver


def _as_trainable_tensor(value: Any) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        tensor = value.detach()
    else:
        tensor = torch.as_tensor(value)
    if not (tensor.is_floating_point() or tensor.is_complex()):
        tensor = tensor.to(dtype=torch.float64)
    # Solvers write trial iterates in place. Neither detach() nor contiguous()
    # guarantees independent storage: caller tensors, NumPy arrays, and saved
    # tensor-network rollback states could otherwise change during a solve.
    # Clone once on the original device, also making strided inputs contiguous
    # for torch.optim.LBFGS's gradient .view(-1).
    return tensor.clone(memory_format=torch.contiguous_format).requires_grad_(True)


class _LossContractError(ValueError):
    """An invalid loss interface, rather than a recoverable numerical trial."""


def _validate_loss_imaginary(imag, imag_tol=1e-10):
    imag_mag = abs(float(imag))
    if not np.isfinite(imag_mag) or imag_mag > imag_tol:
        raise _LossContractError(
            f"loss_fn returned complex loss with imag={imag_mag:.3e}; expected near-real scalar."
        )


def _scalar_real_loss(loss: Any, imag_tol: float = 1e-10) -> torch.Tensor:
    """Convert scalar loss to a real-valued tensor, with complex safety checks."""
    if not isinstance(loss, torch.Tensor):
        loss = torch.as_tensor(loss)
    if loss.numel() != 1:
        raise _LossContractError("loss_fn must return a scalar")
    if loss.is_complex():
        _validate_loss_imaginary(complex(loss.detach().cpu()).imag, imag_tol)
        loss = loss.real
    return loss


def _param_ordered_items(params_init: Mapping[str, Any]):
    return [(name, _as_trainable_tensor(value)) for name, value in params_init.items()]


def _build_param_specs(items: list[tuple[str, torch.Tensor]]):
    """Create per-parameter metadata with direct tensor refs for fast access."""
    specs = []
    for name, tensor in items:
        data = tensor.detach()
        numel = int(data.numel())
        shape = tuple(data.shape)
        specs.append(
            {
                "name": name,
                "tensor": tensor,
                "shape": shape,
                "numel": numel,
                "dtype": data.dtype,
                "device": tensor.device,
                "is_complex": bool(data.is_complex()),
            }
        )
    return specs


def _flatten_params_real_torch(specs: list[dict[str, Any]]) -> torch.Tensor:
    """Flatten potentially complex tensors to a single CPU float64 tensor.

    Concatenation is done on the source device first so that only a single
    device→CPU transfer is needed (instead of one per tensor).
    """
    parts: list[torch.Tensor] = []
    for spec in specs:
        data = spec["tensor"].detach()
        if spec["is_complex"]:
            parts.append(data.real.reshape(-1).to(dtype=torch.float64))
            parts.append(data.imag.reshape(-1).to(dtype=torch.float64))
        else:
            parts.append(data.reshape(-1).to(dtype=torch.float64))
    if not parts:
        return torch.empty(0, dtype=torch.float64, device="cpu")
    # Single cat on source device, then one bulk transfer to CPU.
    return torch.cat(parts).detach().to(device="cpu")


def _flatten_params_real_numpy(specs: list[dict[str, Any]]) -> np.ndarray:
    """Flatten params to NumPy float64 vector (for SciPy/NLopt only)."""
    flat = _flatten_params_real_torch(specs)
    return flat.numpy().copy()


def _assign_flat_params(vector: np.ndarray | torch.Tensor, specs: list[dict[str, Any]]):
    if isinstance(vector, torch.Tensor):
        vector_t = vector.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
    else:
        vector_np = np.asarray(vector, dtype=np.float64)
        if not vector_np.flags.writeable:
            vector_np = np.array(vector_np, dtype=np.float64, copy=True)
        vector_t = torch.from_numpy(vector_np).to(device="cpu", dtype=torch.float64).reshape(-1)
    offset = 0
    for spec in specs:
        tensor = spec["tensor"]
        numel = spec["numel"]
        shape = spec["shape"]
        dtype = spec["dtype"]
        device = spec["device"]
        if spec["is_complex"]:
            real_slice = vector_t[offset : offset + numel].reshape(shape)
            offset += numel
            imag_slice = vector_t[offset : offset + numel].reshape(shape)
            offset += numel
            real_t = real_slice.to(device=device, dtype=torch.float64)
            imag_t = imag_slice.to(device=device, dtype=torch.float64)
            value = torch.complex(real_t, imag_t).to(dtype=dtype)
        else:
            value = vector_t[offset : offset + numel].reshape(shape).to(device=device, dtype=dtype)
            offset += numel
        with torch.no_grad():
            tensor.copy_(value)
        tensor.requires_grad_(True)


def _clone_param_state(params_run: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {name: tensor.detach().clone() for name, tensor in params_run.items()}


def _check_finite_torch_gradients(parameters):
    device_checks = {}
    for parameter in parameters:
        grad = parameter.grad
        if grad is not None:
            values = grad.coalesce().values() if grad.is_sparse else grad
            finite = torch.isfinite(values).all()
            if finite.device.type != "cpu":
                device_checks.setdefault(finite.device, []).append(finite)
            elif not finite:
                raise FloatingPointError("loss_fn produced a non-finite gradient")
    # Synchronize once per accelerator instead of once per MPS core.
    if any(not torch.stack(checks).all() for checks in device_checks.values()):
        raise FloatingPointError("loss_fn produced a non-finite gradient")


def _restore_param_state(params_run: dict[str, torch.Tensor], state: Mapping[str, torch.Tensor]) -> None:
    for name, tensor in state.items():
        with torch.no_grad():
            params_run[name].copy_(tensor)
        params_run[name].requires_grad_(True)


def _flatten_grads_real(specs: list[dict[str, Any]]) -> np.ndarray:
    parts: list[torch.Tensor] = []
    device = None
    for spec in specs:
        numel = spec["numel"]
        grad = spec["tensor"].grad
        if grad is None:
            # Use source device for zero-fill so cat stays on one device.
            dev = spec["device"]
            if spec["is_complex"]:
                parts.append(torch.zeros(numel, dtype=torch.float64, device=dev))
                parts.append(torch.zeros(numel, dtype=torch.float64, device=dev))
            else:
                parts.append(torch.zeros(numel, dtype=torch.float64, device=dev))
            continue
        if device is None:
            device = grad.device
        grad_d = grad.detach()
        if spec["is_complex"]:
            parts.append(grad_d.real.reshape(-1).to(dtype=torch.float64))
            parts.append(grad_d.imag.reshape(-1).to(dtype=torch.float64))
        else:
            parts.append(grad_d.reshape(-1).to(dtype=torch.float64))
    if not parts:
        return np.empty(0, dtype=np.float64)
    # Single cat on source device, then one bulk transfer to CPU.
    return torch.cat(parts).detach().to(device="cpu").numpy().copy()


def _evaluate_loss_and_grad(
    vector: np.ndarray,
    params_run: dict[str, torch.Tensor],
    specs: list[dict[str, Any]],
    loss_fn: Callable[[dict[str, torch.Tensor]], torch.Tensor],
):
    _assign_flat_params(vector, specs)
    for spec in specs:
        spec["tensor"].grad = None
    loss = _scalar_real_loss(loss_fn(params_run))
    loss.backward()
    grad_vec = _flatten_grads_real(specs)
    return float(loss.detach().cpu()), grad_vec


def _build_loss_from_flat(
    specs: list[dict[str, Any]],
    loss_fn: Callable[[dict[str, torch.Tensor]], torch.Tensor],
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Return a differentiable scalar function of the flat real parameter vector.

    Unlike :func:`_evaluate_loss_and_grad`, this preserves the autograd graph
    through the flat vector, enabling second-order differentiation.
    Used by :func:`_evaluate_hessian` and :func:`_evaluate_hessp`.
    """
    unpack = _torch_unpack_from_flat(specs)

    def _loss(x_vec: torch.Tensor) -> torch.Tensor:
        return _scalar_real_loss(loss_fn(unpack(x_vec)))

    return _loss


def _torch_unpack_from_flat(specs):
    def unpack(x_vec):
        params_tmp: dict[str, torch.Tensor] = {}
        offset = 0
        for spec in specs:
            name = spec["name"]
            numel = spec["numel"]
            shape = spec["shape"]
            dtype = spec["dtype"]
            device = spec["device"]
            if spec["is_complex"]:
                real_part = x_vec[offset : offset + numel].reshape(shape)
                offset += numel
                imag_part = x_vec[offset : offset + numel].reshape(shape)
                offset += numel
                val = torch.complex(
                    real_part.to(device=device, dtype=torch.float64),
                    imag_part.to(device=device, dtype=torch.float64),
                ).to(dtype=dtype)
            else:
                val = x_vec[offset : offset + numel].reshape(shape).to(device=device, dtype=dtype)
                offset += numel
            params_tmp[name] = val
        return params_tmp

    return unpack


def _evaluate_hessian(
    vector: np.ndarray,
    specs: list[dict[str, Any]],
    loss_fn: Callable[[dict[str, torch.Tensor]], torch.Tensor],
) -> np.ndarray:
    """Compute the full n\u00d7n Hessian matrix via ``torch.autograd.functional.hessian``.

    Cost: O(n) backward passes where n = number of real parameters.
    Only practical for small parameter counts (< ~50).  Used by trust-exact.
    """
    x0 = torch.tensor(vector, dtype=torch.float64)
    loss_from_flat = _build_loss_from_flat(specs, loss_fn)
    H = torch.autograd.functional.hessian(loss_from_flat, x0)
    return np.array(H.detach().cpu().numpy(), dtype=np.float64)


def _evaluate_hessp(
    vector: np.ndarray,
    p: np.ndarray,
    specs: list[dict[str, Any]],
    loss_fn: Callable[[dict[str, torch.Tensor]], torch.Tensor],
) -> np.ndarray:
    """Compute the Hessian-vector product H(x)@p via ``torch.autograd.functional.vhp``.

    Cost: O(1) backward passes (one forward + one reverse-mode AD pass).
    Suitable for trust-krylov and Newton-CG — much cheaper than the full Hessian.
    """
    x0 = torch.tensor(vector, dtype=torch.float64)
    p_tensor = torch.tensor(p, dtype=torch.float64)
    loss_from_flat = _build_loss_from_flat(specs, loss_fn)
    _, hvp = torch.autograd.functional.vhp(loss_from_flat, x0, p_tensor)
    return np.array(hvp.detach().cpu().numpy(), dtype=np.float64)


def _as_numpy_vector(values: Any, size: int, *, key: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 0:
        return np.full(size, float(arr), dtype=np.float64)
    if arr.shape != (size,):
        raise ValueError(f"{key} must be scalar or length-{size} vector.")
    return arr


def _resolve_bounds_arrays(
    *,
    bounds: Any,
    lower: Any,
    upper: Any,
    size: int,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Normalize optional flat-vector bounds to ``(lower, upper)`` arrays."""
    if bounds is not None:
        if lower is not None or upper is not None:
            raise ValueError("Use either bounds or lower_bounds/upper_bounds, not both.")
        bounds_arr = np.asarray(bounds, dtype=np.float64)
        if bounds_arr.shape != (size, 2):
            raise ValueError(f"bounds must have shape ({size}, 2).")
        lower_arr = bounds_arr[:, 0].copy()
        upper_arr = bounds_arr[:, 1].copy()
    elif lower is not None or upper is not None:
        lower_arr = _as_numpy_vector(-np.inf if lower is None else lower, size, key="lower_bounds")
        upper_arr = _as_numpy_vector(np.inf if upper is None else upper, size, key="upper_bounds")
    else:
        return None, None
    if np.any(lower_arr > upper_arr):
        raise ValueError("lower_bounds must be <= upper_bounds for every parameter.")
    return lower_arr, upper_arr


_SCIPY_METHOD_MAP: dict[str, str] = {
    # L-BFGS-B aliases
    "L_BFGS_B": "L-BFGS-B",
    "L_BFGS": "L-BFGS-B",
    "LBFGS": "L-BFGS-B",
    "LD_LBFGS": "L-BFGS-B",
    # Other gradient-based methods
    "CG": "CG",
    "BFGS": "BFGS",
    "TNC": "TNC",
    "SLSQP": "SLSQP",
    "TRUST_CONSTR": "trust-constr",
    "TRUST_KRYLOV": "trust-krylov",
    "NEWTON_CG": "Newton-CG",
    # Hessian-based trust-region
    "TRUST_EXACT": "trust-exact",
    "TRUST_NCG": "trust-ncg",
}

_SCIPY_BOUNDS_METHODS: frozenset[str] = frozenset(
    {"L-BFGS-B", "TNC", "SLSQP", "trust-constr"}
)
# Methods that use a Hessian-vector product callable (hessp): O(1) backward pass per call.
# Much cheaper than a full Hessian; suitable for mid-size problems.
_SCIPY_HESSP_METHODS: frozenset[str] = frozenset({"trust-krylov", "trust-ncg", "Newton-CG"})
# Methods that require the full n×n Hessian matrix: O(n) backward passes per call.
# Only practical when the number of optimised parameters is small (< ~50).
_SCIPY_HESS_METHODS: frozenset[str] = frozenset({"trust-exact"})


def _normalize_scipy_method(name: Any, *, key: str) -> str:
    if not isinstance(name, str):
        raise TypeError(f"{key} must be a string")
    normalized = name.strip().upper().replace("-", "_")
    method = _SCIPY_METHOD_MAP.get(normalized)
    if method is None:
        valid = sorted(_SCIPY_METHOD_MAP.values())
        raise ValueError(
            f"Unknown scipy algorithm {name!r}. "
            f"Supported: {', '.join(dict.fromkeys(valid))}"
        )
    return method


def _as_nonnegative_float(value: Any, *, key: str) -> float:
    out = float(value)
    if not np.isfinite(out) or out < 0.0:
        raise ValueError(f"{key} must be finite and >= 0")
    return out


def _pop_lbfgs_tolerances(options, *, default_gtol):
    """Read the shared L-BFGS tolerances, consuming both option spellings."""
    ftol = _as_nonnegative_float(options.pop("ftol", options.pop("ftol_rel", 0.0)), key="ftol")
    gtol = _as_nonnegative_float(options.pop("gtol", options.pop("xtol_rel", default_gtol)), key="gtol")
    return ftol, gtol


def _format_pbar_postfix(
    *,
    step: int,
    evals: int,
    ev_per_step: float | int | None,
    gnorm: float | str | None,
    loss: float | str | None,
    best: float | str | None,
) -> dict[str, Any]:
    """Return a uniform tqdm postfix dict shared by all solver backends.

    Keys (in display order):
        ev/it : evaluations consumed by the latest iteration (omitted when
                ``ev_per_step=None``).  Pass ``None`` for backends where
                this metric is trivially 1 and adds no information — e.g.
                NLopt LD_*/LN_* algorithms call the Python objective exactly
                once per gradient step (line searches run in compiled C++).
        ||g|| : gradient norm at the latest evaluation
        loss  : latest loss value
        best  : best loss seen so far

    The cumulative evaluation count is intentionally omitted: tqdm already
    shows the iteration counter in its bar prefix, and ``n_evals`` is
    available on the returned :class:`GradSolverResult`.
    """
    def _fmt(v):
        if isinstance(v, str):
            return v
        if v is None:
            return "nan"
        try:
            fv = float(v)
        except (TypeError, ValueError):
            return str(v)
        if not np.isfinite(fv):
            return "nan"
        return f"{fv:.3e}"

    # ``step`` and cumulative ``ev`` are omitted: tqdm already shows the
    # iteration count in its bar prefix (e.g. "58/2000"), and total
    # evaluations are reported on the final :class:`GradSolverResult`.
    postfix: dict[str, Any] = {}

    # ev/it: only shown when the backend reports a meaningful per-iteration
    # evaluation cost (i.e. ev_per_step is not None).
    if ev_per_step is not None:
        if isinstance(ev_per_step, str):
            postfix["ev/it"] = ev_per_step
        else:
            try:
                evf = float(ev_per_step)
            except (TypeError, ValueError):
                postfix["ev/it"] = str(ev_per_step)
            else:
                postfix["ev/it"] = f"{int(evf)}" if evf == int(evf) else f"{evf:.1f}"

    postfix["||g||"] = _fmt(gnorm)
    postfix["loss"] = _fmt(loss)
    postfix["best"] = _fmt(best)
    return postfix


def _pop_step_count(options: dict[str, Any], *, default: int) -> int:
    # Consume all aliases so lower-priority keys cannot leak to the backend.
    counts = [options.pop(key) for key in ("maxiter", "maxeval", "its_max") if key in options]
    steps = int(counts[0] if counts else default)
    if steps <= 0:
        raise ValueError("step count must be >= 1")
    return steps


def _pop_common_controls(
    options: dict[str, Any],
    *,
    default_steps: int,
    default_bad_max: int,
    default_penalty: float,
):
    max_steps = _pop_step_count(options, default=default_steps)
    patience = options.pop("patience", None)
    min_steps = int(options.pop("min_steps", options.pop("min_evals", 0)))
    min_improve = float(options.pop("min_improve", 0.0))
    restore_best = bool(options.pop("restore_best", True))
    bad_max = int(options.pop("bad_max", default_bad_max))
    penalty_on_bad = float(options.pop("penalty_on_bad", options.pop("penalty_value", default_penalty)))
    angle_wrap = bool(options.pop("angle_wrap", False))
    # ``assume_nonnegative``: if True, only loss values >= -best_neg_tol are
    # eligible to update the best-so-far tracker. Use this when the loss is
    # mathematically nonnegative (e.g. infidelity, squared error) and stray
    # negative values are numerical artefacts that should not be "won" by
    # the optimiser. Honored by torch, scipy, nlopt and jax backends.
    assume_nonnegative = bool(options.pop("assume_nonnegative", False))
    best_neg_tol = float(options.pop("best_neg_tol", 1e-12))

    if patience is not None and int(patience) < 0:
        raise ValueError("patience must be >= 0 or None")
    if min_steps < 0:
        raise ValueError("min_steps must be >= 0")
    if bad_max <= 0:
        raise ValueError("bad_max must be >= 1")
    if not np.isfinite(penalty_on_bad):
        raise ValueError("penalty_on_bad must be finite")
    if best_neg_tol < 0.0:
        raise ValueError("best_neg_tol must be >= 0")

    return {
        "max_steps": max_steps,
        "patience": None if patience is None else int(patience),
        "min_steps": min_steps,
        "min_improve": min_improve,
        "restore_best": restore_best,
        "bad_max": bad_max,
        "penalty_on_bad": penalty_on_bad,
        "angle_wrap": angle_wrap,
        "assume_nonnegative": assume_nonnegative,
        "best_neg_tol": best_neg_tol,
    }


def _accept_as_best(loss_value: float, controls: Mapping[str, Any]) -> bool:
    """Whether ``loss_value`` is eligible to update the best-so-far tracker.

    When ``controls['assume_nonnegative']`` is True, values below
    ``-controls['best_neg_tol']`` are rejected (treated as numerical
    artefacts of an otherwise nonnegative loss).
    """
    if controls["assume_nonnegative"] and loss_value < -controls["best_neg_tol"]:
        return False
    return True


def _nlopt_stop_reason(code):
    return {1: "success", 2: "stopval", 3: "ftol", 4: "xtol",
            5: "maxeval", 6: "maxtime"}.get(code, f"nlopt_status:{code}")


def _build_torch_scheduler(optimizer, options: dict[str, Any], *, max_steps: int):
    scheduler_name = options.pop("scheduler", None)
    if scheduler_name is None or str(scheduler_name).lower() in {"none", "constant"}:
        return None, "none"

    name = str(scheduler_name).lower()
    eta_min = float(options.pop("eta_min", 1e-8))
    if name == "cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, max_steps),
            eta_min=eta_min,
        )
        return sched, "cosine"
    if name == "step":
        step_size = int(options.pop("step_size", 50))
        gamma = float(options.pop("gamma", 0.5))
        sched = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=step_size,
            gamma=gamma,
        )
        return sched, "step"
    if name == "plateau":
        plateau_patience = int(options.pop("plateau_patience", 50))
        plateau_factor = float(options.pop("plateau_factor", 0.5))
        plateau_threshold = float(options.pop("plateau_threshold", 1e-4))
        plateau_cooldown = int(options.pop("plateau_cooldown", 0))
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=plateau_factor,
            patience=plateau_patience,
            threshold=plateau_threshold,
            cooldown=plateau_cooldown,
            min_lr=eta_min,
        )
        return sched, "plateau"
    raise ValueError(
        "scheduler must be one of: none/constant, cosine, step, plateau"
    )


def _step_torch_scheduler(scheduler, kind: str, loss_value: float) -> None:
    if scheduler is None:
        return
    if kind == "plateau":
        scheduler.step(loss_value)
        return
    scheduler.step()


def _iter_steps(
    n_steps: int,
    *,
    progress: bool,
    opt_desc: str | None,
):
    iterator = range(n_steps)
    if not progress:
        return iterator
    return tqdm(iterator, total=n_steps, desc=opt_desc or "opt", leave=False, colour="CYAN", dynamic_ncols=True)


def _run_torch_solver(
    items: list[tuple[str, torch.Tensor]],
    loss_fn: Callable[[dict[str, torch.Tensor]], torch.Tensor],
    *,
    solver_name: str,
    lr: float,
    solver_options: dict[str, Any],
    n_steps: int,
    log_every: int,
    progress: bool,
    opt_desc: str | None,
    progress_callback: Callable[[int, float], None] | None,
):
    params_run = dict(items)
    specs = _build_param_specs(items)
    options = dict(solver_options)
    # maxeval is an nlopt concept; discard it so it doesn't override n_steps for torch solvers.
    options.pop("maxeval", None)
    controls = _pop_common_controls(
        options,
        default_steps=n_steps,
        default_bad_max=5,
        default_penalty=1e20,
    )
    ftol = 0.0
    if solver_name == "torch-lbfgs":
        explicit_ftol = "ftol" in options or "ftol_rel" in options
        ftol, gtol = _pop_lbfgs_tolerances(options, default_gtol=1e-7)
        options.setdefault("tolerance_grad", gtol)
        if explicit_ftol:
            options.setdefault("tolerance_change", min(ftol, 1e-9))
    for key in (
        "method",
        "algorithm",
        "optimizer",
        "ftol",
        "ftol_rel",
        "gtol",
        "xtol_rel",
        "ftol_abs",
        "xtol_abs",
        "stopval",
        "ema_alpha",
        "assume_nonnegative",
        "best_neg_tol",
    ):
        options.pop(key, None)
    bounds = options.pop("bounds", None)
    lower = options.pop("lower_bounds", None)
    upper = options.pop("upper_bounds", None)
    grad_clip_norm = options.pop("clip_grad_norm", options.pop("grad_clip_norm", None))
    grad_clip_value = options.pop("grad_clip_value", None)
    max_step_norm = options.pop("max_step_norm", options.pop("max_step", None))
    if grad_clip_norm is not None and float(grad_clip_norm) <= 0.0:
        raise ValueError("clip_grad_norm must be > 0 when set")
    if max_step_norm is not None and float(max_step_norm) <= 0.0:
        raise ValueError("max_step_norm must be > 0 when set")

    scheduler_options = {}
    for key in (
        "scheduler",
        "eta_min",
        "step_size",
        "gamma",
        "plateau_patience",
        "plateau_factor",
        "plateau_threshold",
        "plateau_cooldown",
    ):
        if key in options:
            scheduler_options[key] = options.pop(key)

    optimizer_cls = _TORCH_SOLVERS[solver_name]
    param_list = list(params_run.values())
    flat_size = sum(spec["numel"] * (2 if spec["is_complex"] else 1) for spec in specs)
    lower_arr, upper_arr = _resolve_bounds_arrays(
        bounds=bounds, lower=lower, upper=upper, size=flat_size,
    )

    def _clip_params_to_bounds() -> None:
        if lower_arr is None or upper_arr is None:
            return
        flat = _flatten_params_real_numpy(specs)
        clipped = np.clip(flat, lower_arr, upper_arr)
        if not np.array_equal(flat, clipped):
            _assign_flat_params(clipped, specs)

    if lower_arr is not None and upper_arr is not None:
        _clip_params_to_bounds()
    optimizer = optimizer_cls(param_list, lr=lr, **options)

    lbfgs_state = None
    if isinstance(optimizer, torch.optim.LBFGS):
        lbfgs_state = optimizer.state[param_list[0]]
        # torch.optim.LBFGS._gather_flat_grad uses .view(-1) which fails for
        # complex tensors (stride incompatibility). Patch it to use .reshape(-1).
        def _patched_gather_flat_grad(self_lbfgs):
            views = []
            for group in self_lbfgs.param_groups:
                for p in group['params']:
                    if p.grad is None:
                        view = p.new(p.numel()).zero_()
                    elif p.grad.is_sparse:
                        view = p.grad.to_dense().reshape(-1)
                    else:
                        view = p.grad.reshape(-1)
                    if torch.is_complex(view):
                        view = torch.view_as_real(view).reshape(-1)
                    views.append(view)
            return torch.cat(views, 0)
        import types
        optimizer._gather_flat_grad = types.MethodType(_patched_gather_flat_grad, optimizer)
    scheduler, scheduler_kind = _build_torch_scheduler(
        optimizer,
        scheduler_options,
        max_steps=controls["max_steps"],
    )

    history: list[float] = []
    best_loss = float("inf")
    best_params = _clone_param_state(params_run)
    convergence_reason = "maxiter"
    step_iter = _iter_steps(
        controls["max_steps"],
        progress=progress,
        opt_desc=opt_desc,
    )
    bad_consecutive = 0
    last_improve_step = 0
    eval_counter = {"value": 0}
    last_step_evals = 0
    previous_loss = None

    for step in step_iter:
        optimizer.zero_grad(set_to_none=True)
        eval_counter["value"] += 1
        loss = _scalar_real_loss(loss_fn(params_run))
        if not torch.isfinite(loss):
            previous_loss = None
            bad_consecutive += 1
            loss_value = controls["penalty_on_bad"]
            history.append(loss_value)
            _step_torch_scheduler(scheduler, scheduler_kind, float("inf"))
            step_num = step + 1
            ev_this = eval_counter["value"] - last_step_evals
            last_step_evals = eval_counter["value"]
            if progress:
                step_iter.set_postfix(_format_pbar_postfix(
                    step=step_num, evals=eval_counter["value"], ev_per_step=ev_this,
                    gnorm="nan", loss="nan", best=best_loss,
                ))
            if progress_callback is not None and (step_num % log_every == 0):
                progress_callback(step_num, loss_value)
            if (bad_consecutive >= controls["bad_max"]) and (step_num >= controls["min_steps"]):
                convergence_reason = "bad_max"
                break
            continue

        bad_consecutive = 0
        loss_value = float(loss.detach().cpu())
        history.append(loss_value)
        if (
            _accept_as_best(loss_value, controls)
            and (loss_value + controls["min_improve"] < best_loss)
        ):
            best_loss = loss_value
            best_params = _clone_param_state(params_run)
            last_improve_step = step + 1

        loss.backward()
        _check_finite_torch_gradients(param_list)
        if (ftol > 0.0 and previous_loss is not None and step >= controls["min_steps"]
                and 0.0 <= previous_loss - loss_value <= ftol * max(1.0, abs(previous_loss), abs(loss_value))):
            convergence_reason = "ftol"
            break
        previous_loss = loss_value

        if max_step_norm is not None:
            prev_flat = torch.nn.utils.parameters_to_vector(param_list).detach()
        if grad_clip_value is not None:
            torch.nn.utils.clip_grad_value_(param_list, float(grad_clip_value))
        if grad_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(param_list, float(grad_clip_norm))
        gradient_converged = False
        if lbfgs_state is not None:
            # LBFGS calls _gather_flat_grad() using the current grads BEFORE calling
            # the closure, so fix contiguity here as well as inside the closure.
            for _p in param_list:
                if isinstance(_p, torch.Tensor) and _p.grad is not None and not _p.grad.is_contiguous():
                    _p.grad.data = _p.grad.data.contiguous()
            def _closure():
                optimizer.zero_grad(set_to_none=True)
                eval_counter["value"] += 1
                _l = _scalar_real_loss(loss_fn(params_run))
                _l.backward()
                _check_finite_torch_gradients(param_list)
                # Also fix inside closure for subsequent line-search evaluations.
                for _p in param_list:
                    if isinstance(_p, torch.Tensor) and _p.grad is not None and not _p.grad.is_contiguous():
                        _p.grad.data = _p.grad.data.contiguous()
                return _l
            previous_iterations = lbfgs_state.get("n_iter", 0)
            optimizer.step(_closure)
            # Native L-BFGS increments n_iter on entry to its inner loop.
            # A positive inner budget with no entry means its initial
            # gradient check already accepted the current point.
            gradient_converged = (optimizer.param_groups[0]["max_iter"] > 0
                                  and lbfgs_state.get("n_iter") == previous_iterations)
        else:
            optimizer.step()

        if max_step_norm is not None:
            with torch.no_grad():
                cur_flat = torch.nn.utils.parameters_to_vector(param_list)
                delta = cur_flat - prev_flat
                delta_norm = float(torch.linalg.vector_norm(delta).detach().cpu().item())
                step_max = float(max_step_norm)
                if delta_norm > step_max:
                    clipped = prev_flat + delta * (step_max / (delta_norm + 1e-12))
                    torch.nn.utils.vector_to_parameters(clipped, param_list)

        _clip_params_to_bounds()

        _step_torch_scheduler(scheduler, scheduler_kind, loss_value)

        if controls["angle_wrap"]:
            with torch.no_grad():
                _TWO_PI = 2.0 * np.pi
                for spec in specs:
                    if not spec["is_complex"]:
                        t = spec["tensor"]
                        t.data = (t.data + np.pi) % _TWO_PI - np.pi

        step_num = step + 1
        ev_this = eval_counter["value"] - last_step_evals
        last_step_evals = eval_counter["value"]
        if progress:
            _gnorm = float(
                sum(
                    # Use .norm() on the raw (possibly complex) grad — handles real/complex
                    # uniformly without discarding imaginary parts via float cast.
                    float(spec["tensor"].grad.detach().norm().real) ** 2
                    for spec in specs
                    if spec["tensor"].grad is not None
                ) ** 0.5
            )
            step_iter.set_postfix(_format_pbar_postfix(
                step=step_num, evals=eval_counter["value"], ev_per_step=ev_this,
                gnorm=_gnorm, loss=loss_value, best=best_loss,
            ))
        if progress_callback is not None and (step_num % log_every == 0):
            progress_callback(step_num, loss_value)
        if gradient_converged and not controls["angle_wrap"] and step_num >= controls["min_steps"]:
            convergence_reason = "gradient_tol"
            break
        if controls["patience"] is not None and step_num >= controls["min_steps"]:
            if (step_num - last_improve_step) >= controls["patience"]:
                convergence_reason = "patience"
                break

    # Score the terminal update, including the last LBFGS closure's update.
    eval_counter["value"] += 1
    try:
        # A valid objective may itself use autograd (e.g. derivative penalties).
        final_loss = float(_scalar_real_loss(loss_fn(params_run)).detach().cpu())
    except _LossContractError:
        raise
    except (FloatingPointError, RuntimeError, ValueError):
        final_loss = float("nan")
    if (np.isfinite(final_loss) and _accept_as_best(final_loss, controls)
            and final_loss + controls["min_improve"] < best_loss):
        best_loss = final_loss
        best_params = _clone_param_state(params_run)
    if controls["restore_best"] and np.isfinite(best_loss):
        _restore_param_state(params_run, best_params)
        final_loss = best_loss
    if progress_callback is not None:
        progress_callback(max(1, len(history)), final_loss)

    return params_run, history, best_loss, final_loss, convergence_reason, eval_counter["value"]


def _is_jax_array(value: Any) -> bool:
    """Detect native JAX inputs without importing an optional backend."""
    return type(value).__module__.split(".", 1)[0] in {"jax", "jaxlib"}


class _TorchHostProblem:
    """Torch autograd callbacks for host-controlled SciPy/NLopt solvers."""

    def __init__(self, items, loss_fn):
        self.params = dict(items)
        self.specs = _build_param_specs(items)
        self.x0 = _flatten_params_real_numpy(self.specs)
        self.loss_fn = loss_fn

    def value_and_grad(self, vector):
        return _evaluate_loss_and_grad(vector, self.params, self.specs, self.loss_fn)

    def value(self, vector):
        self.assign(vector)
        with torch.no_grad():
            return self.loss_value()

    def assign(self, vector):
        _assign_flat_params(vector, self.specs)

    def loss_value(self):
        return float(_scalar_real_loss(self.loss_fn(self.params)).detach().cpu())

    def hessian(self, vector):
        return _evaluate_hessian(vector, self.specs, self.loss_fn)

    def hessp(self, vector, direction):
        return _evaluate_hessp(vector, direction, self.specs, self.loss_fn)


@dataclass(frozen=True, eq=False)
class _LossWithData:
    """Bind numeric data without making it part of a JAX compilation key."""

    function: Callable
    data: tuple
    jax_evaluators: dict | None = None
    iteration_callback: Callable[[int, tuple[float, ...]], None] | None = None

    def __call__(self, params):
        return self.function(params, *self.data)


def _jax_host_evaluators(loss_fn, specs, record_terms=False):
    jax, jnp = _require_jax()

    def unpack(vector):
        params = {}
        offset = 0
        for name, shape, size, dtype, is_complex in specs:
            value = vector[offset:offset + size]
            offset += size
            if is_complex:
                value = value + 1j * vector[offset:offset + size]
                offset += size
            params[name] = value.astype(dtype).reshape(shape)
        return params

    def loss_with_imag(vector, data):
        params = unpack(vector)
        if record_terms:
            loss, terms = loss_fn(params, *data, return_terms=True)
        else:
            loss = loss_fn(params, *data)
        loss = jnp.asarray(loss)
        if loss.ndim != 0:
            raise _LossContractError("loss_fn must return a scalar")
        return loss.real, (loss.imag, terms) if record_terms else loss.imag

    def real_loss(vector, data):
        return loss_with_imag(vector, data)[0]

    grad_fn = jax.grad(real_loss)

    def hessp(vector, direction, data):
        return jax.jvp(lambda x: grad_fn(x, data), (vector,), (direction,))[1]

    return (
        unpack,
        jax.jit(loss_with_imag),
        jax.jit(jax.value_and_grad(loss_with_imag, has_aux=True)),
        jax.jit(jax.hessian(real_loss)),
        jax.jit(hessp),
    )


_cached_jax_host_evaluators = lru_cache(maxsize=8)(_jax_host_evaluators)


class _JaxHostProblem:
    """Pack real coordinates on the host; differentiate on the JAX device.

    Complex parameters use separate real/imaginary coordinates, so JAX's
    complex-gradient convention cannot reverse the imaginary update. Only
    the flat iterate, scalar value and derivatives cross the host boundary.
    """

    def __init__(self, items, loss_fn):
        jax, jnp = _require_jax()
        self.jax = jax
        reference = next(value for _, value in items if _is_jax_array(value))
        self.device = reference.device
        self.params = {}
        self.specs = []
        parts = []
        for name, value in items:
            if torch is not None and isinstance(value, torch.Tensor):
                raise TypeError("SciPy/NLopt parameters cannot mix Torch and JAX arrays")
            array = jax.device_put(jnp.asarray(value), self.device)
            if _is_jax_array(value) and value.device != self.device:
                raise ValueError("JAX SciPy/NLopt parameters must be on one device")
            if not jnp.issubdtype(array.dtype, jnp.inexact):
                array = array.astype(jnp.float64 if jax.config.x64_enabled else jnp.float32)
            self.params[name] = array
            is_complex = jnp.issubdtype(array.dtype, jnp.complexfloating)
            self.specs.append((name, array.shape, array.size, array.dtype, is_complex))
            host = np.asarray(jax.device_get(array)).reshape(-1)
            parts.append(host.real.astype(np.float64))
            if is_complex:
                parts.append(host.imag.astype(np.float64))
        self.x0 = np.concatenate(parts) if parts else np.empty(0, dtype=np.float64)

        self.data = loss_fn.data if isinstance(loss_fn, _LossWithData) else ()
        self.record_terms = isinstance(loss_fn, _LossWithData) and loss_fn.iteration_callback is not None
        self.iteration_terms = None
        if isinstance(loss_fn, _LossWithData):
            key = loss_fn.function, tuple(self.specs), self.record_terms
            cache = loss_fn.jax_evaluators
            if cache is None:
                evaluators = _cached_jax_host_evaluators(*key)
            else:
                if key not in cache:
                    cache[key] = _jax_host_evaluators(*key)
                evaluators = cache[key]
        else:
            evaluators = _jax_host_evaluators(loss_fn, self.specs)
        self.unpack, self.evaluate_value, self.evaluate, self.evaluate_hessian, self.evaluate_hessp = evaluators

    def _vector(self, vector):
        # SciPy/NLopt supply float64 CPU vectors even for float32 parameters.
        return self.jax.device_put(np.asarray(vector), self.device)

    def value_and_grad(self, vector):
        (loss, aux), grad = self.jax.device_get(self.evaluate(self._vector(vector), self.data))
        if self.record_terms:
            imag, terms = aux
            self.iteration_terms = tuple(map(float, terms))
        else:
            imag = aux
        _validate_loss_imaginary(imag)
        return float(loss), np.asarray(grad, dtype=np.float64)

    def value(self, vector):
        loss, aux = self.jax.device_get(self.evaluate_value(self._vector(vector), self.data))
        _validate_loss_imaginary(aux[0] if self.record_terms else aux)
        return float(loss)

    def assign(self, vector):
        self.current_vector = np.array(vector, dtype=np.float64, copy=True)
        self.params.update(self.unpack(self._vector(vector)))

    def loss_value(self):
        return self.value_and_grad(self.current_vector)[0]

    def hessian(self, vector):
        return np.asarray(self.jax.device_get(self.evaluate_hessian(self._vector(vector), self.data)))

    def hessp(self, vector, direction):
        return np.asarray(self.jax.device_get(
            self.evaluate_hessp(self._vector(vector), self._vector(direction), self.data)
        ))


def _host_problem(items, loss_fn):
    if any(_is_jax_array(value) for _, value in items):
        return _JaxHostProblem(items, loss_fn)
    return _TorchHostProblem(items, loss_fn)


def _run_scipy_lbfgs(
    items: list[tuple[str, Any]],
    loss_fn: Callable[[dict[str, Any]], Any],
    *,
    solver_options: dict[str, Any],
    n_steps: int,
    log_every: int,
    progress: bool,
    opt_desc: str | None,
    progress_callback: Callable[[int, float], None] | None,
):
    try:
        from scipy import optimize as sp_opt  # pylint: disable=import-outside-toplevel
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "solver='scipy' requires SciPy. Install with: pip install scipy"
        ) from exc

    problem = _host_problem(items, loss_fn)
    params_run = problem.params
    x0 = problem.x0
    if x0.size == 0:
        return params_run, [], float("nan"), float("nan"), "empty_params", 0

    options = dict(solver_options)
    controls = _pop_common_controls(
        options,
        default_steps=n_steps,
        default_bad_max=20,
        default_penalty=1e20,
    )
    bounds = options.pop("bounds", None)
    lower = options.pop("lower_bounds", None)
    upper = options.pop("upper_bounds", None)
    method_name = options.pop("method", None)
    algorithm_name = options.pop("algorithm", options.pop("optimizer", None))
    raw_name = algorithm_name or method_name or "L-BFGS-B"
    method = _normalize_scipy_method(raw_name, key="algorithm")
    iteration_callback = loss_fn.iteration_callback if isinstance(loss_fn, _LossWithData) else None
    if iteration_callback is not None and (method != "trust-krylov" or not isinstance(problem, _JaxHostProblem)):
        raise ValueError("Iteration loss terms require JAX parameters and SciPy trust-krylov.")
    # Determine whether second-order information is needed for this method.
    _needs_hess = method in _SCIPY_HESS_METHODS    # full n×n Hessian (trust-exact)
    _needs_hessp = method in _SCIPY_HESSP_METHODS  # Hessian-vector product (trust-krylov, Newton-CG)
    max_hessian_products = options.pop("max_hessian_products", None)
    if max_hessian_products is not None:
        max_hessian_products = normalize_integer(max_hessian_products, name="max_hessian_products")
        if max_hessian_products < 1 or not _needs_hessp:
            raise ValueError("max_hessian_products requires a positive budget and a Hessian-product solver.")
    if _needs_hess and x0.size > 100:
        warnings.warn(
            f"scipy method {method!r} requires a full {x0.size}×{x0.size} Hessian matrix "
            f"({x0.size} backward passes per step). Consider 'trust-krylov' or "
            "'Newton-CG' with a Hessian-vector product instead.",
            stacklevel=3,
        )
    grad_clip_norm = options.pop("grad_clip_norm", options.pop("clip_grad_norm", None))
    if grad_clip_norm is not None and float(grad_clip_norm) <= 0.0:
        raise ValueError("grad_clip_norm must be > 0 when set")

    explicit_ftol = "ftol" in options or "ftol_rel" in options
    if "ftol" in options:
        ftol = _as_nonnegative_float(options.pop("ftol"), key="ftol")
    else:
        ftol = _as_nonnegative_float(options.pop("ftol_rel", 1e-9), key="ftol_rel")
    trust_ftol = explicit_ftol and ftol > 0 and method in {"trust-ncg", "trust-krylov", "trust-exact"}

    if "gtol" in options:
        gtol = _as_nonnegative_float(options.pop("gtol"), key="gtol")
    else:
        gtol = _as_nonnegative_float(options.pop("xtol_rel", 1e-9), key="xtol_rel")

    # SciPy line-search control alias for L-BFGS-B.
    if "line_search_max_steps" in options:
        options["maxls"] = int(options.pop("line_search_max_steps"))
    if "maxls" in options and int(options["maxls"]) <= 0:
        raise ValueError("maxls must be >= 1")

    # TNC exposes a function-call limit, not maxiter.
    if method == "TNC":
        options.setdefault("maxfun", controls["max_steps"])
    else:
        options["maxiter"] = controls["max_steps"]
    # SciPy's unconstrained trust methods apply ftol through our callback.
    if method in {"L-BFGS-B", "TNC", "SLSQP"}:
        options.setdefault("ftol", ftol)
    # Newton-CG converges on relative step size (xtol); all others use gradient norm (gtol).
    if method == "Newton-CG":
        options.setdefault("xtol", gtol)
    elif method != "SLSQP":
        options.setdefault("gtol", gtol)
    if method == "L-BFGS-B":
        options.setdefault("maxls", 40)

    # ``ftol_rel`` and ``xtol_rel`` are Pepsy/NLopt-style aliases. They were
    # consumed above and translated to SciPy's method-specific controls. Keep
    # this final boundary guard so a future option-normalization branch cannot
    # accidentally hand the aliases to ``scipy.optimize.minimize`` (which
    # emits an OptimizeWarning instead of ignoring them quietly).
    options.pop("ftol_rel", None)
    options.pop("xtol_rel", None)

    if bounds is None and (lower is not None or upper is not None):
        n_vars = int(x0.size)
        lower_arr = _as_numpy_vector(-np.inf if lower is None else lower, n_vars, key="lower_bounds")
        upper_arr = _as_numpy_vector(np.inf if upper is None else upper, n_vars, key="upper_bounds")
        bounds = list(zip(lower_arr, upper_arr))

    if bounds is not None and method not in _SCIPY_BOUNDS_METHODS:
        warnings.warn(
            f"scipy method {method!r} does not support bounds; ignoring.",
            stacklevel=2,
        )
        bounds = None

    # angle_wrap: set bounds to [-π, π] if method supports bounds and none were given.
    if controls["angle_wrap"] and bounds is None and method in _SCIPY_BOUNDS_METHODS:
        n_vars = int(x0.size)
        bounds = [(-np.pi, np.pi)] * n_vars

    history: list[float] = []
    step_counter = {"value": 0}
    state = {
        "last_loss": None,
        "last_gnorm": float("nan"),
        "best_loss": float("inf"),
        "best_x": None,
        "last_improve_step": 0,
        "bad_consecutive": 0,
        "convergence_reason": "maxiter",
        "last_step_evals": 0,
    }
    pbar = None
    if progress:
        # Avoid duplicating the algorithm name when the caller already
        # included it in opt_desc (e.g. desc="depth_v=5 LD_VAR2").
        if opt_desc and method.lower() in opt_desc.lower():
            _pbar_desc = opt_desc
        else:
            _pbar_desc = f"{opt_desc}[{method}]" if opt_desc else method
        pbar = tqdm(
            total=controls["max_steps"],
            desc=_pbar_desc,
            leave=False,
            colour="CYAN",
            dynamic_ncols=True,
        )

    eval_counter = {"value": 0}
    accepted_x = x0
    accepted_loss = None
    accepted_terms = None
    trial_terms = None

    def objective(x):
        nonlocal accepted_loss, accepted_terms, trial_terms
        eval_counter["value"] += 1
        loss_value = float("nan")
        try:
            loss_value, grad_value = problem.value_and_grad(x)
            if not np.isfinite(loss_value) or not np.isfinite(grad_value).all():
                raise FloatingPointError("non-finite objective or gradient")
        except _LossContractError:
            raise
        except (FloatingPointError, RuntimeError, ValueError) as exc:
            state["last_error"] = str(exc)
            state["last_bad_x"] = np.array(x, copy=True)
            state["last_bad_loss"] = loss_value
            state["bad_consecutive"] += 1
            loss_value = controls["penalty_on_bad"]
            grad_value = np.zeros_like(np.asarray(x, dtype=np.float64))
        else:
            if trust_ftol and eval_counter["value"] == 1:
                accepted_loss = loss_value
            if iteration_callback is not None:
                trial_terms = problem.iteration_terms
                if eval_counter["value"] == 1:
                    accepted_terms = trial_terms
            state["bad_consecutive"] = 0
            state["last_gnorm"] = float(np.linalg.norm(grad_value))
            if grad_clip_norm is not None:
                grad_norm = float(np.linalg.norm(grad_value))
                clip = float(grad_clip_norm)
                if grad_norm > clip:
                    grad_value = grad_value * (clip / (grad_norm + 1e-12))
            if (
                _accept_as_best(loss_value, controls)
                and (loss_value + controls["min_improve"] < state["best_loss"])
            ):
                state["best_loss"] = loss_value
                state["best_x"] = np.array(x, dtype=np.float64, copy=True)
                state["last_improve_step"] = step_counter["value"] + 1
        state["last_loss"] = float(loss_value)
        # Update progress bar on every function evaluation (not just callback)
        if pbar is not None:
            ev_this = eval_counter["value"] - state["last_step_evals"]
            pbar.set_postfix(_format_pbar_postfix(
                step=step_counter["value"] + 1,
                evals=eval_counter["value"],
                ev_per_step=ev_this,
                gnorm=state["last_gnorm"],
                loss=loss_value,
                best=state["best_loss"],
            ))
        return loss_value, grad_value

    def callback(_xk, intermediate_result=None):
        step_counter["value"] += 1
        step_num = step_counter["value"]
        loss_value = (intermediate_result.fun if intermediate_result is not None
                      else state["last_loss"])
        if loss_value is None:
            loss_value, _grad = problem.value_and_grad(_xk)
        history.append(float(loss_value))
        if pbar is not None:
            pbar.update(1)
            ev_this = eval_counter["value"] - state["last_step_evals"]
            state["last_step_evals"] = eval_counter["value"]
            pbar.set_postfix(_format_pbar_postfix(
                step=step_num,
                evals=eval_counter["value"],
                ev_per_step=ev_this,
                gnorm=state["last_gnorm"],
                loss=loss_value,
                best=state["best_loss"],
            ))
        if progress_callback is not None and (
            (step_num % log_every == 0) or (step_num == controls["max_steps"])
        ):
            progress_callback(step_num, float(loss_value))
        if (state["bad_consecutive"] >= controls["bad_max"]) and (step_num >= controls["min_steps"]):
            state["convergence_reason"] = "bad_max"
            raise StopIteration
        if controls["patience"] is not None and step_num >= controls["min_steps"]:
            if (step_num - state["last_improve_step"]) >= controls["patience"]:
                state["convergence_reason"] = "patience"
                raise StopIteration

    def trust_callback(intermediate_result):
        nonlocal accepted_x, accepted_loss, accepted_terms
        x, loss = intermediate_result.x, float(intermediate_result.fun)
        changed = not np.array_equal(x, accepted_x)
        if iteration_callback is not None:
            # Trust-Krylov evaluates one proposed point and reports the retained
            # iterate, which can still be the preceding point after rejection.
            if changed:
                accepted_terms = trial_terms
            if accepted_terms is not None:
                iteration_callback(step_counter["value"] + 1, accepted_terms)
        callback(x, intermediate_result)
        if not changed:
            return
        previous = accepted_loss
        accepted_x, accepted_loss = x.copy(), loss
        if trust_ftol and previous is not None and step_counter["value"] >= controls["min_steps"]:
            if 0 <= previous - loss <= ftol * max(1.0, abs(previous), abs(loss)):
                state["convergence_reason"] = "ftol"
                raise StopIteration

    hess_fn = None
    hessp_fn = None
    if _needs_hess:
        hess_fn = problem.hessian
    elif _needs_hessp:
        hessp_fn = problem.hessp
        if max_hessian_products is not None:
            products = 0

            def hessp_fn(x, direction):
                nonlocal products
                if products >= max_hessian_products:
                    state["convergence_reason"] = "hessian_product_budget"
                    raise StopIteration
                products += 1
                return problem.hessp(x, direction)

    result = None
    try:
        result = sp_opt.minimize(
            objective,
            x0,
            jac=True,
            method=method,
            bounds=bounds,
            hess=hess_fn,
            hessp=hessp_fn,
            options=options,
            callback=trust_callback if trust_ftol or iteration_callback is not None else callback,
        )
    except StopIteration:
        pass
    # Preserve Pepsy's callback stops; otherwise report SciPy's actual cause
    # (convergence, a resource limit, or failure) rather than the initial label.
    if result is not None and state["convergence_reason"] == "maxiter":
        state["convergence_reason"] = str(result.message)
        if state["bad_consecutive"] and np.array_equal(result.x, state["last_bad_x"]):
            state["convergence_reason"] = "invalid_objective"
            warnings.warn(
                f"SciPy stopped at an invalid objective or gradient: {state['last_error']}",
                RuntimeWarning, stacklevel=3,
            )
    if pbar is not None:
        pbar.close()
    if controls["restore_best"] and state["best_x"] is not None:
        best_x = state["best_x"]
    elif result is not None:
        best_x = np.asarray(result.x, dtype=np.float64)
    elif state["best_x"] is not None:
        best_x = state["best_x"]
    else:
        best_x = np.asarray(x0, dtype=np.float64)
    problem.assign(best_x)

    best_loss = state["best_loss"]
    if state["best_x"] is not None and (controls["restore_best"] or result is None):
        final_loss = best_loss
    elif result is not None and state["bad_consecutive"] and np.array_equal(result.x, state["last_bad_x"]):
        final_loss = state["last_bad_loss"]
    else:
        final_loss = float(result.fun) if result is not None else state["last_loss"]
    if not history:
        history.append(final_loss)
    return params_run, history, best_loss, final_loss, state["convergence_reason"], eval_counter["value"]


def _run_nlopt_lbfgs(
    items: list[tuple[str, Any]],
    loss_fn: Callable[[dict[str, Any]], Any],
    *,
    solver_options: dict[str, Any],
    n_steps: int,
    log_every: int,
    progress: bool,
    opt_desc: str | None,
    progress_callback: Callable[[int, float], None] | None,
):
    try:
        import nlopt  # pylint: disable=import-outside-toplevel
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "solver='nlopt' requires NLopt. Install with: pip install nlopt"
        ) from exc

    problem = _host_problem(items, loss_fn)
    params_run = problem.params
    x0 = problem.x0
    if x0.size == 0:
        return params_run, [], float("nan"), float("nan"), "empty_params", 0

    options = dict(solver_options)
    if "algorithm" in options:
        algorithm_name = options.pop("algorithm")
    else:
        algorithm_name = options.pop("optimizer", "LD_LBFGS")
    method_name = options.pop("method", None)
    # method is an alias for algorithm in the nlopt backend; merge into algorithm_name.
    if method_name is not None and algorithm_name == "LD_LBFGS":
        algorithm_name = method_name

    # nlopt's historical default is to assume the objective is nonnegative
    # (e.g. infidelity / squared error); keep that default here so existing
    # callers see no behaviour change. Lifted into common controls so the
    # same flag works for torch / scipy / jax backends too.
    options.setdefault("assume_nonnegative", True)
    controls = _pop_common_controls(
        options,
        default_steps=n_steps,
        default_bad_max=20,
        default_penalty=1e20,
    )
    maxeval = controls["max_steps"]
    assume_nonnegative = controls["assume_nonnegative"]
    best_neg_tol = controls["best_neg_tol"]
    ftol_rel = _as_nonnegative_float(options.pop("ftol_rel", options.pop("ftol", 1e-9)), key="ftol_rel")
    xtol_rel = _as_nonnegative_float(options.pop("xtol_rel", options.pop("gtol", 1e-9)), key="xtol_rel")
    # ftol_abs default of 1e-9 prevents the common `runtime_error` (nlopt
    # line-search failure) that occurs when the loss is already tiny and the
    # gradient is near zero.  ftol_rel only fires after a completed iteration;
    # ftol_abs fires before the line search starts, allowing a clean stop.
    ftol_abs = _as_nonnegative_float(options.pop("ftol_abs", 1e-9), key="ftol_abs")
    gradient_tol = options.pop("gradient_tol", None)
    if gradient_tol is not None:
        gradient_tol = _as_nonnegative_float(gradient_tol, key="gradient_tol")
    lower = options.pop("lower_bounds", None)
    upper = options.pop("upper_bounds", None)
    max_step = options.pop("max_step", None)
    grad_clip_norm = options.pop("grad_clip_norm", None)
    ema_alpha = options.pop("ema_alpha", None)

    if ema_alpha is not None and not 0.0 < float(ema_alpha) <= 1.0:
        raise ValueError("ema_alpha must be in (0, 1] when set")
    if max_step is not None:
        raise ValueError("NLopt does not support max_step; use a solver with explicit update clipping")
    if grad_clip_norm is not None and float(grad_clip_norm) <= 0.0:
        raise ValueError("grad_clip_norm must be > 0 when set")

    opt_map = {
        # L-BFGS aliases (scipy-style and native)
        "L_BFGS_B": "LD_LBFGS",
        "L_BFGS": "LD_LBFGS",
        "LBFGS": "LD_LBFGS",
        "LD_LBFGS": "LD_LBFGS",
        # Truncated Newton variants
        "TNEWTON": "LD_TNEWTON",
        "LD_TNEWTON": "LD_TNEWTON",
        "TNEWTON_RESTART": "LD_TNEWTON_RESTART",
        "LD_TNEWTON_RESTART": "LD_TNEWTON_RESTART",
        "TNEWTON_PRECOND": "LD_TNEWTON_PRECOND",
        "LD_TNEWTON_PRECOND": "LD_TNEWTON_PRECOND",
        "TNEWTON_PRECOND_RESTART": "LD_TNEWTON_PRECOND_RESTART",
        "LD_TNEWTON_PRECOND_RESTART": "LD_TNEWTON_PRECOND_RESTART",
        # Other gradient-based methods
        "LD_VAR1": "LD_VAR1",
        "VAR1": "LD_VAR1",
        "LD_VAR2": "LD_VAR2",
        "VAR2": "LD_VAR2",
        "MMA": "LD_MMA",
        "LD_MMA": "LD_MMA",
        "CCSAQ": "LD_CCSAQ",
        "LD_CCSAQ": "LD_CCSAQ",
        "SLSQP": "LD_SLSQP",
        "LD_SLSQP": "LD_SLSQP",
        # Derivative-free (LN_*) — gradients are still computed by the
        # torch loss but ignored by nlopt; kept for convenience.
        "COBYLA": "LN_COBYLA",
        "LN_COBYLA": "LN_COBYLA",
    }
    if isinstance(algorithm_name, str):
        normalized = algorithm_name.strip().upper().replace("-", "_")
        normalized = opt_map.get(normalized, normalized)
        if not hasattr(nlopt, normalized):
            raise ValueError(f"Unknown NLopt algorithm: {algorithm_name!r}")
        algorithm = getattr(nlopt, normalized)
    else:
        algorithm = algorithm_name

    opt = nlopt.opt(algorithm, int(x0.size))
    opt.set_maxeval(maxeval)
    opt.set_ftol_rel(ftol_rel)
    opt.set_ftol_abs(ftol_abs)
    opt.set_xtol_rel(xtol_rel)

    if lower is not None:
        opt.set_lower_bounds(_as_numpy_vector(lower, int(x0.size), key="lower_bounds"))
    if upper is not None:
        opt.set_upper_bounds(_as_numpy_vector(upper, int(x0.size), key="upper_bounds"))

    # angle_wrap: set bounds to [-π, π] if no explicit bounds were given.
    if controls["angle_wrap"] and lower is None and upper is None:
        opt.set_lower_bounds(np.full(int(x0.size), -np.pi))
        opt.set_upper_bounds(np.full(int(x0.size), np.pi))

    # NLopt raises `invalid_argument` if x0 is outside [lower, upper] by even
    # one ulp. This easily happens after a torch-side cast (e.g. float32) of a
    # value that the caller already clipped against float64 bounds: round-trip
    # through float32 + back to float64 in `_flatten_params_real_numpy` can
    # nudge the value just past the bound. Snap x0 into the actually-set
    # bounds before handing it to nlopt.
    _lo = np.asarray(opt.get_lower_bounds(), dtype=np.float64)
    _hi = np.asarray(opt.get_upper_bounds(), dtype=np.float64)
    if _lo.size == x0.size and _hi.size == x0.size:
        x0 = np.clip(x0, _lo, _hi)

    setters = {
        "stopval": opt.set_stopval,
        "ftol_abs": opt.set_ftol_abs,
        "xtol_abs": lambda val: opt.set_xtol_abs(_as_numpy_vector(val, int(x0.size), key="xtol_abs")),
    }
    unknown = set(options) - set(setters)
    if unknown:
        keys = ", ".join(sorted(unknown))
        raise ValueError(f"Unsupported nlopt solver_options keys: {keys}")
    for key, value in options.items():
        setters[key](value)

    history: list[float] = []
    eval_state = {
        "best_true": float("inf"),
        "best_x_true": None,
        "best_sel": float("inf"),
        "best_x_sel": None,
        "ema": None,
        "last_gnorm": float("nan"),
        "last_improve_eval": 0,
        "evals": 0,
        "bad_consecutive": 0,
        "valid_evals": 0,
        "stopped_reason": "maxeval",
        "gradient_stop_x": None,
        "step": 0,
    }
    pbar = None
    # pbar shows n_steps displayed units; each unit covers maxeval/n_steps evaluations
    pbar_step_size = max(1, maxeval // max(1, n_steps))
    if progress:
        _nlopt_alg_name = algorithm_name if isinstance(algorithm_name, str) else f"nlopt({int(algorithm)})"
        if opt_desc and (
            (isinstance(_nlopt_alg_name, str) and _nlopt_alg_name.lower() in opt_desc.lower())
        ):
            _pbar_desc = opt_desc
        else:
            _pbar_desc = f"{opt_desc}[{_nlopt_alg_name}]" if opt_desc else _nlopt_alg_name
        pbar = tqdm(total=n_steps, desc=_pbar_desc, leave=False, colour="CYAN", dynamic_ncols=True)

    def _pbar_advance(evals):
        """Advance pbar proportionally: n_steps units over maxeval total evaluations."""
        if pbar is None:
            return 0
        new_pos = min(n_steps, evals // pbar_step_size)
        advance = new_pos - pbar.n
        if advance > 0:
            pbar.update(advance)
        return advance

    def objective(x, grad):
        eval_state["evals"] += 1
        x_vec = np.asarray(x, dtype=np.float64)

        if not np.isfinite(x_vec).all():
            if grad.size > 0:
                grad[:] = 0.0
            history.append(controls["penalty_on_bad"])
            eval_state["stopped_reason"] = "nan_x"
            opt.force_stop()
            if pbar is not None:
                advanced = _pbar_advance(eval_state["evals"])
                if advanced > 0:
                    eval_state["step"] += advanced
                pbar.set_postfix(_format_pbar_postfix(
                    step=eval_state["step"], evals=eval_state["evals"], ev_per_step=None,
                    gnorm="nan", loss="nan", best=eval_state["best_true"],
                ))
            return controls["penalty_on_bad"]

        try:
            loss_value, grad_value = problem.value_and_grad(x_vec)
            if not np.isfinite(loss_value) or not np.isfinite(grad_value).all():
                raise FloatingPointError("non-finite objective or gradient")
        except _LossContractError:
            raise
        except (FloatingPointError, RuntimeError, ValueError):
            eval_state["bad_consecutive"] += 1
            loss_value = controls["penalty_on_bad"]
            if grad.size > 0:
                grad[:] = 0.0
            if (
                eval_state["bad_consecutive"] >= controls["bad_max"]
                and eval_state["evals"] >= controls["min_steps"]
            ):
                eval_state["stopped_reason"] = "bad_max"
                opt.force_stop()
        else:
            eval_state["valid_evals"] += 1
            eval_state["bad_consecutive"] = 0
            grad_norm = float(np.linalg.norm(grad_value))
            gradient_max = (
                float(np.max(np.abs(grad_value), initial=0.))
                if gradient_tol is not None else float("inf")
            )
            eval_state["last_gnorm"] = grad_norm
            if grad_clip_norm is not None:
                clip = float(grad_clip_norm)
                if grad_norm > clip:
                    grad_value = grad_value * (clip / (grad_norm + 1e-12))
            if grad.size > 0:
                grad[:] = grad_value

            if (not assume_nonnegative) or (loss_value >= -best_neg_tol):
                if loss_value < eval_state["best_true"]:
                    eval_state["best_true"] = loss_value
                    eval_state["best_x_true"] = np.array(x_vec, dtype=np.float64, copy=True)

            if ema_alpha is not None or controls["patience"] is not None:
                selection_value = loss_value
                if ema_alpha is not None:
                    alpha = float(ema_alpha)
                    if eval_state["ema"] is None:
                        eval_state["ema"] = selection_value
                    else:
                        eval_state["ema"] = (1.0 - alpha) * float(eval_state["ema"]) + alpha * selection_value
                    selection_value = float(eval_state["ema"])

                if selection_value + controls["min_improve"] < eval_state["best_sel"]:
                    eval_state["best_sel"] = selection_value
                    eval_state["best_x_sel"] = np.array(x_vec, dtype=np.float64, copy=True)
                    eval_state["last_improve_eval"] = eval_state["evals"]

                if controls["patience"] is not None and eval_state["evals"] >= controls["min_steps"]:
                    if (eval_state["evals"] - eval_state["last_improve_eval"]) >= controls["patience"]:
                        eval_state["stopped_reason"] = "patience"
                        opt.force_stop()

        history.append(float(loss_value))
        step_num = len(history)
        if pbar is not None:
            advanced = _pbar_advance(eval_state["evals"])
            if advanced > 0:
                eval_state["step"] += advanced
            # NLopt exposes objective calls, including line-search trials,
            # rather than accepted iteration counts.
            pbar.set_postfix(_format_pbar_postfix(
                step=eval_state["step"] if eval_state["step"] > 0 else 1,
                evals=eval_state["evals"],
                ev_per_step=None,
                gnorm=eval_state.get("last_gnorm", float("nan")),
                loss=loss_value,
                best=eval_state["best_true"],
            ))
        if progress_callback is not None and ((step_num % log_every == 0) or (step_num == maxeval)):
            progress_callback(step_num, float(loss_value))
        # NLopt's xtol/gtol alias measures parameter steps. This separate,
        # opt-in criterion checks the unmodified derivative of a valid trial.
        if (gradient_tol is not None and eval_state["bad_consecutive"] == 0
                and eval_state["evals"] >= controls["min_steps"]
                and gradient_max <= gradient_tol):
            eval_state["stopped_reason"] = "gradient_tol"
            # ForcedStop prevents optimize() from returning its final point.
            # Preserve this trial for callers that disable best restoration.
            eval_state["gradient_stop_x"] = np.array(x_vec, copy=True)
            opt.force_stop()
        return float(loss_value)

    opt.set_min_objective(objective)
    x_opt = None
    try:
        x_opt = opt.optimize(x0)
    except BaseException as exc:  # pylint: disable=broad-except
        # NLopt raises a SWIG-generated `nlopt.nlopt.runtime_error` (not a
        # Python RuntimeError subclass) when its internal line-search fails.
        # Recover parameters according to restore_best after numerical failures.
        # Re-raise KeyboardInterrupt / SystemExit so users can still abort.
        if isinstance(exc, (KeyboardInterrupt, SystemExit, _LossContractError)):
            if pbar is not None:
                pbar.close()
            raise
        if eval_state["stopped_reason"] == "maxeval":
            eval_state["stopped_reason"] = f"nlopt_error:{type(exc).__name__}"
        if not (eval_state["stopped_reason"] == "gradient_tol"
                and isinstance(exc, nlopt.ForcedStop)):
            warnings.warn(
                f"NLopt terminated with {type(exc).__name__}: {exc}. "
                f"Recovering parameters after {eval_state['evals']} evaluations.",
                RuntimeWarning,
                stacklevel=2,
            )
    finally:
        if pbar is not None:
            pbar.close()

    if x_opt is not None:
        eval_state["stopped_reason"] = _nlopt_stop_reason(opt.last_optimize_result())
    if controls["restore_best"] and eval_state["best_x_true"] is not None and np.isfinite(eval_state["best_true"]):
        best_x = eval_state["best_x_true"]
    elif controls["restore_best"] and eval_state["best_x_sel"] is not None:
        best_x = eval_state["best_x_sel"]
    elif eval_state["gradient_stop_x"] is not None:
        best_x = eval_state["gradient_stop_x"]
    elif x_opt is not None:
        best_x = np.asarray(x_opt, dtype=np.float64)
    else:
        best_x = np.asarray(x0, dtype=np.float64)
    problem.assign(best_x)

    best_loss = eval_state["best_true"]
    convergence_reason = eval_state["stopped_reason"]
    if controls["restore_best"] and eval_state["best_x_true"] is not None:
        final_loss = best_loss
    else:
        eval_state["evals"] += 1
        try:
            final_loss = problem.loss_value()
        except _LossContractError:
            raise
        except (RuntimeError, ValueError, FloatingPointError):
            final_loss = float("nan")
    if not eval_state["valid_evals"]:
        convergence_reason = "invalid_objective"
        warnings.warn("NLopt encountered only invalid objective/gradient evaluations",
                      RuntimeWarning, stacklevel=3)
    if not history:
        history.append(final_loss)
    return params_run, history, best_loss, final_loss, convergence_reason, eval_state["evals"]


def _run_fd_adam(
    items: list[tuple[str, torch.Tensor]],
    loss_fn: Callable[[dict[str, torch.Tensor]], torch.Tensor],
    *,
    lr: float,
    solver_options: dict[str, Any],
    n_steps: int,
    log_every: int,
    progress: bool,
    opt_desc: str | None,
    progress_callback: Callable[[int, float], None] | None,
):
    """Delegate finite-difference Adam backend to :mod:`pepsy.solvers.finite_difference`."""
    fd_solver_module = _get_fd_solver_module()
    return fd_solver_module._run_fd_adam(
        items,
        loss_fn,
        lr=lr,
        solver_options=solver_options,
        n_steps=n_steps,
        log_every=log_every,
        progress=progress,
        opt_desc=opt_desc,
        progress_callback=progress_callback,
    )


def _run_fd_scipy(
    items: list[tuple[str, torch.Tensor]],
    loss_fn: Callable[[dict[str, torch.Tensor]], torch.Tensor],
    *,
    solver_options: dict[str, Any],
    n_steps: int,
    log_every: int,
    progress: bool,
    opt_desc: str | None,
    progress_callback: Callable[[int, float], None] | None,
):
    """Delegate finite-difference SciPy backend to :mod:`pepsy.solvers.finite_difference`."""
    fd_solver_module = _get_fd_solver_module()
    return fd_solver_module._run_fd_scipy(
        items,
        loss_fn,
        solver_options=solver_options,
        n_steps=n_steps,
        log_every=log_every,
        progress=progress,
        opt_desc=opt_desc,
        progress_callback=progress_callback,
    )


def _run_fd_nlopt(
    items: list[tuple[str, torch.Tensor]],
    loss_fn: Callable[[dict[str, torch.Tensor]], torch.Tensor],
    *,
    solver_options: dict[str, Any],
    n_steps: int,
    log_every: int,
    progress: bool,
    opt_desc: str | None,
    progress_callback: Callable[[int, float], None] | None,
):
    """Delegate finite-difference NLopt backend to :mod:`pepsy.solvers.finite_difference`."""
    fd_solver_module = _get_fd_solver_module()
    return fd_solver_module._run_fd_nlopt(
        items,
        loss_fn,
        solver_options=solver_options,
        n_steps=n_steps,
        log_every=log_every,
        progress=progress,
        opt_desc=opt_desc,
        progress_callback=progress_callback,
    )


def _run_jax_solver(
    params_init: Mapping[str, Any],
    loss_fn: Callable[[dict[str, Any]], Any],
    *,
    solver_name: str,
    lr: float,
    solver_options: dict[str, Any],
    n_steps: int,
    log_every: int,
    progress: bool,
    opt_desc: str | None,
    progress_callback: Callable[[int, float], None] | None,
):
    """Run an optax-based optimizer over JAX arrays.

    ``loss_fn`` must accept a ``dict[str, jax.Array]`` and return a real
    scalar (or near-real complex) ``jax.Array``. The optimisation runs
    purely on the JAX device — no torch interop.
    """
    jax, jnp = _require_jax()
    optax = _require_optax()

    options = dict(solver_options)
    unsupported = [key for key in (
        "bounds", "lower_bounds", "upper_bounds", "max_step", "max_step_norm",
    ) if options.get(key) is not None]
    if options.get("angle_wrap", False):
        unsupported.append("angle_wrap")
    if unsupported:
        raise ValueError(
            "Native JAX solvers do not support " + ", ".join(unsupported)
            + "; choose a solver that implements the requested controls."
        )
    # Strip keys that belong to other backends.
    # NOTE: ``assume_nonnegative`` and ``best_neg_tol`` are common controls
    # (see ``_pop_common_controls``); they are popped below by that helper,
    # so do NOT strip them here.
    for key in (
        "maxeval",
        "method",
        "algorithm",
        "optimizer",
        "ftol",
        "ftol_rel",
        "ftol_abs",
        "gtol",
        "xtol_rel",
        "xtol_abs",
        "stopval",
        "bounds",
        "lower_bounds",
        "upper_bounds",
        "ema_alpha",
        "max_step",
        "max_step_norm",
    ):
        options.pop(key, None)

    default_scan_steps = 50 if solver_name == "jax-adam" else 1
    raw_scan_steps = options.pop("scan_steps", default_scan_steps)
    if isinstance(raw_scan_steps, (bool, np.bool_)):
        raise ValueError("scan_steps must be a positive integer")
    try:
        scan_steps = int(raw_scan_steps)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("scan_steps must be a positive integer") from exc
    if scan_steps < 1 or scan_steps != raw_scan_steps:
        raise ValueError("scan_steps must be a positive integer")

    controls = _pop_common_controls(
        options,
        default_steps=n_steps,
        default_bad_max=5,
        default_penalty=1e20,
    )
    grad_clip_norm = options.pop("clip_grad_norm", options.pop("grad_clip_norm", None))
    if grad_clip_norm is not None and float(grad_clip_norm) <= 0.0:
        raise ValueError("clip_grad_norm must be > 0 when set")

    optax_factories = {
        "jax-adam": optax.adam,
        "jax-adamw": optax.adamw,
        "jax-sgd": optax.sgd,
        "jax-rmsprop": optax.rmsprop,
    }
    factory = optax_factories[solver_name]
    base_optimizer = factory(lr, **options)
    if grad_clip_norm is not None:
        optimizer = optax.chain(
            optax.clip_by_global_norm(float(grad_clip_norm)),
            base_optimizer,
        )
    else:
        optimizer = base_optimizer

    # Convert initial params to JAX arrays. Keep the user's dtype where
    # possible; default everything to float64 if jax is configured for it.
    def _to_jax(value):
        return jnp.asarray(value)

    params = {name: _to_jax(value) for name, value in params_init.items()}
    if not params:
        return params, [], float("nan"), float("nan"), "empty_params", 0

    opt_state = optimizer.init(params)

    def _loss_with_imag(p):
        loss = jnp.asarray(loss_fn(p))
        if loss.ndim != 0:
            raise _LossContractError("loss_fn must return a scalar")
        return loss.real, loss.imag

    @jax.jit
    def _step(params, opt_state):
        (loss, imag), grads = jax.value_and_grad(_loss_with_imag, has_aux=True)(params)
        # JAX's real-loss complex derivative uses the conjugate convention
        # relative to the Euclidean descent direction expected by Optax.
        grads = jax.tree_util.tree_map(lambda g: ar.do("conj", g), grads)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        gnorm_sq = sum(jnp.vdot(g, g).real for g in jax.tree_util.tree_leaves(grads))
        return params, opt_state, loss, imag, jnp.sqrt(gnorm_sq)

    history: list[float] = []
    best_loss = float("inf")
    best_params = params
    convergence_reason = "maxiter"
    bad_consecutive = 0
    last_improve_step = 0
    if scan_steps > 1:
        # Keep optimizer state, best-state tracking, and early-stop decisions
        # on device for several updates. Returning scalar diagnostics once per
        # chunk avoids a host/device synchronization at every Adam step.
        step_shapes = jax.eval_shape(_step, params, opt_state)
        zero_loss = jnp.zeros((), dtype=step_shapes[2].dtype)
        zero_imag = jnp.zeros((), dtype=step_shapes[3].dtype)
        zero_gnorm = jnp.zeros((), dtype=step_shapes[4].dtype)

        @jax.jit
        def _scan_chunk(carry, total_steps):
            def scan_step(carry, _):
                scan_step_number, scan_stop = carry[-2:]

                def perform_step(state):
                    (current_params, current_opt_state, current_best_params,
                     current_best_loss, current_last_improve, current_bad,
                     current_step_number, _current_stop) = state
                    (updated_params, updated_opt_state, loss, imag,
                     grad_norm) = _step(current_params, current_opt_state)
                    step_number = current_step_number + jnp.asarray(1, dtype=jnp.int32)
                    imag_ok = jnp.isfinite(imag) & (jnp.abs(imag) <= 1e-10)
                    loss_ok = jnp.isfinite(loss)
                    grad_ok = jnp.isfinite(grad_norm)
                    valid = imag_ok & loss_ok & grad_ok
                    loss_bad = imag_ok & ~loss_ok
                    grad_bad = imag_ok & loss_ok & ~grad_ok
                    bad_count = jnp.where(loss_bad,
                                          current_bad + jnp.asarray(1, dtype=jnp.int32),
                                          jnp.where(valid, jnp.asarray(0, dtype=jnp.int32),
                                                    current_bad))

                    eligible = ((not controls["assume_nonnegative"])
                                | (loss >= -controls["best_neg_tol"]))
                    improve = valid & eligible & (
                        loss + controls["min_improve"] < current_best_loss
                    )
                    best_params_next = jax.tree_util.tree_map(
                        lambda old_best, evaluated: jnp.where(
                            improve, evaluated, old_best,
                        ),
                        current_best_params, current_params,
                    )
                    best_loss_next = jnp.where(improve, loss, current_best_loss)
                    last_improve_next = jnp.where(
                        improve, step_number, current_last_improve,
                    )
                    params_next = jax.tree_util.tree_map(
                        lambda new, old: jnp.where(valid, new, old),
                        updated_params, current_params,
                    )
                    opt_state_next = jax.tree_util.tree_map(
                        lambda new, old: jnp.where(valid, new, old),
                        updated_opt_state, current_opt_state,
                    )
                    bad_stop = (loss_bad & (bad_count >= controls["bad_max"])
                                & (step_number >= controls["min_steps"]))
                    patience_stop = jnp.asarray(False)
                    if controls["patience"] is not None:
                        patience_stop = (
                            valid & (step_number >= controls["min_steps"])
                            & ((step_number - last_improve_next) >= controls["patience"])
                        )
                    stop = jnp.where(
                        ~imag_ok, jnp.asarray(3, dtype=jnp.int32),
                        jnp.where(
                            grad_bad, jnp.asarray(4, dtype=jnp.int32),
                            jnp.where(
                                bad_stop, jnp.asarray(1, dtype=jnp.int32),
                                jnp.where(patience_stop, jnp.asarray(2, dtype=jnp.int32),
                                          jnp.asarray(0, dtype=jnp.int32)),
                            ),
                        ),
                    )
                    next_state = (
                        params_next, opt_state_next, best_params_next,
                        best_loss_next, last_improve_next, bad_count,
                        step_number, stop,
                    )
                    metrics = (jnp.asarray(True), loss, imag, grad_norm, stop)
                    return next_state, metrics

                def skip_step(state):
                    return state, (jnp.asarray(False), zero_loss, zero_imag,
                                   zero_gnorm, state[-1])

                active = ((scan_stop == 0) & (scan_step_number < total_steps))
                next_carry, metrics = jax.lax.cond(active, perform_step,
                                                    skip_step, carry)
                return next_carry, metrics

            return jax.lax.scan(scan_step, carry, None, length=scan_steps)

        scan_state = (
            params, opt_state, best_params, jnp.asarray(jnp.inf, dtype=step_shapes[2].dtype),
            jnp.asarray(0, dtype=jnp.int32), jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(0, dtype=jnp.int32), jnp.asarray(0, dtype=jnp.int32),
        )
        step_iter = _iter_steps(controls["max_steps"], progress=progress,
                                opt_desc=opt_desc)
        steps_completed = 0
        for _ in range((controls["max_steps"] + scan_steps - 1) // scan_steps):
            scan_state, metrics = _scan_chunk(
                scan_state, jnp.asarray(controls["max_steps"], dtype=jnp.int32),
            )
            active_steps, losses, imags, grad_norms, stop_codes = jax.device_get(metrics)
            completed_this_chunk = 0
            for active, loss, imag, grad_norm, stop_code in zip(
                    active_steps, losses, imags, grad_norms, stop_codes):
                if not active:
                    break
                completed_this_chunk += 1
                step_num = steps_completed + completed_this_chunk
                _validate_loss_imaginary(imag)
                loss_value = float(loss)
                grad_norm_value = float(grad_norm)
                if np.isfinite(loss_value):
                    if not np.isfinite(grad_norm_value):
                        raise FloatingPointError("loss_fn produced a non-finite gradient")
                    history.append(loss_value)
                    if (_accept_as_best(loss_value, controls)
                            and loss_value + controls["min_improve"] < best_loss):
                        best_loss = loss_value
                    bad_consecutive = 0
                    if progress_callback is not None and step_num % log_every == 0:
                        progress_callback(step_num, loss_value)
                else:
                    history.append(controls["penalty_on_bad"])
                    bad_consecutive += 1
                    if progress_callback is not None and step_num % log_every == 0:
                        progress_callback(step_num, controls["penalty_on_bad"])
                if int(stop_code) == 1:
                    convergence_reason = "bad_max"
                elif int(stop_code) == 2:
                    convergence_reason = "patience"
            steps_completed += completed_this_chunk
            if progress and completed_this_chunk:
                step_iter.update(completed_this_chunk)
                step_iter.set_postfix(_format_pbar_postfix(
                    step=steps_completed, evals=steps_completed, ev_per_step=1,
                    gnorm=grad_norms[completed_this_chunk - 1],
                    loss=(history[-1] if history else np.nan), best=best_loss,
                ))
            stop_code = int(jax.device_get(scan_state[-1]))
            if stop_code == 3:
                bad_imag = next(float(imag) for active, imag, code in
                                zip(active_steps, imags, stop_codes)
                                if active and int(code) == 3)
                _validate_loss_imaginary(bad_imag)
            if stop_code == 4:
                raise FloatingPointError("loss_fn produced a non-finite gradient")
            if stop_code != 0 or steps_completed >= controls["max_steps"]:
                break
        if progress:
            step_iter.close()
        (params, opt_state, best_params, device_best_loss, _, _,
         _, final_stop_code) = scan_state
        best_loss = float(jax.device_get(device_best_loss))
        if int(jax.device_get(final_stop_code)) == 1:
            convergence_reason = "bad_max"
        elif int(jax.device_get(final_stop_code)) == 2:
            convergence_reason = "patience"
    else:
        step_iter = _iter_steps(controls["max_steps"], progress=progress, opt_desc=opt_desc)

        for step in step_iter:
            evaluated_params = params
            updated_params, updated_opt_state, loss, imag, gnorm = _step(params, opt_state)
            _validate_loss_imaginary(imag)
            loss_value = float(loss)
            gnorm_value = float(gnorm)
            step_num = step + 1

            if not np.isfinite(loss_value):
                bad_consecutive += 1
                history.append(controls["penalty_on_bad"])
                if progress:
                    step_iter.set_postfix(_format_pbar_postfix(
                        step=step_num, evals=step_num, ev_per_step=1,
                        gnorm="nan", loss="nan", best=best_loss,
                    ))
                if progress_callback is not None and (step_num % log_every == 0):
                    progress_callback(step_num, controls["penalty_on_bad"])
                if (bad_consecutive >= controls["bad_max"]) and (step_num >= controls["min_steps"]):
                    convergence_reason = "bad_max"
                    break
                continue

            bad_consecutive = 0
            if not np.isfinite(gnorm_value):
                raise FloatingPointError("loss_fn produced a non-finite gradient")
            params, opt_state = updated_params, updated_opt_state
            history.append(loss_value)
            if (
                _accept_as_best(loss_value, controls)
                and (loss_value + controls["min_improve"] < best_loss)
            ):
                best_loss = loss_value
                # _step returns the loss at its input, before the Optax update.
                best_params = evaluated_params
                last_improve_step = step_num

            if progress:
                step_iter.set_postfix(_format_pbar_postfix(
                    step=step_num, evals=step_num, ev_per_step=1,
                    gnorm=gnorm_value, loss=loss_value, best=best_loss,
                ))
            if progress_callback is not None and (step_num % log_every == 0):
                progress_callback(step_num, loss_value)
            if controls["patience"] is not None and step_num >= controls["min_steps"]:
                if (step_num - last_improve_step) >= controls["patience"]:
                    convergence_reason = "patience"
                    break

    # The last update has not been evaluated by the next step. Score it once
    # so final_loss matches the returned state and a one-step solve can improve.
    n_evals = len(history) + 1
    try:
        final, imag = _loss_with_imag(params)
        _validate_loss_imaginary(imag)
        final_loss = float(final)
    except _LossContractError:
        raise
    except (FloatingPointError, RuntimeError, ValueError):
        final_loss = float("nan")
    if (np.isfinite(final_loss) and _accept_as_best(final_loss, controls)
            and final_loss + controls["min_improve"] < best_loss):
        best_loss, best_params = final_loss, params
    if controls["restore_best"] and np.isfinite(best_loss):
        params = best_params
        final_loss = best_loss

    if progress_callback is not None:
        progress_callback(max(1, len(history)), final_loss)

    if not history:
        history.append(final_loss if np.isfinite(final_loss) else controls["penalty_on_bad"])

    return dict(params), history, best_loss, final_loss, convergence_reason, n_evals


def _optimize_dispatch(
    params_init: Mapping[str, Any],
    loss_fn: Callable[[dict[str, Any]], Any],
    *,
    solver: str,
    solver_options: Mapping[str, Any] | None,
    n_steps: int,
    log_every: int,
    progress: bool,
    opt_desc: str | None,
    progress_callback: Callable[[int, float], None] | None,
):
    """Core backend dispatch used by :class:`GradientOptimizer`."""
    if n_steps <= 0:
        raise ValueError("n_steps must be >= 1")
    if log_every <= 0:
        raise ValueError("log_every must be >= 1")
    if solver_options is None:
        options = {}
    elif isinstance(solver_options, Mapping):
        options = dict(solver_options)
    else:
        raise TypeError("solver_options must be a mapping or None")
    lr = float(options.pop("lr", 1e-2))
    if not np.isfinite(lr) or lr <= 0.0:
        raise ValueError("lr must be finite and > 0")

    solver_name, _algo_override = _resolve_solver(solver)
    # Native autodiff solvers must not silently convert arrays from the other
    # backend: the supplied loss belongs to the original backend as well.
    has_jax = any(_is_jax_array(value) for value in params_init.values())
    has_torch = torch is not None and any(
        isinstance(value, torch.Tensor) for value in params_init.values()
    )
    if has_jax and has_torch:
        raise TypeError("Solver parameters cannot mix Torch and JAX arrays")
    if solver_name.startswith("torch-") and has_jax:
        raise TypeError(
            f"solver={solver!r} cannot use JAX parameters; "
            "choose a jax-* solver, lbfgs or LD_LBFGS"
        )
    if solver_name in _JAX_SOLVER_NAMES and has_torch:
        raise TypeError(
            f"solver={solver!r} cannot use Torch parameters; "
            "choose a torch-* solver, lbfgs or LD_LBFGS"
        )
    # Inject algorithm override when the caller did not supply one explicitly.
    # This allows compact forms like solver="nlopt-LD_VAR2" or solver="lbfgs"
    # without separately setting solver_options["algorithm"].
    if _algo_override is not None and "algorithm" not in options and "method" not in options:
        options["algorithm"] = _algo_override

    # lr is only used by iterative gradient backends (torch / jax-*); warn
    # if the user explicitly set it for backends where it is ignored.
    if (
        solver_name not in _TORCH_SOLVERS
        and solver_name not in _JAX_SOLVER_NAMES
        and solver_name != "fd-adam"
        and "lr" in (solver_options or {})
    ):
        warnings.warn(
            f"'lr' option is ignored by solver={solver_name!r}. "
            "Use algorithm-specific options like 'ftol', 'gtol' instead.",
            stacklevel=3,
        )

    # JAX path: no torch needed, no torch-flavoured param specs.
    if solver_name in _JAX_SOLVER_NAMES:
        if solver_name == "jax-lbfgs":
            from ._jax_lbfgs import run_jax_lbfgs

            return run_jax_lbfgs(
                params_init, loss_fn, lr=lr if "lr" in (solver_options or {}) else None,
                solver_options=options, n_steps=n_steps, log_every=log_every,
                progress=progress, opt_desc=opt_desc, progress_callback=progress_callback,
            )
        return _run_jax_solver(
            params_init,
            loss_fn,
            solver_name=solver_name,
            lr=lr,
            solver_options=options,
            n_steps=n_steps,
            log_every=log_every,
            progress=progress,
            opt_desc=opt_desc,
            progress_callback=progress_callback,
        )

    if solver_name in {"scipy", "nlopt"} and has_jax:
        items = list(params_init.items())
    else:
        _require_torch()
        items = _param_ordered_items(params_init)
    if solver_name in _TORCH_SOLVERS:
        return _run_torch_solver(
            items,
            loss_fn,
            solver_name=solver_name,
            lr=lr,
            solver_options=options,
            n_steps=n_steps,
            log_every=log_every,
            progress=progress,
            opt_desc=opt_desc,
            progress_callback=progress_callback,
        )

    if solver_name == "fd-adam":
        return _run_fd_adam(
            items,
            loss_fn,
            lr=lr,
            solver_options=options,
            n_steps=n_steps,
            log_every=log_every,
            progress=progress,
            opt_desc=opt_desc,
            progress_callback=progress_callback,
        )

    if solver_name == "scipy":
        return _run_scipy_lbfgs(
            items,
            loss_fn,
            solver_options=options,
            n_steps=n_steps,
            log_every=log_every,
            progress=progress,
            opt_desc=opt_desc,
            progress_callback=progress_callback,
        )

    if solver_name == "fd-scipy":
        return _run_fd_scipy(
            items,
            loss_fn,
            solver_options=options,
            n_steps=n_steps,
            log_every=log_every,
            progress=progress,
            opt_desc=opt_desc,
            progress_callback=progress_callback,
        )

    if solver_name == "nlopt":
        return _run_nlopt_lbfgs(
            items,
            loss_fn,
            solver_options=options,
            n_steps=n_steps,
            log_every=log_every,
            progress=progress,
            opt_desc=opt_desc,
            progress_callback=progress_callback,
        )

    if solver_name == "fd-nlopt":
        return _run_fd_nlopt(
            items,
            loss_fn,
            solver_options=options,
            n_steps=n_steps,
            log_every=log_every,
            progress=progress,
            opt_desc=opt_desc,
            progress_callback=progress_callback,
        )

    raise RuntimeError(f"Unhandled solver path for {solver_name!r}")


def optimize_packed_params(
    params_init: Mapping[str, Any],
    loss_fn: Callable[[dict[str, Any]], Any],
    *,
    solver: str = "scipy",
    solver_options: Mapping[str, Any] | None = None,
    n_steps: int = 100,
    progress: bool = False,
    log_every: int = 1,
    opt_desc: str | None = None,
    progress_callback: Callable[[int, float], None] | None = None,
) -> tuple[dict[str, Any], list[float]]:
    """Optimize a dict of packed parameters against a differentiable loss.

    This is the primary entry point used by :class:`pepsy.SweepOptimizer`.
    Parameters may live on any device (CPU or CUDA). ``scipy`` and
    ``nlopt`` flatten params to CPU float64 per evaluation and reconstruct
    them on their original device after each step; ``torch-adam`` keeps
    params on-device throughout.

    Parameters
    ----------
    params_init : dict[str, Any]
        Initial parameter values. SciPy/NLopt preserve native Torch or JAX
        arrays on their current device; NumPy inputs use Torch by default.
        Solver parameters own their storage; trial updates and returned
        parameters do not mutate the supplied arrays.
    loss_fn : callable
        ``loss_fn(params) -> scalar tensor``.  Must be differentiable when
        using autograd-based solvers.
    solver : str, default="scipy"
        Solver name. See :data:`SUPPORTED_SOLVERS` for canonical values,
        including finite-difference backends (``"fd-adam"``,
        ``"fd-scipy"``, ``"fd-nlopt"``).
    solver_options : dict | None, default=None
        Backend-specific options forwarded to the selected solver.
    n_steps : int, default=100
        Maximum number of optimisation steps / function evaluations.
    progress : bool, default=False
        Show a per-step progress bar with ``||g||``, ``loss``, and ``best``.
    log_every : int, default=1
        Frequency (in steps) for ``progress_callback`` calls.
    opt_desc : str | None, default=None
        Description string for progress bars.
    progress_callback : callable | None, default=None
        ``callback(step, loss_value)`` called every ``log_every`` steps.

    Returns
    -------
    tuple[dict[str, Any], list[float]]
        ``(params_opt, history)`` where ``params_opt`` maps parameter names
        to optimised tensors on their original devices (detached, no grad),
        and ``history`` is the per-step loss trace.
    """
    params_opt, history, _best, _final, _reason, _n_evals = _optimize_dispatch(
        params_init,
        loss_fn,
        solver=solver,
        solver_options=solver_options,
        n_steps=n_steps,
        log_every=log_every,
        progress=progress,
        opt_desc=opt_desc,
        progress_callback=progress_callback,
    )
    # Detach returned tensors — optimisation is done, grad tracking not needed.
    params_out = {
        name: t.detach() if torch is not None and isinstance(t, torch.Tensor) else t
        for name, t in params_opt.items()
    }
    return params_out, history


class GradientOptimizer:
    """Simple class wrapper for gradient optimization over packed params.

    The main entry point is :meth:`run`, which accepts ``params_init``,
    ``loss_fn`` and optional ``loss_kwargs``.
    Omit ``options`` to use the selected solver's defaults, or supply only
    overrides. SciPy/NLopt select native autodiff from the parameter arrays;
    explicit Torch/JAX solvers reject parameters from the other backend.
    """

    def __init__(
        self,
        *,
        solver: str = "torch-adam",
        options: Mapping[str, Any] | None = None,
        n_steps: int = 100,
        log_every: int = 20,
        progress: bool = False,
        desc: str | None = None,
        verbose: bool = False,
    ):
        self.solver = solver
        self.options = {} if options is None else dict(options)
        self.n_steps = int(n_steps)
        self.log_every = int(log_every)
        self.progress = bool(progress)
        self.desc = desc
        self.verbose = bool(verbose)

    @staticmethod
    def _bind_loss(
        loss_fn: Callable[..., Any],
        loss_kwargs: Mapping[str, Any] | None,
    ) -> Callable[[dict[str, Any]], Any]:
        if loss_kwargs is None:
            return loss_fn
        if not isinstance(loss_kwargs, Mapping):
            raise TypeError("loss_kwargs must be a mapping or None")
        kwargs = dict(loss_kwargs)

        def _wrapped(params):
            return loss_fn(params, **kwargs)

        return _wrapped

    def run(
        self,
        *,
        params_init: Mapping[str, Any],
        loss_fn: Callable[..., Any],
        loss_kwargs: Mapping[str, Any] | None = None,
        solver: str | None = None,
        options: Mapping[str, Any] | None = None,
        n_steps: int | None = None,
        log_every: int | None = None,
        progress: bool | None = None,
        desc: str | None = None,
        progress_callback: Callable[[int, float], None] | None = None,
    ) -> GradSolverResult:
        """Run optimization and return a structured result."""
        solver_use = self.solver if solver is None else solver
        options_use = dict(self.options)
        if options is not None:
            options_use.update(dict(options))
        n_steps_use = self.n_steps if n_steps is None else int(n_steps)
        log_every_use = self.log_every if log_every is None else int(log_every)
        progress_use = self.progress if progress is None else bool(progress)
        desc_use = self.desc if desc is None else desc

        bound_loss = self._bind_loss(loss_fn, loss_kwargs)
        solver_name = _normalize_solver_name(solver_use)

        if self.verbose:
            print(
                f"[GradientOptimizer] solver={solver_name} "
                f"n_steps={n_steps_use} progress={progress_use}"
            )

        params_opt, history, best_loss, final_loss, convergence_reason, n_evals = _optimize_dispatch(
            params_init,
            bound_loss,
            solver=solver_use,
            solver_options=options_use,
            n_steps=n_steps_use,
            log_every=log_every_use,
            progress=progress_use,
            opt_desc=desc_use,
            progress_callback=progress_callback,
        )
        if not history:
            final_loss = float("nan")
            best_loss = float("nan")

        if self.verbose:
            print(
                f"[GradientOptimizer] done solver={solver_name} "
                f"steps={len(history)} final={final_loss:.6g} best={best_loss:.6g}"
            )

        # Detach returned tensors — the solver leaves requires_grad=True on
        # the working tensors after restoring the best vector. Consumers of
        # GradSolverResult should not need to clean up autograd state.
        params_out = {
            name: t.detach() if torch is not None and isinstance(t, torch.Tensor) else t
            for name, t in params_opt.items()
        }

        return GradSolverResult(
            params=params_out,
            history=list(history),
            solver=solver_name,
            n_steps=len(history),
            best_loss=float(best_loss),
            final_loss=float(final_loss),
            convergence_reason=convergence_reason if convergence_reason is not None else "maxiter",
            n_evals=int(n_evals),
        )


class FDSolver(GradientOptimizer):
    """Dedicated public optimizer wrapper restricted to FD backends.

    This class mirrors :class:`GradientOptimizer` but validates that any solver
    passed at construction or run-time is one of:
    ``fd-adam``, ``fd-scipy-*``, or ``fd-nlopt-*``.
    """

    def __init__(
        self,
        *,
        solver: str = "fd-adam",
        options: Mapping[str, Any] | None = None,
        n_steps: int = 100,
        log_every: int = 20,
        progress: bool = False,
        desc: str | None = None,
        verbose: bool = False,
    ):
        solver_use = _ensure_fd_solver(solver, where="FDSolver(..., solver=...)")
        super().__init__(
            solver=solver_use,
            options=options,
            n_steps=n_steps,
            log_every=log_every,
            progress=progress,
            desc=desc,
            verbose=verbose,
        )

    def run(
        self,
        *,
        params_init: Mapping[str, Any],
        loss_fn: Callable[..., torch.Tensor],
        loss_kwargs: Mapping[str, Any] | None = None,
        solver: str | None = None,
        options: Mapping[str, Any] | None = None,
        n_steps: int | None = None,
        log_every: int | None = None,
        progress: bool | None = None,
        desc: str | None = None,
        progress_callback: Callable[[int, float], None] | None = None,
    ) -> GradSolverResult:
        solver_use = solver
        if solver is not None:
            solver_use = _ensure_fd_solver(solver, where="FDSolver.run(..., solver=...)")
        return super().run(
            params_init=params_init,
            loss_fn=loss_fn,
            loss_kwargs=loss_kwargs,
            solver=solver_use,
            options=options,
            n_steps=n_steps,
            log_every=log_every,
            progress=progress,
            desc=desc,
            progress_callback=progress_callback,
        )
