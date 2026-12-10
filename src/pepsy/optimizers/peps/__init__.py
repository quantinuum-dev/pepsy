"""PEPS/PEPO optimizer package."""

from importlib import import_module
from typing import TYPE_CHECKING

_SYMBOL_MODULES = {
    "BoundaryChiLimitError": ".._boundary_control",
    "PepsOptimizer": ".optimizer",
    "PepsTDVP": ".tdvp",
    "PepsTDVPInfo": ".tdvp",
    "SimpleUpdateGen": ".simple_update",
}

# Preserve explicit and historically accessible child-module paths.
_SUBMODULES = (
    "diagnostics",
    "gates",
    "optimizer",
    "routing",
    "simple_update",
    "tdvp",
    "warmstart",
)

__all__ = [
    "BoundaryChiLimitError",
    "PepsOptimizer",
    "PepsTDVP",
    "PepsTDVPInfo",
    "SimpleUpdateGen",
    "diagnostics",
    "gates",
    "optimizer",
    "routing",
    "simple_update",
    "tdvp",
    "warmstart",
]


def __dir__():
    """List exports and child modules without loading implementations."""
    return sorted(set(globals()) | set(__all__) | set(_SUBMODULES))


def __getattr__(name):
    """Load the owning implementation only when requested."""
    module_name = _SYMBOL_MODULES.get(name)
    if module_name is not None:
        value = getattr(import_module(module_name, __name__), name)
        globals()[name] = value
        return value
    if name in _SUBMODULES:
        return import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


if TYPE_CHECKING:
    from .optimizer import PepsOptimizer  # noqa: F401
    from .simple_update import SimpleUpdateGen  # noqa: F401
    from .tdvp import PepsTDVP, PepsTDVPInfo  # noqa: F401
