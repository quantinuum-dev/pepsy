"""Lazy public entry point for density-matrix truncation fitting."""

from importlib import import_module
from typing import TYPE_CHECKING


_SYMBOL_MODULES = {"DmtOptimizer": ".optimizer", "BudgetedDmtOptimizer": ".optimizer"}
_SUBMODULES = ("optimizer",)

__all__ = [*_SYMBOL_MODULES, *_SUBMODULES]


def __dir__():
    return sorted(set(globals()) | set(__all__))


def __getattr__(name):
    if name in _SYMBOL_MODULES:
        value = getattr(import_module(_SYMBOL_MODULES[name], __name__), name)
        globals()[name] = value
        return value
    if name in _SUBMODULES:
        return import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


if TYPE_CHECKING:
    from .optimizer import BudgetedDmtOptimizer, DmtOptimizer  # noqa: F401
