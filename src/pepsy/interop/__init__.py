"""Lazy adapters for external circuit and tensor-network representations."""

from importlib import import_module


_SYMBOL_MODULES = {
    "bch_hamiltonian_mpo": ".gaugy",
    "GuppyConversionError": ".guppy",
    "GuppyGateStream": ".guppy",
    "GuppyMeasurement": ".guppy",
    "guppy_gate_stream": ".guppy",
}

__all__ = list(_SYMBOL_MODULES)


def __dir__():
    """List available names without importing their implementations."""
    return sorted(set(globals()) | set(__all__))


def __getattr__(name):
    module_name = _SYMBOL_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name, __name__), name)
    globals()[name] = value
    return value
