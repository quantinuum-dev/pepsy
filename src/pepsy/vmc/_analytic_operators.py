"""Compile analytical Hamiltonians and named readouts against one PEPS site order."""

from collections.abc import Mapping

import numpy as np

from .api import OperatorSum, ProductTerm, VMCBackendCapabilityError


def compile_spin_terms(operator, sites):
    """Lower real Pauli X, Z and ZZ terms into existing single-flip estimators."""

    def real(value):
        scalar = complex(value)
        if scalar.imag or not np.isfinite(scalar):
            raise ValueError("Expected finite real Pauli coefficients")
        return scalar.real

    if not isinstance(operator, OperatorSum):
        raise TypeError("The analytic backend requires a symbolic OperatorSum")
    columns = {s: i for i, s in enumerate(sites)}
    x_field = np.zeros(len(sites))
    z_field = np.zeros(len(sites))
    bonds = []
    coupling = []
    for term in operator:
        if not isinstance(term, ProductTerm) or any(
            f.spin is not None or f.dagger is not None for f in term.factors
        ):
            raise VMCBackendCapabilityError("Expected Pauli X, Z or ZZ ProductTerm entries")
        if any(s not in columns for s in term.support):
            raise ValueError("Use PEPS coordinates in the analytic OperatorSum")
        names = tuple(f.name.lower() for f in term.factors)
        idx = tuple(columns[s] for s in term.support)
        coefficient = real(term.coefficient)
        if names == ("x",):
            x_field[idx[0]] += coefficient
        elif names == ("z",):
            z_field[idx[0]] += coefficient
        elif names == ("z", "z"):
            bonds.append(idx)
            coupling.append(coefficient)
        else:
            raise VMCBackendCapabilityError("Only Pauli X, Z and ZZ products are supported")
    constant = real(operator.constant)
    a, b = np.asarray(bonds, dtype=int).reshape(-1, 2).T
    zz = np.asarray(coupling)

    def evaluate(spins, ratios):
        return constant + ratios @ x_field + spins @ z_field + (spins[:, a] * spins[:, b]) @ zz

    return evaluate


def compile_observables(observables, sites):
    """Validate readout names before starting any sampling or contractions."""
    if observables is None:
        return {}
    if not isinstance(observables, Mapping):
        raise TypeError("observables must be a mapping of names to operators")
    if "energy" in observables:
        raise ValueError("'energy' is reserved for the Hamiltonian")
    if any(not isinstance(name, str) or not name for name in observables):
        raise ValueError("Observable names must be non-empty strings")
    return {name: compile_spin_terms(op, sites) for name, op in observables.items()}
