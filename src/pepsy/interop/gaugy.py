"""Build Pepsy operators from Gaugy's ordered Pauli expansions."""

from math import isfinite

from .._internal.validation import normalize_integer
from ..operators import PauliMPO


def bch_hamiltonian_mpo(factors, nsites, *, dt, order=3, compression_cutoff="auto",
                        estimate_compression_error=False, **bch_options):
    r"""Return the Quimb MPO for ``i log(U(dt)) / dt`` through BCH degree ``order``.

    ``factors`` are Gaugy ``PauliExponential`` objects in ket-application
    order, with zero-based sites in the MPO chain order. For a substep
    ``exp(-i * dt * weight * H_part)``, use ``prefactor=-1j * weight`` and
    put the terms of ``H_part`` in the factor. The adapter inserts ``dt``.
    A canonical SVD sweep selects the bond ranks using the relative
    ``compression_cutoff`` (dtype-aware by default). Pass ``None`` to keep
    the raw term-path MPO. ``estimate_compression_error`` adds the Frobenius
    error to the numerical compression report. Additional keywords are
    passed to ``gaugy.bch_expansion``.
    """
    from gaugy import bch_expansion

    nsites = normalize_integer(nsites, name="nsites")
    dt = float(dt)
    if nsites < 1 or not isfinite(dt) or dt == 0.:
        raise ValueError("BCH requires positive nsites and a finite, nonzero dt.")
    factors = tuple(factors)
    expansion = bch_expansion(factors, order=order, **bch_options)
    if any(not 0 <= site < nsites for factor in factors for term in factor.terms for site in term.sites):
        raise ValueError("BCH factor sites must lie inside the MPO chain.")
    terms = []
    for degree in range(1, expansion.order + 1):
        for term in expansion.at_order(degree):
            if term.coefficient.real:
                raise ValueError("The BCH logarithm must be anti-Hermitian to define a Hamiltonian.")
            terms.append((-term.coefficient.imag * dt**(degree - 1), term.sites, term.word))
    operator = PauliMPO.from_terms(nsites, terms, translate=False)
    if compression_cutoff is None:
        return operator.to_mpo()
    return operator.compress_numerical(form="right", method="svd", cutoff=compression_cutoff,
                                       cutoff_mode="rel", estimate_error=estimate_compression_error)
