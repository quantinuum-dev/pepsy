"""Prepare a connected-transverse-probe branch directly as a PEPS."""

from dataclasses import dataclass
from numbers import Integral
from typing import Any

import autoray as ar
import cotengra as ctg
import numpy as np
import quimb.tensor as qtn


@dataclass(frozen=True)
class PEPSProbeInsertion:
    """Normalized fitted state and tensor-network checks for probe preparation."""

    state: Any
    mean: float
    insertion_norm: float
    infidelity: float
    background_overlap: complex


def _as_z2_blocks(array):
    """Preserve the explicit index dimensions when unpacking flat charge blocks."""
    from symmray import BlockIndex, Z2Array

    sectors = np.asarray(ar.to_numpy(array.sectors), dtype=int)
    blocks = dict(zip(map(tuple, sectors), array.blocks, strict=True))
    indices = tuple(
        BlockIndex(
            {int(charge): index.charge_size for charge in (
                (0, 1) if index.num_charges == 2 else np.unique(sectors[:, axis])
            )},
            dual=index.dual,
        )
        for axis, index in enumerate(array.indices)
    )
    return Z2Array(indices=indices, blocks=blocks, charge=int(array.charge), label=array.label)


def _probe_pepo(source, symmetric, matrix):
    from ..backends import infer_backend_converter_from_sample
    from ..operators import ham_tn
    from ..tensors import SymHamiltonian

    shape = (source.Lx, source.Ly)
    convert = infer_backend_converter_from_sample(next(iter(source)).data)
    if symmetric is None:
        if source.nsites == 1:
            pepo = qtn.PEPO([[matrix]])
        else:
            chain = qtn.SpinHam1D(S=0.5)
            chain.add_term(1., matrix)
            pepo = ham_tn(Lx=shape[0], Ly=shape[1], to_backend=None).mpo_to_pepo(
                chain.build_mpo(source.nsites))
    elif source.nsites == 1:
        pepo = qtn.PEPO([[symmetric.operator_from_dense(matrix)]])
    else:
        term = symmetric.operator_from_dense(matrix)
        terms = {(site,): term for site in source.sites}
        pepo = SymHamiltonian.from_terms("tfim", "Z2", terms).to_pepo(
            *shape, compress=False, fermionic=False)

    if convert is not None:
        pepo.apply_to_arrays(convert)
    return pepo


def _positive_norm(ket, opt, label):
    value = complex(ket.overlap(ket, optimize=opt))
    if not np.isfinite(value) or value.real <= 0.:
        raise ValueError(f"The {label} has zero or non-finite norm.")
    return value.real


def prepare_transverse_peps_insertion(peps, *, basis="z", bond_dim=None,
                                      fit_steps=200, contraction_opt=None):
    """Fit the normalized connected transverse probe to a fixed-bond PEPS.

    The probe is ``sum(X_i) / (2 sqrt(N))`` in the Z basis and is diagonal
    in the X basis. A bond-two PEPO represents the sum and its centering.
    The mean, norm, fit objective and phase alignment use scalar network
    contractions. The exact layered target is kept throughout the fit.

    Pass a dense open spin-1/2 PEPS, or a bosonic Z2 ``SymPEPS`` in the X
    basis. The symmetric fit uses charge blocks and preserves the sector.
    A fitted symmetric state can be packed into flat storage for NetKet.
    ``bond_dim`` defaults to the input maximum. ``fit_steps=0`` returns
    the compressed warm start. The fit uses Pepsy's JAX global optimizer.
    The returned insertion norm refers to a normalized background state.
    """
    from ..optimizers import GlobalOptimizer
    from ..tensors import SymPEPS

    if basis not in {"x", "z"}:
        raise ValueError("basis must be 'x' or 'z'.")
    if not isinstance(fit_steps, Integral) or fit_steps < 0:
        raise ValueError("fit_steps must be a nonnegative integer.")
    symmetric = peps if isinstance(peps, SymPEPS) else None
    if symmetric is not None and (peps.symmetry != "Z2" or peps.fermionic or basis != "x"):
        raise ValueError("Symmetric probe insertion requires a bosonic Z2 PEPS in the X basis.")
    source = symmetric.tn if symmetric is not None else peps
    if not isinstance(source, qtn.PEPS) or source.is_cyclic_x() or source.is_cyclic_y():
        raise TypeError("Probe insertion requires an open-boundary PEPS.")
    if any(source.ind_size(source.site_ind(*site)) != 2 for site in source.sites):
        raise ValueError("Probe insertion requires spin-1/2 physical indices.")
    if bond_dim is None:
        bond_dim = source.max_bond()
    if not isinstance(bond_dim, Integral) or bond_dim < 1:
        raise ValueError("bond_dim must be a positive integer.")

    if symmetric is not None:
        source = source.copy()
        for tensor in source:
            if "Flat" in type(tensor.data).__name__:
                tensor.modify(data=_as_z2_blocks(tensor.data))

    opt = contraction_opt
    if opt is None:
        opt = ctg.ReusableHyperOptimizer(methods=["greedy"], max_repeats=32, parallel=False)
    source_norm = _positive_norm(source, opt, "background PEPS")
    local = np.diag([1., -1.]) if basis == "x" else np.array([[0., 1.], [1., 0.]])
    local /= 2 * np.sqrt(source.nsites)
    uncentered = _probe_pepo(source, symmetric, local).apply(source)
    mean = float(complex(uncentered.overlap(source, optimize=opt)).real / source_norm)
    centered = _probe_pepo(source, symmetric, local - np.eye(2) * mean / source.nsites)
    target = centered.apply(source)
    target_norm = _positive_norm(target, opt, "centered probe insertion")

    warm = centered.apply(source, contract=True, compress=True, max_bond=bond_dim, cutoff=0.)

    def score(candidate):
        overlap = complex(candidate.overlap(target, optimize=opt))
        norm = _positive_norm(candidate, opt, "fitted probe insertion")
        return abs(overlap)**2 / (target_norm * norm), overlap, norm

    fitted = warm
    fidelity, overlap, norm = score(warm)
    if fit_steps:
        optimizer = GlobalOptimizer(warm, target, target_norm=target_norm)
        candidate = optimizer.optimize(
            n=fit_steps, autodiff_backend="jax", device=None, optimizer="L-BFGS-B",
            loss_kwargs={"mode": "exact", "contraction_opt": opt, "cost_f": "logfidelity"},
            normalize=False, progbar=False,
        )
        candidate_score = score(candidate)
        if candidate_score[0] > fidelity:
            fitted, (fidelity, overlap, norm) = candidate, candidate_score

    if not np.isfinite(overlap) or overlap == 0:
        raise ValueError("The fitted PEPS has no usable overlap with the probe insertion.")
    factor = overlap.conjugate() / (abs(overlap) * np.sqrt(norm))
    fitted.multiply_(factor.real if factor.imag == 0 else factor, spread_over=1)
    background_overlap = complex(fitted.overlap(source, optimize=opt)) / np.sqrt(source_norm)
    if symmetric is not None:
        result = symmetric.copy()
        result.peps = fitted
        result.gauges = None
        fitted = result
    return PEPSProbeInsertion(fitted, mean, float(np.sqrt(target_norm / source_norm)),
                              float(max(0., 1. - fidelity)), background_overlap)
