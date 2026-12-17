"""Exact regional RDM readout for opt-in MPS replay diagnostics."""

import math

import autoray as ar
import numpy as np
import quimb.tensor as qtn

from ..._internal.validation import normalize_integer_tuple


def normalize_regions(regions, nsites):
    """Validate and deduplicate logical regions while retaining their order."""
    if regions is None:
        raise ValueError("rdm_diagnostics=True requires rdm_regions.")
    supports = []
    for region in regions:
        sites = normalize_integer_tuple(region, name="RDM region", allow_scalar=False)
        if not sites or len(set(sites)) != len(sites) or min(sites) < 0 or max(sites) >= nsites:
            raise ValueError(f"Invalid RDM region {sites} for a state with {nsites} sites.")
        supports.append(tuple(sorted(sites)))
    if not supports:
        raise ValueError("rdm_regions must contain at least one region.")
    return tuple(dict.fromkeys(supports))


def physical_regions(regions, site_order):
    positions = {site: position for position, site in enumerate(site_order)}
    return tuple(tuple(positions[site] for site in region) for region in regions)


def read_rdms(state, regions, *, site_order, ind_id=None):
    """Contract trace-one RDMs in the same logical basis on both states."""
    state = state.copy()
    state.exponent = 0.0  # A common state scale cancels in the trace normalization.
    if not isinstance(state, qtn.TensorNetworkGenVector):
        state = state.view_as(
            qtn.TensorNetworkGenVector,
            sites=tuple(range(len(site_order))),
            site_tag_id="I{}",
            site_ind_id=ind_id,
        )
    return tuple(
        ar.to_numpy(state.partial_trace_exact(sites, normalized=True, optimize="auto-hq"))
        for sites in physical_regions(regions, site_order)
    )


def exact_run_rdms(state, site_order, gates, wheres, regions):
    """Evaluate untruncated unitary replay without building a dense statevector."""
    from ...operators.circuit_lightcone import CircuitLightCone

    supports = physical_regions(regions, site_order)
    cone = CircuitLightCone(
        len(site_order), zip(gates, wheres), supports,
        contraction_opt="auto-hq",
    )
    densities = cone(state)
    return tuple(ar.to_numpy(densities[support]) for support in supports)


def error_report(regions, actual, expected, reference):
    """Summarize the Frobenius distances between pairs of normalized RDMs."""
    errors = {}
    for region, panel, target in zip(regions, actual, expected):
        if panel.shape != target.shape:
            raise ValueError(f"RDM reference dimensions do not match region {region}.")
        error = float(np.linalg.norm(panel - target))
        if not math.isfinite(error):
            raise ValueError(f"RDM comparison must have a finite error in region {region}.")
        errors[region] = error
    worst_region = max(errors, key=errors.__getitem__)
    return dict(
        reference=reference,
        region_errors=errors,
        rms_local_rdm_error=math.hypot(*errors.values()) / math.sqrt(len(errors)),
        max_local_rdm_error=errors[worst_region],
        worst_region=worst_region,
    )
