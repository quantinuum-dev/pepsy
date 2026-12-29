"""Exact channel grouping for fixed ZZ transfers on an identity bridge."""

import autoray as ar
import numpy as np

from ._pauli_dmt import _cat, _has_torch_grad, _identity_product, _qr, _zz_basis
from .pauli_mpo import _array_like, _create_like, _reshape, _transpose


# Measured CPU crossover. Use the live bonds, since a large cap can still
# describe a product state.
_MIN_BOND = 32


def prepare_blocks(workspace, operators, start, stop, far):
    """Regroup a private list of width-four cores only after exact checks."""
    cores = workspace.cores
    if not any(cores[i].shape[1] >= _MIN_BOND for i in range(start, stop)):
        return None
    left, right = operators[0][0], operators[-1][:, 0]
    backend = ar.infer_backend(left)
    if (backend not in {"numpy", "torch"}
            or ar.get_dtype_name(left) not in {"float64", "complex128"}):
        return None
    if backend == "torch" and any(
        x.device.type != "cpu" or _has_torch_grad(x) for x in (left, right, *cores)
    ):
        return None

    # Extract coordinates from independent entries of the far endpoint.
    # The other endpoint absorbs the change of channel basis.
    outer, inner = (left, right) if far == start else (right, left)
    if workspace.pauli_units:
        alpha = workspace.pauli_weight
        if alpha < np.finfo(float).tiny:
            return None
        ident, parity, d, f = _array_like(_zz_basis(alpha).copy(), outer)
        basis = ar.do("stack", ((ident + parity) / 2, d, (ident - parity) / 2, f))
        # Read the larger entry of D so even unrelated inputs are never
        # divided by a small weight while checking their eligibility.
        z = outer[:, 0, 3] / (1. / alpha) if alpha < 1 else outer[:, 3, 0] / alpha
        coeff = ar.do("stack", (outer[:, 0, 0], z, outer[:, 1, 1], outer[:, 2, 1]))
        groups = ((0, 3), (1, 2))  # I,Z and X,Y are orthogonal even after weighting.
    else:
        # Each matrix unit is an orthogonal output of a diagonal conjugation.
        eye = _create_like("eye", 4, outer)
        basis = eye[:, :, None] * eye[:, None, :]
        coeff = _transpose(ar.do("diagonal", outer, axis1=1, axis2=2), (1, 0))
        groups = ((0,), (1,), (2,), (3,))

    maps = _reshape(basis, (4, 16)).T
    source = _reshape(outer, (4, 16)).T
    other = _reshape(inner, (4, 16))
    # Recheck the local span and the full two-site map on each use. Any
    # mismatch, even from rounding the weight, keeps the original transfer.
    # The channel contraction uses a transpose even for complex matrix units.
    with np.errstate(over="ignore", invalid="ignore"):
        if not bool(ar.do("all", maps @ coeff == source)):
            return None
        rotated = coeff @ other
        target = source @ other
        if not bool(ar.do("all", ar.do("isfinite", target) & (maps @ rotated == target))):
            return None
    partner = _reshape(rotated, (4, 4, 4))
    left, right = (basis, partner) if far == start else (partner, basis)
    operators[0], operators[-1] = left[None], right[:, None]
    return groups


def factor_blocks(cores, start, target, groups):
    """Thin QR from the far endpoint, keeping equal-sized sectors separate."""
    step = 1 if start < target else -1

    def orient(a):
        # Reversing the virtual axes turns the LQ sweep into a QR sweep.
        return a if step == 1 else _transpose(a, (1, 0, 2))

    width = len(groups[0])
    count = len(groups)
    # The first QR partitions physical output rows. Each group occupies
    # exactly as many output labels as it has transfer channels.
    outer = orient(cores[start])
    n, expanded, p = outer.shape
    m = expanded // 4
    outer = _reshape(outer, (n, m, 4, p))
    rank = min(n, m) * width
    result = _create_like("zeros", (n, rank * count, p), outer)
    gauges = []
    for j, labels in enumerate(groups):
        part = outer[:, :, j * width:(j + 1) * width, list(labels)]
        matrix = _reshape(_transpose(part, (0, 3, 1, 2)), (n * width, m * width))
        q, r = _qr(matrix)
        result[:, j * rank:(j + 1) * rank, list(labels)] = _transpose(
            _reshape(q, (n, width, rank)), (0, 2, 1))
        gauges.append(r)
    cores[start] = orient(result)

    # Each identity carries the same sectors on the incoming virtual leg.
    # Thin QR can change their size together near a chain boundary.
    for site in range(start + step, target, step):
        core = orient(cores[site])
        rows, rank = rank, min(rank * p, core.shape[1] * width)
        result = _create_like("zeros", (rows * count, rank * count, p), core)
        for j, gauge in enumerate(gauges):
            q, gauges[j] = _qr(_identity_product(gauge, core, width))
            block = _transpose(_reshape(q, (rows, p, rank)), (0, 2, 1))
            result[j * rows:(j + 1) * rows, j * rank:(j + 1) * rank] = block
        cores[site] = orient(result)

    # Restore the full site coordinates before the ordinary protected sweep.
    endpoint = orient(cores[target])
    n, m, p = endpoint.shape
    panel = _reshape(endpoint, (n // 4, 4, m * p))
    fused = [r @ _reshape(panel[:, j * width:(j + 1) * width], (r.shape[1], -1))
             for j, r in enumerate(gauges)]
    cores[target] = orient(_reshape(_cat(fused, 0), (-1, m, p)))
