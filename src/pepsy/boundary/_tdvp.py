"""Frozen ket boundary maps and mixed contractions for finite-PEPS TDVP."""

from math import prod

import numpy as np
from autoray import to_numpy
from quimb import pkron


def _absorb_site(memory, tensor, xp):
    left, right, history, _ = memory.shape
    _, down, west, east, phys = tensor.shape
    joined = xp.einsum("abhu,udlrp->albrhpd", memory, tensor)
    return joined.reshape(left * west, right * east, history * phys, down)


def _absorb_row(boundary, tensors, xp):
    return [_absorb_site(memory, tensor, xp) for memory, tensor in zip(boundary, tensors)]


def _boundary_seed(arrays, width, xp):
    seed = xp.ones_like(arrays[0].reshape(-1)[:1]).reshape(1, 1, 1, 1)
    return [seed] * width


def _boundary_halves(arrays, lattice_shape, xp):
    height, width = lattice_shape
    rows = [arrays[i : i + width] for i in range(0, len(arrays), width)]
    middle = (height + 1) // 2
    seed = _boundary_seed(arrays, width, xp)
    top = bottom = seed
    for row in rows[:middle]:
        top = _absorb_row(top, row, xp)
    for row in reversed(rows[middle:]):
        bottom = _absorb_row(bottom, [tensor.swapaxes(0, 1) for tensor in row], xp)
    return top, bottom


def _compress_bond(row, col, maps, xp):
    left_map, right_map = maps
    row[col] = xp.einsum("abpd,bc->acpd", row[col], left_map)
    row[col + 1] = xp.einsum("ca,abpd->cbpd", right_map, row[col + 1])


def prepare_projectors(arrays, lattice_shape, rank):
    """Choose shared ket compression maps using the right boundary Gram matrix."""
    return _projectors_from_halves(_boundary_halves(arrays, lattice_shape, np), rank, np)


def _projectors_from_halves(halves, rank, xp):
    projectors = []
    for half in halves:
        boundary = list(half)
        suffix = xp.ones_like(half[-1].reshape(-1)[:1]).reshape(1, 1)
        environments = []
        for tensor in reversed(boundary[1:]):
            suffix = _gram_suffix(tensor, suffix, xp)
            environments.append(suffix)
        for col, gram in enumerate(reversed(environments)):
            if gram.shape[0] <= rank:
                # An exact bond needs no projection, even in directions that
                # have zero weight in the current ket but nonzero derivatives.
                projectors.append(None)
                continue
            eigvals, vectors = xp.linalg.eigh((gram + gram.conj().T) / 2)
            limits = xp.finfo(eigvals.dtype)
            floor = xp.maximum(
                eigvals[-1] * max(1e-12, limits.eps), xp.full_like(eigvals[-1], limits.tiny)
            )
            weights = xp.sqrt(xp.maximum(eigvals, floor))
            root = (vectors * weights) @ vectors.conj().T
            inverse = (vectors / weights) @ vectors.conj().T
            left = xp.moveaxis(boundary[col], 1, -1)
            matrix = left.reshape(-1, left.shape[-1])
            _, _, vh = xp.linalg.svd(matrix @ root, full_matrices=False)
            basis = vh[:rank].conj().T
            maps = root @ basis, basis.conj().T @ inverse
            _compress_bond(boundary, col, maps, xp)
            projectors.append(maps)
    return tuple(projectors)


def _gram_suffix(tensor, suffix, xp):
    if xp is np:
        return np.einsum("arpd,rs,bspd->ab", tensor, suffix, tensor.conj(), optimize=True)
    return xp.einsum("arpd,rs,bspd->ab", tensor, suffix, tensor.conj())


def _merge_column(upper, lower, xp):
    a, b, p, _ = upper.shape
    c, d, q, _ = lower.shape
    core = xp.einsum("abpu,cdqu->acbdpq", upper, lower)
    return core.reshape(a * c, b * d, p * q)


def boundary_cores(arrays, lattice_shape, projectors, xp):
    """Merge the two compressed boundaries into an MPS of physical columns."""
    top, bottom = _boundary_halves(arrays, lattice_shape, xp)
    bonds = lattice_shape[1] - 1
    for side, boundary in enumerate((top, bottom)):
        for col in range(bonds):
            maps = projectors[side * bonds + col]
            if maps is not None:
                _compress_bond(boundary, col, maps, xp)

    return tuple(_merge_column(upper, lower, xp) for upper, lower in zip(top, bottom))


def column_operators(terms, dimensions, lattice_shape, dtype):
    """Embed local terms into one-column matrices and two-column factors."""
    height, width = lattice_shape
    middle = (height + 1) // 2
    row_order = (*range(middle), *reversed(range(middle, height)))
    slots = {row: i for i, row in enumerate(row_order)}
    column_dims = [tuple(dimensions[row, col] for row in row_order) for col in range(width)]
    column_sizes = [prod(dims) for dims in column_dims]
    onsite = [np.zeros((d, d), dtype=dtype) for d in column_sizes]
    across = [([], []) for _ in range(width - 1)]
    for where, operator in terms.items():
        support = (where,) if where in dimensions else where
        if (
            not isinstance(support, tuple)
            or len(support) not in {1, 2}
            or any(site not in dimensions for site in support)
        ):
            raise ValueError(f"Invalid PEPS TDVP term support: {where!r}.")
        if len(support) == 2 and sum(abs(a - b) for a, b in zip(*support)) != 1:
            raise ValueError(f"PEPS TDVP two-site terms must be nearest-neighbor: {where!r}.")
        dims = tuple(dimensions[site] for site in support)
        size = prod(dims)
        operator = np.asarray(to_numpy(operator), dtype=dtype)
        if operator.shape not in {(size, size), dims + dims}:
            raise ValueError(f"Invalid PEPS TDVP operator shape on {where!r}: {operator.shape}.")
        operator = operator.reshape(size, size)
        if not np.allclose(operator, operator.conj().T):
            raise ValueError(f"PEPS TDVP requires Hermitian Hamiltonian terms: {where!r}.")

        col = support[0][1]
        if all(site[1] == col for site in support):
            where_in_column = tuple(slots[row] for row, _ in support)
            onsite[col] += pkron(operator, column_dims[col], where_in_column)
            continue

        (row_left, col_left), (row_right, col_right) = sorted(support, key=lambda site: site[1])
        if col != col_left:
            operator = operator.reshape(dims + dims).transpose(1, 0, 3, 2)
        d_left = dimensions[row_left, col_left]
        d_right = dimensions[row_right, col_right]
        # Resolve a two-site operator once. Its factors insert independently
        # into the two columns without forming a joint column operator.
        split = operator.reshape(d_left, d_right, d_left, d_right).transpose(0, 2, 1, 3)
        left, singular, right = np.linalg.svd(
            split.reshape(d_left**2, d_right**2), full_matrices=False
        )
        left_factors, right_factors = across[col_left]
        for l_factor, r_factor in zip((left * singular).T, right):
            left_factors.append(
                pkron(l_factor.reshape(d_left, d_left), column_dims[col_left], (slots[row_left],))
            )
            right_factors.append(
                pkron(
                    r_factor.reshape(d_right, d_right), column_dims[col_right], (slots[row_right],)
                )
            )
    across = tuple(
        (
            np.asarray(left, dtype=dtype).reshape(-1, column_sizes[col], column_sizes[col]),
            np.asarray(right, dtype=dtype).reshape(
                -1, column_sizes[col + 1], column_sizes[col + 1]
            ),
        )
        for col, (left, right) in enumerate(across)
    )
    return tuple(onsite), across


def _extend_left(environment, bra, ket, xp):
    return xp.einsum("ab,acp,bdp->cd", environment, bra, ket)


def overlap(bra, ket, xp):
    left = xp.ones((1, 1), dtype=ket[0].dtype)
    for bra_site, ket_site in zip(bra, ket):
        left = _extend_left(left, bra_site, ket_site, xp)
    return left[0, 0]


def mixed_energy(bra, ket, operators, xp):
    """Contract the normalized mixed energy using common left and right environments."""
    onsite, across = operators
    edge = xp.ones((1, 1), dtype=ket[0].dtype)
    left, right = [edge], [edge]
    for bra_site, ket_site in zip(bra, ket):
        left.append(_extend_left(left[-1], bra_site, ket_site, xp))
    for bra_site, ket_site in zip(reversed(bra), reversed(ket)):
        right.append(xp.einsum("acp,bdp,cd->ab", bra_site, ket_site, right[-1]))
    right.reverse()

    numerator = 0.0j
    for col, (bra_site, ket_site) in enumerate(zip(bra, ket)):
        opened = xp.einsum("ab,acp,bdq->cdpq", left[col], bra_site, ket_site)
        numerator += xp.einsum("cdpq,pq,cd->", opened, onsite[col], right[col + 1])
        if col < len(across) and across[col][0].shape[0]:
            cross_left, cross_right = across[col]
            next_open = xp.einsum("cep,dfq,ef->cdpq", bra[col + 1], ket[col + 1], right[col + 2])
            first = xp.einsum("cdpq,kpq->kcd", opened, cross_left)
            second = xp.einsum("cdpq,kpq->kcd", next_open, cross_right)
            numerator += xp.einsum("kcd,kcd->", first, second)
    return numerator / left[-1][0, 0]
