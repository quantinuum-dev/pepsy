"""Hermitian coordinates for the density-operator branch of DensityFit."""

from collections import defaultdict
from functools import lru_cache
from math import isqrt, sqrt

import autoray as ar
import numpy as np
import quimb.tensor as qtn
from quimb.tensor.tn1d.core import TensorNetwork1DVector


@lru_cache(maxsize=16)
def _hermitian_basis(dim):
    """Hilbert–Schmidt orthonormal basis, starting with I / sqrt(dim)."""
    matrices = [np.eye(dim, dtype=complex) / sqrt(dim)]
    for index in range(1, dim):
        diagonal = np.zeros(dim, dtype=complex)
        diagonal[:index] = 1
        diagonal[index] = -index
        matrices.append(np.diag(diagonal) / sqrt(index * (index + 1)))
    for row in range(dim):
        for col in range(row + 1, dim):
            matrix = np.zeros((dim, dim), dtype=complex)
            matrix[row, col] = 1 / sqrt(2)
            matrices.extend((matrix + matrix.T, 1j * (matrix.T - matrix)))
    return np.stack(matrices)


def _operator_vectors(state, step, operators, dimensions, convert, *, previous=False, gates=None):
    """Represent a lazy conjugation target and its observables in one basis."""
    bases_by_dim = {dim: convert(_hermitian_basis(dim)) for dim in set(dimensions)}
    bases = tuple(bases_by_dim[dim] for dim in dimensions)
    if step is None:
        target = state
    else:
        adjoint = step.H.partial_transpose(range(step.L))
        target = step.apply(state, contract=False).apply(adjoint, contract=False)
    if gates:
        from ..operators.circuit_lightcone import _apply_density_gate, _convert_gate, _density_gate_factors

        backend = ar.infer_backend(state.tensors[0].data)
        target = state.copy()
        converted = ((_convert_gate(array, backend, convert), sites) for array, sites in gates)
        for gate in _density_gate_factors(converted, state.site_tag_id):
            _apply_density_gate(target, gate)

    # The physical coordinate names must match across all overlap layers.
    networks = (state, target, *operators)
    site_ind_id = "_densityfit{}"
    while any(site_ind_id.format(site) in network.ind_map
              for network in networks for site in range(state.L)):
        site_ind_id = "_" + site_ind_id

    def vectorize(operator):
        vector = operator.copy()
        for site, basis in enumerate(bases):
            vector.add_tensor(qtn.Tensor(
                basis.conj(),
                inds=(site_ind_id.format(site), operator.upper_ind(site), operator.lower_ind(site)),
                tags=operator.site_tag(site),
            ))
        return vector.view_as_(TensorNetwork1DVector, L=state.L,
                               site_tag_id=state.site_tag_id, site_ind_id=site_ind_id)

    return vectorize(target), tuple(map(vectorize, operators)), bases, vectorize(state) if previous else None


def _site_array(vector, site):
    left = qtn.bonds(vector[site - 1], vector[site]) if site else ()
    right = qtn.bonds(vector[site], vector[site + 1]) if site < vector.L - 1 else ()
    inds = (*left, *right, vector.site_ind(site))
    data = vector[site].transpose(*inds).data
    return data.reshape((vector.ind_size(next(iter(left))) if left else 1,
                         vector.ind_size(next(iter(right))) if right else 1,
                         data.shape[-1]))


def _density_window_transfers(gates, state, basis, optimize):
    """Represent gate conjugation as a real MPO on Hermitian coefficients."""
    from ..operators.circuit_lightcone import _density_gate_factors

    for sites, ket, _, _, _ in _density_gate_factors(gates, state.site_tag_id):
        bra_basis = basis.conj()
        if len(sites) == 1:
            site = sites[0]
            data = ket[site].transpose(ket.upper_ind(site), ket.lower_ind(site)).data
            yield ar.do("einsum", "oi,pj,aop,bij->ab", data, data.conj(), bra_basis, basis).real, sites
            continue
        cores = []
        for pos, site in enumerate(sites):
            core = ket[site]
            left_bonds = tuple(qtn.bonds(ket[sites[pos - 1]], core)) if pos else ()
            right_bonds = tuple(qtn.bonds(core, ket[sites[pos + 1]])) if pos < len(sites) - 1 else ()
            data = core.transpose(*left_bonds, *right_bonds, ket.upper_ind(site), ket.lower_ind(site)).data
            left = core.ind_size(left_bonds[0]) if left_bonds else 1
            right = core.ind_size(right_bonds[0]) if right_bonds else 1
            data = data.reshape(left, right, 2, 2)
            double = ar.do("einsum", "lroi,mspj,aop,bij->lmrsab",
                           data, data.conj(), bra_basis, basis)
            cores.append(double.reshape(left**2, right**2, 16))
        cores[0], cores[-1] = cores[0][0], cores[-1][:, 0]
        vector = qtn.MatrixProductState(cores, shape="lrp")
        # The complete transfer is real. A factor's QR gauge can be complex.
        real = _real_mpo_guess(vector, vector.max_bond(), optimize)
        real.permute_arrays("lrp")
        arrays = tuple(real[i].data.reshape(*real[i].shape[:-1], 4, 4) for i in range(real.L))
        yield qtn.MatrixProductOperator(arrays, sites=sites, L=state.L, site_tag_id=state.site_tag_id), sites


def _real_mpo_guess(guess, max_bond, optimize):
    """Take the real part of the full coefficient vector at bounded rank."""
    if guess.L == 1:
        guess.apply_to_arrays(lambda array: array.real)
        return guess
    if not ar.get_dtype_name(guess[0].data).startswith("complex") and (guess.max_bond() or 1) <= max_bond:
        return guess

    # A complex gauge may have imaginary cores even for a Hermitian operator.
    # Lift the complex bond maps to real 2×2 blocks before selecting Re globally.
    cores = []
    for site in range(guess.L):
        array = _site_array(guess, site)
        real, imag = array.real, array.imag
        top = ar.do("concatenate", (real, -imag), axis=1)
        bottom = ar.do("concatenate", (imag, real), axis=1)
        cores.append(ar.do("concatenate", (top, bottom), axis=0))
    cores[0], cores[-1] = cores[0][0], cores[-1][:, 0]
    real_guess = qtn.MatrixProductState(cores, shape="lrp", site_tag_id=guess.site_tag_id,
                                        site_ind_id=guess.site_ind_id)
    return qtn.tensor_network_1d_compress(
        real_guess, method="direct", max_bond=max_bond, cutoff=0.0, optimize=optimize,
    )


def _dmt_density_guess(target, max_bond, regions, optimize, options):
    """Form the exact chain before applying protected truncation in real coordinates."""
    from ..operators.mpo_dmt import _compress_hermitian_dmt_cores

    if len({target.ind_size(ix) for ix in target.site_inds}) != 1:
        raise ValueError("initial_guess='dmt' requires uniform local operator dimensions.")
    if target.L == 1:
        exact = target.copy()
        exact.contract_tags_(exact.site_tag(0), optimize=optimize)
    else:
        exact = qtn.tensor_network_1d_compress(
            target, method="direct", max_bond=None, cutoff=0., optimize=optimize,
        )
    exact.view_as_(qtn.MatrixProductState, L=target.L, cyclic=False,
                   site_tag_id=target.site_tag_id, site_ind_id=target.site_ind_id)
    if exact.exponent:
        exact.distribute_exponent()
    # For Hermitian targets the exact operator Schmidt ranks already suffice
    # for real coordinates. Remove the complex gauge before the protected SVD.
    real = _real_mpo_guess(exact, exact.max_bond() or 1, optimize)
    cores = tuple(_site_array(real, i) for i in range(real.L))
    # This layer owns the physical coefficient basis; the operator compressor
    # needs it to contract supplied observable MPOs without a fitting import.
    dimension = isqrt(cores[0].shape[-1])
    cores, report = _compress_hermitian_dmt_cores(
        cores, max_bond=max_bond, regions=regions, _observable_basis=_hermitian_basis(dimension), **options,
    )
    if real.L == 1:
        arrays = (cores[0][0, 0],)
    else:
        arrays = (cores[0][0], *cores[1:-1], cores[-1][:, 0])
    guess = qtn.MatrixProductState(arrays, shape="lrp", site_tag_id=target.site_tag_id,
                                   site_ind_id=target.site_ind_id)
    return guess, report


def _restore_mpo(vector, source, bases):
    """Expand the real fitted coefficients without increasing the MPO rank."""
    cores = []
    for site, basis in enumerate(bases):
        coefficients = ar.do("astype", _site_array(vector, site), ar.get_dtype_name(basis))
        cores.append(ar.do("tensordot", coefficients, basis, axes=((2,), (0,))))
    if source.L == 1:
        cores[0] = cores[0][0, 0]
    else:
        cores[0], cores[-1] = cores[0][0], cores[-1][:, 0]
    result = qtn.MatrixProductOperator(
        cores, shape="lrud", site_tag_id=source.site_tag_id,
        upper_ind_id=source.upper_ind_id, lower_ind_id=source.lower_ind_id,
    )
    for site in range(source.L):
        result[site].modify(tags=source[site].tags)
    return result


def _rdm_coordinates(matrices, dimensions, bases):
    """Transform a batch of RDMs to products of local Hermitian coordinates."""
    width = len(dimensions)
    batch = matrices.shape[0]
    order = (0, *(axis for i in range(1, width + 1) for axis in (i, i + width)))
    coefficients = ar.do("transpose", matrices.reshape(batch, *dimensions, *dimensions), order)
    coefficients = coefficients.reshape(batch, *(dim**2 for dim in dimensions))
    for axis, (dim, basis) in enumerate(zip(dimensions, bases), start=1):
        basis = basis.conj().reshape(dim**2, dim**2)
        transformed = ar.do("tensordot", basis, coefficients, axes=((1,), (axis,)))
        coefficients = ar.do("moveaxis", transformed, 0, axis)
    return coefficients.real


def _batched_qubit_mpo_densities(state, patches, _optimize):
    """Read many patches exactly from fixed-rank, one-core JAX MPO coordinates."""
    import jax
    import jax.numpy as jnp
    from jax import lax

    cores = [_site_array(state, site) for site in range(state.L)]
    rank = max(max(core.shape[:2]) for core in cores)
    cores = jnp.stack([jnp.pad(core, ((0, rank - core.shape[0]), (0, rank - core.shape[1]), (0, 0)))
                       for core in cores])

    # gaps[a, b] contracts the identity coordinates at sites in [a, b).
    def intervals(start):
        def extend(product, item):
            site, core = item
            updated = lax.cond(site < start, lambda: product, lambda: product @ core)
            return updated, product

        final, products = lax.scan(extend, jnp.eye(rank, dtype=cores.dtype),
                                   (jnp.arange(state.L), cores[..., 0]))
        return jnp.concatenate((products, final[None]), axis=0)

    gaps = jax.vmap(intervals)(jnp.arange(state.L + 1))
    identity = gaps[0, state.L, 0, 0].real
    trace = identity * 2 ** (state.L / 2)

    def panel(patch):
        first = patch[0]
        value = jnp.einsum("a,abp->pb", gaps[0, first, 0], cores[first])
        for previous, site in zip(patch[:-1], patch[1:]):
            value = jnp.einsum("...a,abp->...pb", value @ gaps[previous + 1, site], cores[site])
        value = value @ gaps[patch[-1] + 1, state.L, :, 0]
        return value.real / (identity * 2 ** (len(patch) / 2))

    panels = [None] * len(patches)
    by_width = defaultdict(list)
    for index, patch in enumerate(patches):
        ordered = tuple(sorted(patch))
        order = tuple(ordered.index(i) for i in patch)
        by_width[len(patch)].append((index, ordered, order))
    for group in by_width.values():
        indices, supports, orders = zip(*group)
        values = lax.map(panel, jnp.asarray(supports), batch_size=4)
        for i, (index, order) in enumerate(zip(indices, orders)):
            panels[index] = values[i].transpose(order)
    return trace, tuple(panels)
