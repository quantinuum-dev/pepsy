"""Phase-sensitive conditional projections for dense amplitude frontiers."""

from math import prod

import autoray as ar
import numpy as np
import quimb.tensor as qtn


def complex_cmi_dtype(tensors):
    """Find a common complex precision when the network contains amplitudes."""
    names = {ar.get_dtype_name(tensor.data) for tensor in tensors}
    if not any(name.startswith("complex") for name in names):
        return None
    return np.result_type(*(name for name in names if name.startswith(("float", "complex")))).name


def cast_complex_network(tn, dtype):
    if any(ar.get_dtype_name(tensor.data) != dtype for tensor in tn.tensors):
        tn = tn.copy()
        tn.apply_to_arrays(lambda array: ar.astype(array, dtype))
    return tn


def divide_positive(values, denominator, *, fallback=0):
    positive = denominator > 0
    return ar.do("where", positive,
                 values / ar.do("where", positive, denominator, 1), fallback)


def orient_complex_cover(tn, cover):
    """Use the smaller exclusive space for the Hermitian reduction."""
    left, common, right = cover
    if prod(map(tn.ind_size, left)) > prod(map(tn.ind_size, right)):
        return right, common, left
    return cover


def _rescale_amplitudes(data, axes):
    if not prod(data.shape):
        return data
    magnitude = ar.do("abs", data)
    scale = ar.do("max", magnitude, axis=axes, keepdims=True) if axes else magnitude
    return divide_positive(data, scale)


def rescale_projector_work(work, batch_ind):
    """Keep squared amplitudes in range without changing Schmidt projectors."""
    scaled = work.copy()
    for tensor in scaled.tensors:
        axes = tuple(axis for axis, ix in enumerate(tensor.inds) if batch_ind is None or ix != batch_ind)
        tensor.modify(data=_rescale_amplitudes(tensor.data, axes))
    return scaled


def _gram(work, basis, common, summed, marginals):
    """Contract A A† for each fixed common index without forming A."""
    shared = set(common + summed)
    occupied = set(work.ind_map)
    labels = {}
    for ix in work.ind_map:
        if ix not in shared:
            label = f"_patch_cmi_bra_{len(labels)}"
            while label in occupied:
                label += "_"
            labels[ix] = label
            occupied.add(label)
    bra = work.conj().reindex_(labels)
    doubled = work.combine(bra, virtual=True, check_collisions=False)
    inds = common + basis + tuple(labels[ix] for ix in basis)
    return marginals(doubled, (inds,))[inds]


def _quantum_cmi(spectrum, num_lanes):
    """Twice the average Schmidt entropy at fixed shared coordinates."""
    weights = ar.do("reshape", spectrum, (num_lanes, -1, spectrum.shape[-1]))
    weights = ar.do("where", weights > 0, weights, 0)
    weights = divide_positive(weights, ar.do("max", weights, axis=(1, 2), keepdims=True))
    joint = divide_positive(weights, ar.do("sum", weights, axis=(1, 2), keepdims=True))
    shared = ar.do("sum", joint, axis=-1, keepdims=True)
    probability = divide_positive(joint, shared)
    log_probability = ar.do("log", ar.do("where", probability > 0, probability, 1))
    return -2 * ar.do("sum", joint * log_probability, axis=(1, 2))


def complex_projector(work, cover, marginals, batch_ind, *, score):
    basis, common, summed = cover
    gram = _gram(work, basis, common, summed, marginals)
    common_shape = tuple(work.ind_size(ix) for ix in common)
    basis_shape = tuple(work.ind_size(ix) for ix in basis)
    dim = prod(basis_shape)
    matrix = ar.do("reshape", gram, (*common_shape, dim, dim))
    spectrum, vectors = ar.do("linalg.eigh", matrix)
    basis_vector = ar.do("reshape", vectors[..., -1], (*common_shape, *basis_shape))
    info = None
    if score:
        info = _quantum_cmi(spectrum, work.ind_size(batch_ind) if batch_ind is not None else 1)
    return qtn.Tensor(basis_vector, inds=common + basis), info


def close_complex_boundary(work, cover, projector, support, marginals, validate):
    basis, common, summed = cover
    projected = work.combine(qtn.TensorNetwork((projector.conj(),)), virtual=True, check_collisions=False)
    inds = common + summed
    amplitude = marginals(projected, (inds,))[inds]
    factors = qtn.TensorNetwork((projector, qtn.Tensor(amplitude, inds=inds)))
    if support is None:
        return factors

    # A support mask can remove some of the retained amplitude. Preserve its
    # squared norm at each shared coordinate using a real positive multiplier.
    axes = tuple(range(len(common), len(inds)))
    scaled = _rescale_amplitudes(amplitude, axes)
    masked = qtn.TensorNetwork((projector, qtn.Tensor(scaled, inds=inds)))
    masked = masked.combine(support, virtual=True, check_collisions=False)
    mass = ar.do("abs", scaled) ** 2
    if summed:
        mass = ar.do("sum", mass, axis=tuple(range(len(common), len(inds))))
    current = ar.do("real", _gram(masked, (), common, basis + summed, marginals))
    if validate and bool(ar.do("to_numpy", ar.do("any", (mass > 0) & (current <= 0)))):
        raise ValueError("Boundary support removed a positive shared squared norm")
    scale = ar.do("sqrt", divide_positive(mass, current))
    scale = ar.astype(scale, ar.get_dtype_name(amplitude))
    factors = factors.combine(support, virtual=True, check_collisions=False)
    return factors.combine(qtn.TensorNetwork((qtn.Tensor(scale, inds=common),)),
                           virtual=True, check_collisions=False)
