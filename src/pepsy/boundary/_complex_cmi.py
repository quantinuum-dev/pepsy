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


def _amplitude_scale(data, axes):
    magnitude = ar.do("abs", data)
    return ar.do("max", magnitude, axis=axes, keepdims=True) if axes else magnitude


def _rescale_projector_work(work, common, score):
    """Scale each shared assignment independently before squaring amplitudes."""
    scaled = work.copy()
    log_scale = None
    for tensor in scaled.tensors:
        if not tensor.size:
            continue
        # Only common indices are fixed in the Gram contraction. Scaling
        # other legs separately would change the leading Schmidt vector.
        fixed = tuple(ix for ix in common if tensor.inds.count(ix) == 1)
        axes = tuple(i for i, ix in enumerate(tensor.inds) if ix not in fixed)
        scale = _amplitude_scale(tensor.data, axes)
        tensor.modify(data=divide_positive(tensor.data, scale))
        if score and fixed:
            # Align partial sets of shared legs, including the batch axis.
            # Use logs so neither products of scales nor their squares overflow.
            order = tuple(tensor.inds.index(ix) for ix in fixed) + axes
            shape = tuple(tensor.ind_size(ix) if ix in fixed else 1 for ix in common)
            scale = ar.do("reshape", ar.do("transpose", scale, order), shape)
            term = ar.do("log", ar.do("where", scale > 0, scale, 1))
            log_scale = term if log_scale is None else log_scale + term
    return scaled, log_scale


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


def _quantum_cmi(spectrum, num_lanes, log_scale):
    """Twice the average Schmidt entropy at fixed shared coordinates."""
    shape = (num_lanes, -1, spectrum.shape[-1])
    if log_scale is None:
        weights = ar.do("reshape", spectrum, shape)
        weights = ar.do("where", weights > 0, weights, 0)
        weights = divide_positive(weights, ar.do("max", weights, axis=(1, 2), keepdims=True))
    else:
        # The projector is invariant under scaling. The probability of
        # each shared assignment must still use its original squared norm.
        positive = spectrum > 0
        logs = ar.do("log", ar.do("where", positive, spectrum, 1)) + 2 * log_scale[..., None]
        logs = ar.do("reshape", ar.do("where", positive, logs, -np.inf), shape)
        peak = ar.do("max", logs, axis=(1, 2), keepdims=True)
        weights = ar.do("exp", logs - ar.do("where", ar.do("isfinite", peak), peak, 0))
    joint = divide_positive(weights, ar.do("sum", weights, axis=(1, 2), keepdims=True))
    shared = ar.do("sum", joint, axis=-1, keepdims=True)
    probability = divide_positive(joint, shared)
    log_probability = ar.do("log", ar.do("where", probability > 0, probability, 1))
    return -2 * ar.do("sum", joint * log_probability, axis=(1, 2))


def complex_projector(work, cover, marginals, batch_ind, *, score):
    basis, common, summed = cover
    scaled, log_scale = _rescale_projector_work(work, common, score)
    gram = _gram(scaled, basis, common, summed, marginals)
    common_shape = tuple(work.ind_size(ix) for ix in common)
    basis_shape = tuple(work.ind_size(ix) for ix in basis)
    dim = prod(basis_shape)
    matrix = ar.do("reshape", gram, (*common_shape, dim, dim))
    spectrum, vectors = ar.do("linalg.eigh", matrix)
    basis_vector = ar.do("reshape", vectors[..., -1], (*common_shape, *basis_shape))
    info = None
    if score:
        info = _quantum_cmi(spectrum, work.ind_size(batch_ind) if batch_ind is not None else 1, log_scale)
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
    scaled = divide_positive(amplitude, _amplitude_scale(amplitude, axes))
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
