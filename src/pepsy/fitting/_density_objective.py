"""Normalized tensor-network readouts and differentiable DensityFit objectives."""

from functools import lru_cache
from hashlib import blake2b
from itertools import product
from math import prod, sqrt
from threading import Lock

import autoray as ar
import quimb.tensor as qtn


_RDM_RESIDUAL_BLOCK_ELEMENTS = 4096
_DIAGONAL_GATE_TAGS = {(i, j): f"__PEPSY_DMT_DIAGONAL_{i}{j}" for i, j in ((0, 1), (1, 2))}
_DIAGONAL_COPY_TAG = "__PEPSY_DMT_DIAGONAL_COPY"
_GATE_EQUAL_AXES = {tag: axes for axes, tag in _DIAGONAL_GATE_TAGS.items()}
_GATE_EQUAL_AXES[_DIAGONAL_COPY_TAG] = (0, 1, 2)
_GATE_STRUCTURE_TAGS = frozenset(_GATE_EQUAL_AXES)


@lru_cache(maxsize=256)
def _simplify_gate_indices(gates, index_count):
    """Identify spin indices constrained to be equal by fixed gate factors."""
    parents = list(range(index_count))

    def root(index):
        while parents[index] != index:
            index = parents[index]
        return index

    for tag, inds in gates:
        first, *rest = (inds[axis] for axis in _GATE_EQUAL_AXES[tag])
        first = root(first)
        for index in rest:
            parents[root(index)] = first

    return tuple((i, rep) for i, rep in enumerate(map(root, range(index_count))) if i != rep)


def _closed_scalar_network(network):
    """Apply cached diagonal gate reductions to a closed scalar network."""
    marked = tuple((tag, tid) for tag in _GATE_EQUAL_AXES for tid in network.tag_map.get(tag, ()))
    if not marked:
        return network.squeeze()

    # The cache describes the gate topology independently of Quimb's index
    # names and the current MPS values, including during a JIT trace.
    labels = {}
    gates = tuple((tag, tuple(labels.setdefault(ix, len(labels)) for ix in network.tensor_map[tid].inds))
                  for tag, tid in marked)
    names = tuple(labels)
    merges = _simplify_gate_indices(gates, len(names))
    reduced = network.reindex({names[i]: names[j] for i, j in merges})
    # After diagonal reduction the COPY factors are all-ones vectors along
    # spin indices that are already carried by the state and phase tensors.
    for tid in network.tag_map.get(_DIAGONAL_COPY_TAG, ()):
        reduced.pop_tensor(tid)
    for tensor in reduced:
        tensor.collapse_repeated_()
    return reduced.squeeze_()


def _window_environments(network, patches, optimize, *, normalization=None):
    if not patches:
        # Product-state layers can leave hundreds of size-one ports. Remove
        # them before planning so harmless unit axes cannot hit backend ndim limits.
        if normalization is None:
            normalization = _closed_scalar_network(network).contract(all, optimize=optimize, output_inds=()).real
        return {}, {}, normalization
    if normalization is None:
        left = network.compute_left_environments(optimize=optimize) if network.L > 1 else {}
    else:
        # A shared norm removes the need to sweep past the last requested left boundary.
        left = {}
        for site in range(max(map(min, patches))):
            window = network.select(site)
            if site:
                window |= left[site]
            left[site + 1] = window.contract(all, optimize=optimize, drop_tags=True)
    # Quimb's right sweep does not forward the optimizer on every bond.
    # Stop once the right environment of the earliest patch end is ready.
    right = {}
    for site in range(network.L - 1, min(map(max, patches)), -1):
        window = network.select(network.site_tag(site))
        if site in right:
            window |= right[site]
        right[site - 1] = window.contract(all, optimize=optimize, drop_tags=True)
    if normalization is None:
        last = network.select(network.site_tag(network.L - 1))
        if network.L > 1:
            last |= left[network.L - 1]
        normalization = last.contract(all, optimize=optimize).real
    return left, right, normalization


@lru_cache(maxsize=128)
def _chain_norm_path(length):
    path = [(0, 1)]
    for remaining in range(2 * (length - 1), 0, -2):
        # The left environment is last. Absorb the ket, then the bra.
        path.extend(((0, remaining), (0, remaining - 1)))
    return tuple(path)


def _has_chain_norm(state):
    return isinstance(state, qtn.MatrixProductState) and not state.cyclic and state.num_tensors == state.L


def _chain_norm_network(state, *, scale=None):
    """Build an open MPS norm with its fixed left-to-right path."""
    norm, ket, bra = state.make_norm(layer_tags=None, return_all=True)
    if scale is not None:
        for tensor in (ket[0], bra[0]):
            tensor.modify(data=tensor.data / scale)
    ordered = qtn.TensorNetwork(tuple(t for i in range(state.L) for t in (ket[i], bra[i])))
    ordered.exponent = norm.exponent
    return ordered.squeeze(), _chain_norm_path(state.L)


def _norm_and_densities(state, patches, optimize):
    """Contract normalized RDMs while keeping the state layers separate."""
    if not patches and _has_chain_norm(state):
        network, path = _chain_norm_network(state)
        return network.contract(all, optimize=path).real, ()
    bra_tag = qtn.rand_uuid()
    norm = state.make_norm(mangle_append=True, layer_tags=(qtn.rand_uuid(), bra_tag))
    return _overlap_and_densities(norm, state, patches, optimize, bra_tag, normalize=True)


def _overlap_and_densities(overlap, state, patches, optimize, bra_tag, *, normalize=False):
    """Read patch matrices from a ket and bra with aligned sites."""
    left, right, scalar = _window_environments(overlap, patches, optimize)

    densities = []
    for patch in patches:
        start, stop = min(patch), max(patch)
        ket_inds = tuple(state.site_ind(i) for i in patch)
        bra_inds = tuple(qtn.rand_uuid() for _ in patch)
        window = overlap.select(state.site_tags[start:stop + 1], which="any", virtual=False)
        window.select(bra_tag).reindex_(dict(zip(ket_inds, bra_inds)))
        if start:
            window |= left[start]
        if stop < state.L - 1:
            window |= right[stop]
        matrix = window.contract(all, output_inds=ket_inds + bra_inds, optimize=optimize).data
        dim = prod(state.ind_size(ix) for ix in ket_inds)
        matrix = matrix.reshape((dim, dim))
        densities.append(matrix / scalar if normalize else matrix)
    return scalar, tuple(densities)


def _select_identity_coordinates(network, physical):
    """Trace physical coefficient legs using ordinary backend indexing."""
    selected = frozenset(physical)
    tensors = {tid for ix in selected for tid in network.ind_map[ix]}
    for tid in tensors:
        tensor = network.tensor_map[tid]
        # Autoray's lazy Torch take does not implement Quimb's axis keyword.
        indices = tuple(0 if ix in selected else slice(None) for ix in tensor.inds)
        outer = tuple(ix for ix in tensor.inds if ix not in selected)
        tensor.modify(data=tensor.data[indices], inds=outer, left_inds=None)


class _ReplicaWindows:
    """A layered norm and the traced exteriors of its patch windows."""

    def __init__(self, network, left, right, norm, site_inds, layer_tags):
        self.network = network
        self.left = left
        self.right = right
        self.norm = norm
        self.site_inds = site_inds
        self.layer_tags = layer_tags

    @classmethod
    def from_state(cls, state, patches, optimize, *, density_mpo=False, normalization=None):
        if density_mpo:
            layer_tags = None
            network = state
            traced = state.copy()
            _select_identity_coordinates(traced, state.site_inds)
            left, right, identity = _window_environments(traced, patches, optimize)
            norm = identity * prod(sqrt(sqrt(state.ind_size(ix))) for ix in state.site_inds)
        else:
            layer_tags = (qtn.rand_uuid(), qtn.rand_uuid())
            network = state.make_norm(mangle_append=True, layer_tags=layer_tags)
            left, right, norm = _window_environments(network, patches, optimize, normalization=normalization)
        starts, stops = sorted(set(map(min, patches))), sorted(set(map(max, patches)))
        left = {i: left[i] for i in starts if i}
        right = {i: right[i] for i in stops if i < state.L - 1}
        # A contracted exterior no longer has the original gate axes.
        for exterior in (*left.values(), *right.values()):
            exterior.drop_tags(_GATE_STRUCTURE_TAGS)
        return cls(network, left, right, norm, state.site_inds, layer_tags)

    def window(self, patch):
        start, stop = min(patch), max(patch)
        tags = self.network.site_tags[start:stop + 1]
        window = self.network.select(tags, which="any", virtual=False)
        physical = tuple(self.site_inds[i] for i in patch)
        if self.layer_tags is None:
            # Retain the Hermitian coefficient ports of the patch. In the
            # exterior, tracing selects each normalized identity coordinate.
            kept = set(patch)
            _select_identity_coordinates(window, (self.site_inds[i] for i in range(start, stop + 1) if i not in kept))
            factor = prod(sqrt(sqrt(self.network.ind_size(ix)))
                          for i, ix in enumerate(self.site_inds) if i not in kept)
            core = window.select_tensors(tags[0])[0]
            core.modify(data=core.data * (factor / self.norm))
            if start:
                window |= self.left[start]
            if stop in self.right:
                window |= self.right[stop]
            return window, physical, None

        ket_tag, bra_tag = self.layer_tags
        # Normalize each copy before contracting its second moment.
        if start:
            exterior = self.left[start].copy()
            exterior.modify(data=exterior.data / self.norm)
            window |= exterior
        else:
            scale = ar.do("sqrt", self.norm)
            for tag in (ket_tag, bra_tag):
                tensor = window.select((tags[0], tag)).tensors[0]
                tensor.modify(data=tensor.data / scale)
        if stop in self.right:
            window |= self.right[stop]
        return window, physical, bra_tag

    def pack(self):
        # Only the layout lives in the cached loss. Every fit supplies its
        # own target cores, traced exteriors, norm and purities as arguments.
        left_sites, right_sites = tuple(self.left), tuple(self.right)
        pieces = (self.network, *self.left.values(), *self.right.values())
        arrays, skeletons = zip(*(qtn.pack(piece) for piece in pieces))
        site_inds, layer_tags = self.site_inds, self.layer_tags
        split = len(left_sites)

        def unpack(params, norm):
            network, *exteriors = (qtn.unpack(raw, shell) for raw, shell in zip(params, skeletons))
            return _ReplicaWindows(network, dict(zip(left_sites, exteriors[:split])),
                                   dict(zip(right_sites, exteriors[split:])), norm, site_inds, layer_tags)

        return arrays, unpack


class _ReplicaWindowGroups:
    """Share traced environments among patches with the same active gates."""

    def __init__(self, groups):
        self.groups = groups
        self.by_patch = {patch: windows for patches, windows in groups for patch in patches}
        self.norm = tuple(windows.norm for _, windows in groups)

    @classmethod
    def from_states(cls, groups, optimize, *, density_mpo, normalization=None):
        return cls(tuple((patches, _ReplicaWindows.from_state(state, patches, optimize, density_mpo=density_mpo,
                                                              normalization=normalization))
                         for patches, state in groups))

    def window(self, patch):
        return self.by_patch[patch].window(patch)

    def pack(self):
        patches = tuple(patches for patches, _ in self.groups)
        arrays, unpackers = zip(*(windows.pack() for _, windows in self.groups))

        def unpack(params, norms):
            return _ReplicaWindowGroups(tuple((group, rebuild(values, norm))
                                              for group, rebuild, values, norm in
                                              zip(patches, unpackers, params, norms, strict=True)))

        return arrays, unpack


def _swap_replica_windows(first, second):
    """Join the physical ports of two patch networks for a product trace."""
    a, a_physical, a_bra = first
    b, b_physical, b_bra = second
    if a_bra is None:
        # A Hilbert–Schmidt product in Hermitian coordinates joins just the
        # coefficient ports. All virtual and traced indices stay independent.
        fresh = {ix: qtn.rand_uuid() for ix in b.ind_map}
        fresh.update(zip(b_physical, a_physical))
        return a, b.reindex(fresh)
    fresh = {ix: qtn.rand_uuid() for ix in b.ind_map}
    a = a.copy()
    b = b.reindex(fresh)
    swapped = dict(zip(a_physical, (fresh[ix] for ix in b_physical)))
    a.select(a_bra).reindex_(swapped)
    b.select(b_bra).reindex_({right: left for left, right in swapped.items()})
    return a, b


def _replica_trace(first, second, optimize):
    """Trace the product of two patches by swapping their bra connections."""
    a, b = _swap_replica_windows(first, second)
    return _closed_scalar_network(a | b).contract(all, optimize=optimize, output_inds=()).real


def _replica_traces(pairs, optimize, plans):
    """Map matching closed replica networks over one scalar Cotengra path."""
    if len(pairs) < 2:
        return tuple(_replica_trace(first, second, optimize) for first, second in pairs)
    sample = pairs[0][0][0].tensors[0].data
    backend = ar.infer_backend(sample)
    traced_torch = backend == "autoray.lazy" and sample.backend == "torch"
    if backend not in ("torch", "jax") and not traced_torch:
        return tuple(_replica_trace(first, second, optimize) for first, second in pairs)
    from cotengra import array_contract_tree

    groups = {}
    for index, (first, second) in enumerate(pairs):
        a, b = _swap_replica_windows(first, second)
        # Squeeze only the closed evaluation network. Open replica windows
        # also feed DMRG gradients, whose active-core axes must stay intact.
        network = _closed_scalar_network(a | b)
        tensors = network.tensors
        labels = {}
        inputs = tuple(tuple(labels.setdefault(ix, len(labels)) for ix in t.inds) for t in tensors)
        shapes = tuple(t.shape for t in tensors)
        groups.setdefault((inputs, shapes), []).append((index, network, tuple(t.data for t in tensors)))

    values = [None] * len(pairs)
    for key, group in groups.items():
        if len(group) > 1 and key not in plans:
            inputs, shapes = key
            tree = array_contract_tree(inputs, (), shapes=shapes, optimize=optimize)
            # Bound the input stack and contraction workspace. Keep sliced
            # trees on their scalar path to preserve the planner's memory bound.
            elements = max(sum(map(prod, shapes)), tree.peak_size())
            limit = 1 if tree.sliced_inds else max(1, (1 << 20) // elements)
            plans[key] = tree, limit
        tree, limit = plans.get(key, (None, 1))
        for start in range(0, len(group), limit):
            chunk = group[start:start + limit]
            if len(chunk) == 1:
                index, network, _ = chunk[0]
                values[index] = network.contract(all, optimize=optimize, output_inds=()).real
                continue
            arrays = tuple(row[2] for row in chunk)
            results = _map_replica_expression(tree, arrays, backend)
            for slot, (index, _, _) in enumerate(chunk):
                values[index] = results[slot].real
    return tuple(values)


def _map_replica_expression(tree, arrays, backend):
    args, axes = [], []
    for column in zip(*arrays):
        if all(value is column[0] for value in column):
            args.append(column[0])
            axes.append(None)
        else:
            args.append(ar.do("stack", column, axis=0))
            axes.append(0)
    contract = tree.get_contractor()
    if all(axis is None for axis in axes):
        return (contract(*args),) * len(arrays)
    if backend == "jax":
        from jax import vmap

        return vmap(contract, in_axes=tuple(axes))(*args)

    from torch import vmap

    mapped = vmap(contract, in_dims=tuple(axes))
    if backend == "autoray.lazy":
        # Execute vmap on real Torch tensors when the traced closure runs.
        return args[0].to(mapped, args=tuple(args), deps=tuple(args), shape=(len(arrays),))
    return mapped(*args)


def _replica_purities(windows, patches, optimize):
    return tuple(_replica_trace(window, window, optimize) for window in map(windows.window, patches))


def _trace_and_densities(state, patches, optimize):
    """Trace identity coordinates and leave retained RDM coefficients open."""
    # A site has d**2 basis coefficients and Tr(B_0) = sqrt(d).
    factors = {ix: sqrt(sqrt(state.ind_size(ix))) for ix in state.site_inds}
    traced = state.isel(dict.fromkeys(factors, 0))
    left, right, identity = _window_environments(traced, patches, optimize)
    trace = identity * prod(factors.values())
    densities = []
    for patch in patches:
        start, stop = min(patch), max(patch)
        physical = tuple(state.site_ind(i) for i in patch)
        window = state.select(state.site_tags[start:stop + 1], which="any", virtual=False)
        window.isel_({state.site_ind(i): 0 for i in range(start, stop + 1) if i not in patch})
        if start:
            window |= left[start]
        if stop < state.L - 1:
            window |= right[stop]
        coefficients = window.contract(all, output_inds=physical, optimize=optimize).data.real
        # Identity is I / sqrt(d), so the trace factors on retained sites
        # are absent from the patch contraction but present in the norm.
        retained_factor = prod(factors[ix] for ix in physical)
        densities.append(coefficients / (identity * retained_factor))
    return trace, tuple(densities)


def _expectations(state, operators, norm_squared, optimize, references=None):
    references = (None,) * len(operators) if references is None else references
    return tuple(
        reference if reference is not None else
        state.gate_with_op_lazy(op).make_overlap(state, layer_tags=None)
        .contract(all, optimize=optimize) / norm_squared
        for op, reference in zip(operators, references)
    )


def _mpo_expectations(state, operators, trace, optimize, references=None):
    references = (None,) * len(operators) if references is None else references
    return tuple(
        reference if reference is not None else
        op.make_overlap(state, layer_tags=None).contract(all, optimize=optimize) / trace
        for op, reference in zip(operators, references)
    )


def _square_norm(array):
    return ar.do("sum", (ar.do("conj", array) * array).real)


def _patch_residual_squared(first, second, optimize):
    """Subtract normalized patch blocks before squaring to resolve small errors."""
    def opened(window):
        network, ket_inds, bra_tag = window
        if bra_tag is None:
            return network, ket_inds
        bra_inds = tuple(qtn.rand_uuid() for _ in ket_inds)
        network = network.copy()
        network.select(bra_tag).reindex_(dict(zip(ket_inds, bra_inds)))
        return network, ket_inds + bra_inds

    candidate, candidate_inds = opened(first)
    target, target_inds = opened(second)
    sample = candidate.tensors[0].data
    jax_backend = ar.infer_backend(sample) == "jax"
    output_shape = tuple(candidate.ind_size(ix) for ix in candidate_inds)
    block_size, split = 1, len(output_shape)
    for size in reversed(output_shape):
        if block_size * size > _RDM_RESIDUAL_BLOCK_ELEMENTS:
            break
        block_size *= size
        split -= 1

    def block_error(indices):
        if not jax_backend:
            # Size-one slices use ordinary indexing in Autoray's Torch trace.
            # Summing these selected axes recovers the same fixed block.
            indices = tuple(slice(index, index + 1) for index in indices)
        a = candidate.isel(dict(zip(candidate_inds[:split], indices))) if split else candidate
        b = target.isel(dict(zip(target_inds[:split], indices))) if split else target
        return _square_norm(
            a.contract(all, output_inds=candidate_inds[split:], optimize=optimize, preserve_tensor=True).data
            - b.contract(all, output_inds=target_inds[split:], optimize=optimize, preserve_tensor=True).data
        )

    if split == 0:
        return block_error(())
    sliced_shape = output_shape[:split]
    if jax_backend:
        from jax import lax

        strides = tuple(prod(sliced_shape[i + 1:]) for i in range(split))

        def accumulate(index, total):
            indices = tuple(index // stride % size for stride, size in zip(strides, sliced_shape))
            return total + block_error(indices)

        return lax.fori_loop(0, prod(sliced_shape), accumulate, ar.do("zeros_like", sample.real.reshape(-1)[0]))
    return sum(block_error(indices) for indices in product(*(range(size) for size in sliced_shape)))


def _trace_normalized_overlap(ket, bra, ket_trace, bra_trace, optimize):
    # Applying the scales to the copied layers keeps their raw second
    # moments from overflowing or underflowing before normalization.
    if ket is bra and ket_trace is bra_trace and _has_chain_norm(ket):
        network, path = _chain_norm_network(ket, scale=ket_trace)
        return network.contract(all, optimize=path).real
    network, ket_layer, bra_layer = ket.make_overlap(bra, layer_tags=None, return_all=True)
    for layer, trace in ((ket_layer, ket_trace), (bra_layer, bra_trace)):
        tensor = layer.tensors[0]
        tensor.modify(data=tensor.data / trace)
    return network.squeeze().contract(all, optimize=optimize).real


def _network_layout(network):
    """Identify tensor axes and topology independently of virtual bond names."""
    outer = tuple(sorted(network.outer_inds()))
    indices = {ix: i for i, ix in enumerate(outer)}
    layout_tags = set(network.site_tags) | _GATE_STRUCTURE_TAGS
    physical_formats = tuple(getattr(network, name, None) for name in (
        "site_ind_id", "upper_ind_id", "lower_ind_id",
    ))
    return (outer, network.site_tags, physical_formats), tuple(
        (tid, tensor.shape, str(tensor.data.dtype),
         tuple(indices.setdefault(ix, len(indices)) for ix in tensor.inds),
         tuple(tag for tag in tensor.tags if tag in layout_tags))
        for tid, tensor in network.tensor_map.items()
    )


def _contraction_layout(network):
    """Identify the ordered input terms of a scalar contraction path."""
    indices = {}
    terms = tuple((tensor.shape, tuple(indices.setdefault(ix, len(indices)) for ix in tensor.inds))
                  for tensor in network.tensors)
    return blake2b(repr(terms).encode("ascii"), digest_size=16).hexdigest()


def _read_target(target, operators, patches, optimize, references, density_mpo, read_densities, global_enabled=True):
    normalization, densities = read_densities(target, patches, optimize)
    if density_mpo:
        squared_norm = (_trace_normalized_overlap(target, target, normalization, normalization, optimize)
                        if global_enabled else 0.)
        values = _mpo_expectations(target, operators, normalization, optimize, references)
        return (normalization, squared_norm), densities, values
    return normalization, densities, _expectations(target, operators, normalization, optimize, references)


def _target_readout(target_skeleton, operator_skeletons, patches, optimize, density_mpo, read_densities,
                    global_enabled=True):
    def read(target_params, operator_params, references):
        target = qtn.unpack(target_params, target_skeleton)
        operators = tuple(qtn.unpack(arrays, skeleton) for arrays, skeleton in zip(
            operator_params, operator_skeletons,
        ))
        return _read_target(target, operators, patches, optimize, references, density_mpo, read_densities,
                            global_enabled)

    return read


def _trace_replica_loss(loss, params, data):
    """Trace a Torch contraction program with candidate and target inputs."""
    from autoray import lazy

    def variable(value):
        return None if value is None else lazy.Variable(getattr(value, "shape", ()), backend="torch")

    variables = ar.tree_map(variable, params)
    target_inputs = ar.tree_map(variable, data)
    with lazy.shared_intermediates():
        objective = loss(variables, *target_inputs)
    target_variables = tuple(x for x in ar.tree_iter(target_inputs) if x is not None)

    # Prepare target-only intermediates once per fit. The closure program
    # starts from those intermediates and evaluates the moving candidate.
    moving = set(ar.tree_iter(variables))
    fixed = set(target_variables)
    cut = {}
    replacements = {}

    def replace(value):
        return replacements.get(value, value) if isinstance(value, lazy.LazyArray) else value

    for node in lazy.ascend(objective):
        if any(dep in moving for dep in node.deps):
            moving.add(node)
            for dep in node.deps:
                if dep in fixed and dep.deps and dep not in cut:
                    cut[dep] = replacements[dep] = variable(dep)
            if any(dep in replacements for dep in node.deps):
                replacements[node] = node.to(
                    node.fn, args=ar.tree_map(replace, node.args), kwargs=ar.tree_map(replace, node.kwargs),
                    deps=tuple(map(replace, node.deps)),
                )
        elif any(dep in fixed for dep in node.deps):
            fixed.add(node)

    def output(array):
        return array

    # Keep the returned arrays live if one cut node also feeds another.
    prepare = lazy.Function(target_variables, tuple(node.to(output) for node in cut)) if cut else None
    program = lazy.Function((variables, target_variables, tuple(cut.values())), replace(objective))
    lock = Lock()

    def bind(current_data):
        targets = tuple(x for x in ar.tree_iter(current_data) if x is not None)
        with lock:
            prepared = prepare(targets) if prepare is not None else ()

        def evaluate(current_params):
            # Autoray's Function mutates its runtime locals during evaluation.
            with lock:
                return program(current_params, targets, prepared)

        return evaluate

    return bind


def _global_fidelity_kernel(candidate_skeleton, target_skeleton, optimize):
    """Inner product of two normalized MPSs projected off the same target."""
    def overlap(ket, bra):
        return ket.make_overlap(bra, layer_tags=None).contract(all, optimize=optimize)

    def kernel(left_params, right_params, target_params, target_norm, weight):
        left = qtn.unpack(left_params, candidate_skeleton)
        right = qtn.unpack(right_params, candidate_skeleton)
        target = qtn.unpack(target_params, target_skeleton)
        left_norm = ar.do("sqrt", overlap(left, left).real)
        right_norm = ar.do("sqrt", overlap(right, right).real)
        target_scale = ar.do("sqrt", target_norm)
        cross = overlap(left, right) / left_norm / right_norm
        left_amplitude = overlap(left, target) / left_norm / target_scale
        right_amplitude = overlap(target, right) / right_norm / target_scale
        return weight * (cross - left_amplitude * right_amplitude).real

    return kernel


def _rdm_kernel(candidate_skeleton, patches, optimize, read_densities):
    """Inner product for the mean of squared Frobenius patch errors."""
    def kernel(left_params, right_params):
        _, left = read_densities(qtn.unpack(left_params, candidate_skeleton), patches, optimize)
        _, right = read_densities(qtn.unpack(right_params, candidate_skeleton), patches, optimize)
        return sum((a.conj() * b).sum().real for a, b in zip(left, right)) / len(patches)

    return kernel


def _loss_parts(candidate_skeleton, target_skeleton, operator_skeletons, patches, refine_patches, optimize,
                local_first, density_constrained, constraint_count, density_mpo, read_densities,
                unpack_replica_target=None, *, individual_density_bounds=False, refine_fidelity=False,
                target_dtype=None, replica_dtype=None, operator_dtypes=(), overlap_path=None,
                report_observable_errors=False):
    all_patches = patches + refine_patches
    n_local = len(patches)
    replica_plans = {}
    overlap_optimize = optimize if overlap_path is None else overlap_path

    def mean_error(densities, target_densities):
        if hasattr(densities, "shape") and hasattr(target_densities, "shape"):
            error = _square_norm(densities - target_densities)
        elif target_skeleton is None and len(densities):
            delta = ar.do("concatenate", tuple((a - b).reshape(-1) for a, b in zip(densities, target_densities)))
            error = _square_norm(delta)
        else:
            error = sum(_square_norm(a - b) for a, b in zip(densities, target_densities))
        return error / max(1, len(densities))

    def patch_errors(candidate, active_patches, target_data, *, start=0, split=None):
        split = len(active_patches) if split is None else split
        if not active_patches:
            norm, _ = read_densities(candidate, (), optimize)
            return norm, 0., 0., ()
        if unpack_replica_target is None:
            norm, densities = read_densities(candidate, active_patches, optimize)
            references = target_data[start:start + len(active_patches)]
            if individual_density_bounds:
                errors = tuple(_square_norm(a - b) for a, b in zip(densities[:split], references[:split]))
                return norm, sum(errors) / max(1, split), mean_error(densities[split:], references[split:]), errors
            return norm, mean_error(densities[:split], references[:split]), mean_error(
                densities[split:], references[split:],
            ), ()

        target_arrays, target_norm, purities = target_data
        target = unpack_replica_target(target_arrays, target_norm)
        if density_mpo:
            # The layered target carries complex gate factors even though
            # the contracted Hermitian coefficients are real.
            candidate = candidate.copy()
            match_dtype(candidate, replica_dtype)
        fitted = _ReplicaWindows.from_state(candidate, active_patches, optimize, density_mpo=density_mpo)
        windows = tuple((fitted.window(patch), target.window(patch)) for patch in active_patches)
        # The difference of three purities loses small errors to cancellation.
        # Resolve the short patches used by hard or RDM-first bounds directly.
        bounded = split if start < n_local and (density_constrained or local_first) else 0
        errors = [_patch_residual_squared(w, ref, optimize) for w, ref in windows[:bounded]]
        traces = _replica_traces(tuple(pair for w, ref in windows[bounded:] for pair in ((w, w), (w, ref))),
                                 optimize, replica_plans)
        for i, purity in enumerate(purities[start + bounded:start + len(active_patches)]):
            error = purity + traces[2 * i] - 2 * traces[2 * i + 1]
            # Independent contractions can round an exactly zero error negative.
            errors.append(ar.do("clip", error, 0., None, like=error))
        return (fitted.norm, sum(errors[:split]) / max(1, split),
                sum(errors[split:]) / max(1, len(errors) - split),
                tuple(errors[:split]) if individual_density_bounds else ())

    def local_error(params, _target, _operators, _norm, patch_data, _values, _weight, _weights, _bounds,
                    _global_weight):
        candidate = qtn.unpack(params, candidate_skeleton)
        _, error, _, _ = patch_errors(candidate, patches, patch_data)
        return error

    def patch_constraint(index):
        def patch_error(params, _target, _operators, _norm, patch_data, _values,
                        _weight, _weights, _bounds, _global_weight):
            candidate = qtn.unpack(params, candidate_skeleton)
            _, error, _, _ = patch_errors(candidate, patches[index:index + 1], patch_data, start=index)
            return error

        return patch_error

    def match_dtype(candidate, dtype):
        # Capture the dtype before tracing. Torch contractions need a common
        # dtype even though the fit cores are real.
        candidate.apply_to_arrays(lambda array: ar.do("astype", array, dtype))

    def global_errors(candidate, target, norm, target_norm):
        if density_mpo:
            trace, squared_norm = target_norm
            candidate_squared = _trace_normalized_overlap(candidate, candidate, norm, norm, optimize)
            match_dtype(candidate, target_dtype)
            overlap = _trace_normalized_overlap(target, candidate, trace, norm, overlap_optimize)
            error = squared_norm + candidate_squared - 2 * overlap
            distance = ar.do("clip", error, 0., None, like=error)
            if refine_fidelity:
                amplitude = overlap / ar.do("sqrt", squared_norm) / ar.do("sqrt", candidate_squared)
                error = 1 - _square_norm(amplitude)
                return distance, ar.do("clip", error, 0., None, like=error)
            return distance, distance
        network = _closed_scalar_network(target.make_overlap(candidate, layer_tags=None))
        overlap = network.contract(all, optimize=overlap_optimize, output_inds=())
        # Take the ratio before squaring. Both norms and the overlap can be
        # finite even when the squared overlap or product of norms overflows.
        amplitude = overlap / (ar.do("sqrt", norm) * ar.do("sqrt", target_norm))
        error = 1 - _square_norm(amplitude)
        # Independent overlap and norm contractions can round the fidelity
        # above one, particularly for an already converged complex64 fit.
        error = ar.do("clip", error, 0., None, like=error)
        return error, error

    def measure(candidate, operator_params, norm, target_values, start, stop):
        if density_mpo and start < stop:
            match_dtype(candidate, operator_dtypes[start])
        operators = tuple(qtn.unpack(arrays, skeleton) for arrays, skeleton in zip(
            operator_params[start:stop], operator_skeletons[start:stop],
        ))
        expect = _mpo_expectations if density_mpo else _expectations
        values = expect(candidate, operators, norm, optimize)
        return tuple(_square_norm(value - reference) for value, reference in zip(values, target_values[start:stop]))

    def parts(params, target_params, operator_params, target_norm, patch_data, target_values,
              _density_weight, weights, _bounds, _global_weight):
        candidate = qtn.unpack(params, candidate_skeleton)
        norm, density_error, refinement_error, local_errors = patch_errors(
            candidate, all_patches, patch_data, split=n_local,
        )
        distance = global_refinement_error = 0.
        if target_skeleton is not None:
            target = qtn.unpack(target_params, target_skeleton)
            distance, global_refinement_error = global_errors(candidate, target, norm, target_norm)
        errors = measure(candidate, operator_params, norm, target_values, 0, len(operator_params))
        observable_error = sum(weight * error for weight, error in zip(weights, errors))
        terms = (distance, density_error, observable_error, norm, *errors[len(weights):])
        if individual_density_bounds:
            terms += (*local_errors, *errors[:len(weights)])
        if refine_patches:
            terms += (refinement_error,)
        elif refine_fidelity:
            terms += (global_refinement_error,)
        if report_observable_errors:
            terms += errors[:len(weights)]
        return terms

    def refine_score(terms, global_weight):
        if refine_patches:
            return terms[-1] + terms[2]
        return global_weight * terms[-1 if refine_fidelity else 0] + terms[2]

    def refine_loss(params, target_params, operator_params, target_norm, patch_data, target_values,
                    _density_weight, weights, _bounds, global_weight):
        candidate = qtn.unpack(params, candidate_skeleton)
        norm, score, _, _ = patch_errors(candidate, refine_patches, patch_data, start=n_local)
        if not refine_patches and target_skeleton is not None:
            target = qtn.unpack(target_params, target_skeleton)
            _, error = global_errors(candidate, target, norm, target_norm)
            score = global_weight * error
        errors = measure(candidate, operator_params, norm, target_values, 0, len(weights))
        return score + sum(weight * error for weight, error in zip(weights, errors))

    def expectation_constraint(offset):
        def expectation_error(params, _target, operator_params, _norm, _patch_data, target_values,
                              _density_weight, weights, _bounds, _global_weight):
            candidate = qtn.unpack(params, candidate_skeleton)
            norm, _ = read_densities(candidate, (), optimize)
            index = len(weights) + offset
            return measure(candidate, operator_params, norm, target_values, index, index + 1)[0]

        return expectation_error

    if density_constrained or constraint_count:
        def loss(params, _target, operator_params, _norm, patch_data, target_values,
                 _density_weight, weights, bounds, _global_weight):
            candidate = qtn.unpack(params, candidate_skeleton)
            norm, density_error, _, local_errors = patch_errors(
                candidate, patches if density_constrained else (), patch_data,
            )
            errors = measure(candidate, operator_params, norm, target_values, len(weights), len(operator_params))
            if individual_density_bounds:
                errors = (*local_errors, *errors)
            elif density_constrained:
                errors = (density_error, *errors)
            # Aim slightly inside the bounds so finite solver tolerances
            # can still produce a point that passes the exact checks below.
            return sum(ar.do("clip", error / limit - .95, 0., None, like=error) ** 2
                       for error, limit in zip(errors, bounds))
    elif local_first:
        def loss(params, *data):
            return data[5] * local_error(params, *data)
    else:
        def loss(params, target_params, operator_params, target_norm, patch_data, target_values,
                 density_weight, weights, bounds, global_weight, *, return_terms=False):
            terms = parts(
                params, target_params, operator_params, target_norm, patch_data, target_values,
                density_weight, weights, bounds, global_weight,
            )
            distance, density_error, observable_error = terms[:3]
            value = global_weight * distance + density_weight * density_error + observable_error
            return (value, terms) if return_terms else value

    if individual_density_bounds:
        density_constraints = tuple(patch_constraint(index) for index in range(n_local))
    else:
        density_constraints = (local_error,) if density_constrained else ()
    constraints = density_constraints + tuple(
        expectation_constraint(index) for index in range(constraint_count)
    )
    return parts, loss, local_error, refine_loss, refine_score, constraints
