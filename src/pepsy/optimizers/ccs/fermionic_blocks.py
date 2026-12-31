"""Group adjacent fermionic MPS sites using Symmray's graded tensor algebra."""

from collections import Counter
from functools import lru_cache

import autoray as ar
import quimb.tensor as qtn

from pepsy._internal.validation import normalize_integer, normalize_integer_tuple


_DEFAULT_ELEMENTS = 1 << 20


def _split_cost(length, cut, left, right, chi):
    """Dense SVD work proxy for an adjacent block pair before charge splitting."""

    def rank(position):
        return min(chi, 4 ** min(position, length - position))

    m = 4**left * rank(cut - left)
    n = 4**right * rank(cut + right)
    return m * n * min(m, n)


def _layout_cost(blocks, chi):
    length = blocks[-1][-1] + 1
    return sum(_split_cost(length, b[0], len(a), len(b), chi) for a, b in zip(blocks, blocks[1:]))


def _place_blocks(blocks, losses, max_elements, *, chi=None):
    """Minimize total pilot loss on exposed cuts for a fixed inventory of widths."""
    counts = Counter(map(len, blocks))
    widths = tuple(sorted(counts))
    length = len(losses) + 1
    before = sum(losses[b[-1]] for b in blocks[:-1])
    if len(widths) == 1 or before == 0:
        return blocks, before, before

    @lru_cache(None)
    def search(remaining, previous, budget):
        start = length - sum(w * n for w, n in zip(widths, remaining))
        if start == length:
            return 0.0, ()
        best = (float("inf"), ())
        for k, w in enumerate(widths):
            # Each neighboring pair must fit the same lifted gate limit
            # as the original layout. Never change physical site order.
            if not remaining[k] or 16 ** (previous + w) > max_elements:
                continue
            balance = budget
            if previous and budget is not None:
                balance -= _split_cost(length, start, previous, w, chi)
                if balance < 0:
                    continue
            left = list(remaining)
            left[k] -= 1
            cost, suffix = search(tuple(left), w, balance)
            if start:
                cost += losses[start - 1]
            best = min(best, (cost, (w, *suffix)))
        return best

    budget = _layout_cost(blocks, chi) if chi is not None else None
    score, sizes = search(tuple(counts[w] for w in widths), 0, budget)
    if score >= before - 1e-12 * max(1.0, before):
        return blocks, before, before
    placed = []
    start = 0
    for w in sizes:
        placed.append(tuple(range(start, start + w)))
        start += w
    return tuple(placed), before, score


def _layout(blocks, length=None):
    groups = tuple(normalize_integer_tuple(b, name="block", allow_scalar=False) for b in blocks)
    sites = tuple(s for b in groups for s in b)
    if (
        not groups
        or not all(groups)
        or sites != tuple(range(len(sites) if length is None else length))
    ):
        raise ValueError(
            "blocks must partition the chain into nonempty contiguous groups in order."
        )
    return groups, tuple(i for i, b in enumerate(groups) for _ in b)


def _native(array):
    if ar.infer_backend(array) != "symmray" or not getattr(array, "fermionic", False):
        raise TypeError("Expected a native Symmray fermionic array.")
    convert = getattr(array, "to_blocksparse", None)
    return convert() if callable(convert) else array


def _check_size(dim, width, max_elements):
    # Account for both ket and bra, including all spectator identities, before
    # allocating even the first tensor product.
    if dim ** (2 * width) > max_elements:
        raise ValueError(
            f"Grouping {width} sites of dimension {dim} exceeds max_elements={max_elements}."
        )


def _identity(array, index):
    like = array.get_any_array()
    blocks = {(q, q): ar.do("eye", n, like=like) for q, n in index.chargemap.items()}
    return array.new_with((index, index.conj()), array.symmetry.combine(), blocks)


def _plan(operator, where, groups, owner, max_elements):
    sites = normalize_integer_tuple(where, name="operator sites")
    if len(sites) not in (1, 2) or len(set(sites)) != len(sites):
        raise ValueError("Supply one or two distinct operator sites.")
    if min(sites) < 0 or max(sites) >= len(owner):
        raise ValueError("Operator sites lie outside the chain.")
    op = _native(operator)
    if op.charge != op.symmetry.combine():
        raise ValueError("Blocked operators must conserve the selected charge.")
    if op.duals != (False,) * len(sites) + (True,) * len(sites):
        raise ValueError("Supply one output and input leg per site, with all output legs first.")
    if any(i.chargemap != op.indices[0].chargemap for i in op.indices):
        raise ValueError("Operator legs require a common physical charge map.")
    targets = tuple(dict.fromkeys(owner[s] for s in sites))
    touched = tuple(groups[i] for i in targets)
    _check_size(op.shape[0], sum(map(len, touched)), max_elements)
    return op, sites, targets, touched


def _lift(op, sites, targets, touched):
    if all(len(b) == 1 for b in touched):
        return op, targets
    # Absent zero subblocks must participate in the fused basis. For example
    # n_up alone has no vacuum block but can act on a block with one other spin.
    op = op.copy()
    op.fill_missing_blocks()
    axes = [(side, s) for side in (0, 1) for s in sites]
    identity = _identity(op, op.indices[0])
    for block in touched:
        for s in block:
            if s not in sites:
                op = op.tensordot(identity, axes=0)
                axes.extend(((0, s), (1, s)))
    # Symmray accounts for odd permutations and the reversed order of dual
    # legs. A dense reshape would lose both signs.
    groups = [tuple(axes.index((side, s)) for s in block) for side in (0, 1) for block in touched]
    return op.fuse(*groups), targets


def blocked_fermion_operator(operator, where, blocks, *, max_elements=_DEFAULT_ELEMENTS):
    """Return a native (operator, block sites) pair for replay or measure_obs.

    Use the same ordered partition of the original chain as blocked_fermion_mps.
    Only charge-neutral one- and two-site operators are supported.
    """
    groups, owner = _layout(blocks)
    limit = normalize_integer(max_elements, name="max_elements")
    return _lift(*_plan(operator, where, groups, owner, limit))


def _embedding(identity, width):
    # Fusing just the occupied product ket would drop unused charge channels.
    # Fuse the output legs of the full identity first, retaining their offsets.
    mapping = identity
    for _ in range(width - 1):
        mapping = mapping.tensordot(identity, axes=0)
    return mapping.fuse(tuple(range(0, 2 * width, 2)))


def _group_state(p, groups, index):
    maps = {}
    tensors = []
    for i, group in enumerate(groups):
        tensor = p[group[0]].copy()
        tensor.drop_tags([p.site_tag(group[0])])
        for s in group[1:]:
            tensor = qtn.tensor_contract(tensor, p[s], optimize="greedy")
            tensor.drop_tags([p.site_tag(s)])
        tensor.add_tag(p.site_tag(i))
        if len(group) == 1:
            tensor.reindex_({p.site_ind(group[0]): p.site_ind(i)})
        else:
            width = len(group)
            if width not in maps:
                maps[width] = _embedding(_identity(tensor.data, index), width)
            mapping = maps[width]
            axes = tuple(tensor.inds.index(p.site_ind(s)) for s in group)
            data = tensor.data.tensordot(
                mapping, axes=(axes, tuple(range(1, width + 1))), mode="blockwise"
            )
            # Contraction may prune entirely unused sectors on the open leg.
            data = data.copy_with(indices=(*data.indices[:-1], mapping.indices[0]))
            free = tuple(name for k, name in enumerate(tensor.inds) if k not in axes)
            tensor.modify(data=data, inds=(*free, p.site_ind(i)))
        tensors.append(tensor)
    state = qtn.MatrixProductState.from_TN(qtn.TensorNetwork(tensors), like=p, L=len(groups))
    state.exponent = p.exponent
    return state


def blocked_fermion_mps(
    p, gates, blocks, *, chi, mode="svd", max_elements=_DEFAULT_ELEMENTS, contraction_opt="greedy"
):
    """Prepare an MpsOptimizer with adjacent sites fused into fermionic blocks.

    Supply an open, native fermionic product MPS, an ordered stream of
    (gate, sites) pairs, and a contiguous partition in chain order. The
    optimizer's physical sites are blocks. Its run options control truncation.
    max_elements bounds the full matrix size of each embedding and lifted
    operator before allocation. The actual arrays remain charge-block sparse.
    """
    from pepsy.optimizers.mps import MpsOptimizer

    if not isinstance(p, qtn.MatrixProductState) or p.cyclic or p.max_bond() > 1:
        raise ValueError("Supply an open product MPS.")
    groups, owner = _layout(blocks, p.L)
    limit = normalize_integer(max_elements, name="max_elements")
    state = p.copy()
    index = None
    for site in range(p.L):
        tensor = state[site]
        array = _native(tensor.data)
        tensor.modify(data=array)
        physical = array.indices[tensor.inds.index(p.site_ind(site))]
        if index is None:
            index, symmetry = physical, array.symmetry
        if physical.dual or physical.chargemap != index.chargemap or array.symmetry != symmetry:
            raise ValueError("The MPS requires one common physical fermion space.")
    _check_size(index.size_total, max(map(len, groups)), limit)

    plans = []
    for operator, where in gates:
        plan = _plan(operator, where, groups, owner, limit)
        op = plan[0]
        if op.symmetry != symmetry or op.indices[0].chargemap != index.chargemap:
            raise ValueError("Operator symmetry or physical charge map does not match the MPS.")
        plans.append(plan)

    grouped = _group_state(state, groups, index)
    lifted, cache = [], {}
    for plan in plans:
        key = (id(plan[0]), plan[1])
        if key not in cache:
            cache[key] = _lift(*plan)
        lifted.append(cache[key])
    return MpsOptimizer(
        grouped, lifted, chi=chi, mode=mode, ind_id=p.site_ind_id, contraction_opt=contraction_opt
    )
