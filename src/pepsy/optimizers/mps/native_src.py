"""Charge-preserving SRC with random MPS sampling environments.

The random-MPS sketch is the SRCMPS variant of successive randomized
compression. Only contractions and graded QR factorizations form the guess;
there is no singular-value decomposition or singular-value cutoff here.
"""

from __future__ import annotations

import numpy as np
import quimb.tensor as qtn
import autoray as ar


def copy_native_fit_state(state):
    """Own the snapshot's blocks while preserving Torch autograd history."""
    if not any(
        getattr(block, "requires_grad", False)
        for tensor in state.tensors
        for block in getattr(tensor.data, "blocks", {}).values()
    ):
        return state.copy(deep=True)
    copied = state.copy()
    for tensor in copied.tensors:
        data = tensor.data
        blocks = {
            sector: block.clone() if ar.infer_backend(block) == "torch" else ar.do("copy", block)
            for sector, block in data.blocks.items()
        }
        tensor.modify(data=data.copy_with(blocks=blocks), left_inds=tensor.left_inds)
    return copied


def _sector_budgets(index, chi, anchor):
    """Allocate a total rank budget, retaining a connected charge path."""
    capacities = index.chargemap
    budget = {anchor: 1}
    remaining = min(int(chi), sum(capacities.values())) - 1
    while remaining:
        for charge, capacity in capacities.items():
            if budget.get(charge, 0) < capacity:
                budget[charge] = budget.get(charge, 0) + 1
                remaining -= 1
                if not remaining:
                    break
    return budget


def _connected_path(tensors, bonds):
    """Find one occupied charge path through the open sketch window."""
    viable = None
    choices = []
    for i in reversed(range(len(tensors))):
        tensor = tensors[i]
        left = tensor.inds.index(bonds[i - 1]) if i else None
        right = tensor.inds.index(bonds[i]) if i < len(bonds) else None
        transitions = {}
        for sector in tensor.data.blocks:
            rcharge = sector[right] if right is not None else None
            if viable is None or rcharge in viable:
                lcharge = sector[left] if left is not None else None
                transitions.setdefault(lcharge, rcharge)
        if not transitions:
            raise ValueError("Native SRC target has no connected charge path.")
        choices.append(transitions)
        viable = transitions
    charge = None
    path = []
    for transitions in reversed(choices):
        charge = transitions[charge]
        path.append(charge)
    return path[:-1]


def native_src_guess(target, *, span, chi, seed, optimize="auto"):
    """Compress only ``span`` of an exact native MPS using SRCMPS sketches.

    Exterior tensors and boundary indices are retained. Each sampling bond
    shares at most ``chi`` dimensions across its U1/U1U1 charge sectors. A
    connected path is reserved before distributing remaining dimensions in
    rounds over the target's available sectors. This allocation uses index
    capacities, never singular values. Random blocks use owned generators on
    the original backend/device; physical indices and fermionic dummy modes
    are inherited from the target.
    """
    import symmray as sr

    start, stop = span
    if chi < 1:
        raise ValueError("Native SRC requires a positive bond budget.")
    if target.cyclic:
        raise NotImplementedError("Native SRC currently requires virtual OBC.")
    result = copy_native_fit_state(target)
    if start == stop:
        return result
    tensors = [target[i] for i in range(start, stop + 1)]
    bonds = [target.bond(i, i + 1) for i in range(start, stop)]
    path = _connected_path(tensors, bonds)
    budgets = {
        bond: _sector_budgets(tensors[i].data.indices[tensors[i].inds.index(bond)], chi, path[i])
        for i, bond in enumerate(bonds)
    }
    sketch = [tensor.copy() for tensor in tensors]
    rng = np.random.default_rng(seed)
    sample = next(iter(tensors[0].data.blocks.values()))
    torch_generator = None
    backend = ar.infer_backend(sample)
    if backend == "torch":
        import torch

        torch_generator = torch.Generator(device=sample.device).manual_seed(int(seed))
    elif backend != "numpy":
        raise NotImplementedError("Native SRC sketches currently support NumPy and Torch.")
    for tensor in sketch:
        data = tensor.data
        indices = tuple(
            sr.BlockIndex(budgets[ind], dual=ix.dual) if ind in budgets else ix
            for ind, ix in zip(tensor.inds, data.indices)
        )
        metadata = {"phases": {}} if getattr(data, "fermionic", False) else {}
        random_data = data.copy_with(indices=indices, blocks={}, **metadata)
        blocks = {}
        for sector in random_data.gen_valid_sectors():
            shape = tuple(ix.chargemap[q] for ix, q in zip(indices, sector))
            if torch_generator is not None:
                block = torch.randn(shape, dtype=sample.dtype, device=sample.device,
                                    generator=torch_generator)
            else:
                block = rng.normal(size=shape)
                if np.issubdtype(sample.dtype, np.complexfloating):
                    block = (block + 1j * rng.normal(size=shape)) / np.sqrt(2.)
                block = block.astype(sample.dtype)
            blocks[sector] = block
        tensor.modify(data=random_data.copy_with(blocks=blocks))
        tensor.normalize_()
    # Only outer (physical and window-boundary) indices close against target.
    sketch_bonds = {bond: qtn.rand_uuid() for bond in bonds}
    sketch = [tensor.reindex(sketch_bonds).conj() for tensor in sketch]
    contract_opts = {"optimize": optimize, "drop_tags": True}
    # SRCMPS forward sampling environments. Each call is one graph-planned
    # contraction so Symmray, including its odd dummy modes, owns grading.
    left_envs = []
    for i in range(len(tensors) - 1):
        terms = [tensors[i], sketch[i]]
        if i:
            terms.append(left_envs[-1])
        environment = qtn.tensor_contract(*terms, **contract_opts)
        # Sampling scale does not change the QR range. Rescale at every step
        # so long windows do not underflow, especially with complex64 blocks.
        environment.normalize_()
        left_envs.append(environment)
    # Project from the right with graded QR. A direct tensor contraction at
    # the final site avoids upstream SRCMPS's temporary TensorNetwork wrapper.
    right_env = None
    for i in reversed(range(1, len(tensors))):
        terms = [left_envs[i - 1], tensors[i]]
        if right_env is not None:
            terms.append(right_env)
        sampled = qtn.tensor_contract(*terms, **contract_opts)
        projector, _ = sampled.split(
            left_inds=None, right_inds=[sketch_bonds[bonds[i - 1]]],
            method="qr", absorb="lorthog", stabilized=False, get="tensors",
        )
        result[start + i].modify(data=projector.data, inds=projector.inds)
        terms = [tensors[i], projector.conj()]
        if right_env is not None:
            terms.append(right_env)
        right_env = qtn.tensor_contract(*terms, **contract_opts)
    first = qtn.tensor_contract(tensors[0], right_env, **contract_opts)
    result[start].modify(data=first.data, inds=first.inds)
    return result
