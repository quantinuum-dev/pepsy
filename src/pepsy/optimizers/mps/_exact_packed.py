"""Exact replay with a tree of fused native Symmray charge indices."""

from dataclasses import dataclass
from math import prod

import autoray as ar
import quimb.tensor as qtn


@dataclass(frozen=True)
class _Group:
    index: str
    sites: tuple
    children: tuple = ()


def _group_tree(sites, occupied):
    prefix = "_pepsy_packed"
    while any(isinstance(index, str) and index.startswith(prefix) for index in occupied):
        prefix += "_"

    def build(start, stop):
        if stop - start == 1:
            return _Group(sites[start], (sites[start],))
        middle = (start + stop) // 2
        return _Group(
            f"{prefix}_{start}_{stop}",
            sites[start:stop],
            (build(start, middle), build(middle, stop)),
        )

    return build(0, len(sites))


def native_sparse_array(array):
    convert = getattr(array, "to_blocksparse", None)
    return convert() if callable(convert) else array


def native_sparse_state(state):
    """Normalize the input layout before optimizer backend validation."""
    if not state.tensors or any(ar.infer_backend(t.data) != "symmray" for t in state.tensors):
        raise TypeError("Packed exact replay requires a native Symmray state.")
    if any(callable(getattr(t.data, "to_blocksparse", None)) for t in state.tensors):
        state = state.copy()
        for tensor in state.tensors:
            tensor.modify(data=native_sparse_array(tensor.data))
    return state


def _fuse(tensor, group):
    tensor.fuse_({group.index: tuple(child.index for child in group.children)})


def _restore_groups(tensor, group):
    if group.index in tensor.inds:
        return
    for child in group.children:
        _restore_groups(tensor, child)
    _fuse(tensor, group)


def _close_unused_paths(tensor, group, requested):
    if group.index in tensor.inds:
        return
    if requested.isdisjoint(group.sites):
        _restore_groups(tensor, group)
    else:
        for child in group.children:
            _close_unused_paths(tensor, child, requested)


def _expose(tensor, group, requested):
    if not group.children or requested.isdisjoint(group.sites):
        return
    if group.index in tensor.inds:
        axis = tensor.inds.index(group.index)
        children = tuple(child.index for child in group.children)
        inds = (*tensor.inds[:axis], *children, *tensor.inds[axis + 1 :])
        tensor.modify(data=tensor.data.unfuse(axis), inds=inds)
    for child in group.children:
        _expose(tensor, child, requested)


def _pack_initial(state, group, optimize):
    if state.num_tensors == 1:
        tensor = state.tensors[0].copy()
        _restore_groups(tensor, group)
        return tensor

    # Fuse the open physical legs *before* combining the next pair of MPS
    # intervals. Fully contracting the MPS first would create one tiny native
    # block per local charge configuration, which is what packing avoids.
    by_site = {site: state.ind_map[site] for site in group.sites}
    owners = {tid for tids in by_site.values() for tid in tids}
    if len(owners) != len(group.sites) or len(owners) != state.num_tensors:
        raise ValueError("Packed exact replay expects one input tensor per physical site.")

    def contract(node):
        if not node.children:
            return state.tensor_map[next(iter(by_site[node.index]))].copy()
        left, right = (contract(child) for child in node.children)
        tensor = qtn.tensor_contract(left, right, optimize=optimize)
        _fuse(tensor, node)
        return tensor

    return contract(group)


class PackedExactState(qtn.TensorNetwork):
    """One native charge tensor with reversible physical-index fusion."""

    _EXTRA_PROPS = ("_packed_root",)

    @classmethod
    def from_state(cls, state, sites, optimize):
        if isinstance(state, cls):
            if tuple(sites) != state.physical_inds:
                raise ValueError("Packed exact replay must retain its physical site indices.")
            return state.copy()
        if not sites or set(sites) != set(state.outer_inds()):
            raise ValueError("Packed exact replay requires the physical site indices of an MPS.")
        state = native_sparse_state(state)
        group = _group_tree(tuple(sites), tuple(state.ind_map))
        tensor = _pack_initial(state, group, optimize)
        packed = qtn.TensorNetwork((tensor,)).view_as_(cls, packed_root=group)
        packed.exponent = state.exponent
        return packed

    @property
    def physical_inds(self):
        """Physical site labels in logical order, before charge fusion."""
        return self._packed_root.sites

    @property
    def L(self):
        return len(self.physical_inds)

    def site_ind(self, site):
        return self.physical_inds[site]

    @property
    def stored_amplitudes(self):
        """Number of scalar entries in the live native blocks."""
        return sum(prod(block.shape) for block in self.tensors[0].data.blocks.values())

    def to_tensor_network(self, inds=None):
        """Expose specified physical legs, or every leg if ``inds`` is omitted.

        Local measurements can expose just the acted-on indices so the
        spectator indices remain fused. This does not modify the live state.
        """
        requested = set(self.physical_inds if inds is None else inds)
        if not requested.issubset(self.physical_inds):
            raise ValueError("Requested indices must be physical site labels.")
        tensor = self.tensors[0].copy()
        _expose(tensor, self._packed_root, requested)
        state = qtn.TensorNetwork((tensor,))
        state.exponent = self.exponent
        return state

    def to_dense(self, *inds_seq, **contract_opts):
        """Recover the usual exact-mode native readout in physical order."""
        if not inds_seq:
            inds_seq = (self.physical_inds,)
        return self.to_tensor_network().to_dense(*inds_seq, **contract_opts)

    def apply_gates(self, entries, *, width):
        """Replay ordered native gates, exposing at most ``width`` sites."""
        pending, sites = [], set()
        for gate, where in entries:
            combined = sites.union(where)
            if pending and len(combined) > width:
                self._apply_window(pending, sites)
                yield len(pending)
                pending, combined = [], set(where)
            pending.append((gate, where))
            sites = combined
        if pending:
            self._apply_window(pending, sites)
            yield len(pending)

    def _apply_window(self, entries, sites):
        tensor = self.tensors[0]
        _expose(tensor, self._packed_root, sites)
        for gate, where in entries:
            qtn.tensor_network_gate_inds(self, gate, where, contract=True, inplace=True)
        _restore_groups(self.tensors[0], self._packed_root)

    def apply_gates_reusing_paths(self, entries):
        """Reuse tree paths shared by successive gate supports."""
        for gate, where in entries:
            tensor = self.tensors[0]
            sites = set(where)
            # Fold obsolete branches first. A window with the union of several
            # supports multiplies the charge blocks visited by each single gate.
            _close_unused_paths(tensor, self._packed_root, sites)
            _expose(tensor, self._packed_root, sites)
            qtn.tensor_network_gate_inds(self, gate, where, contract=True, inplace=True)
            yield 1
        _restore_groups(self.tensors[0], self._packed_root)
