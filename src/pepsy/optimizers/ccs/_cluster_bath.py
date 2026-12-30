"""A product of independently evolving coherent exterior clusters."""

import autoray as ar

from ..mps._exact_batch import _apply_dense
from ._arrays import snapshot
from ._batch_field import _core_z
from ._bath import _interactions
from ._evolution import _rotate, product_vector


def _phase(ket, n, bits, angle):
    """Apply exp(-i angle Z) or exp(-i angle ZZ) by broadcasting local phases."""
    phase = ar.do("exp", -1j * angle)
    factors = (phase, phase.conj())
    if len(bits) == 2:
        factors = (*factors, phase.conj(), phase)
    shape = [1] * n
    for bit in bits:
        shape[n - 1 - bit] = 2
    diagonal = ar.do("stack", factors).reshape(shape)
    return (ket.reshape((2,) * n) * diagonal).reshape(-1)


class ClusterField:
    """Independent pure-state clusters coupled by instantaneous Z expectations."""

    def __init__(self, region, groups, initial, previous):
        self.core = region
        self.kets = {
            group: product_vector(initial, group) if previous is None else snapshot(previous[group])
            for group in groups
        }
        self.group = {i: g for g in (region, *groups) for i in g}
        self.bit = {i: k for g in (region, *groups) for k, i in enumerate(g)}

    def interactions(self, neighbors):
        outside = (site for group in self.kets for site in group)
        return _interactions(neighbors, self.core, outside, True)

    def transverse(self, angle):
        for group, ket in self.kets.items():
            for bit in range(len(group)):
                ket = _rotate(ket, bit, angle, None)
            self.kets[group] = ket

    def local_gate(self, gate, where):
        """Apply any gate contained in one exterior cluster, preserving operand order."""
        group = self.group[where[0]]
        if group == self.core or any(self.group[i] != group for i in where):
            return False
        inds = tuple(reversed(group))
        tensor = self.kets[group].reshape((2,) * len(group))
        data, order = _apply_dense(tensor, inds, gate, where)
        axes = tuple(order.index(i) for i in inds)
        self.kets[group] = ar.do("transpose", data, axes).reshape(-1)
        return True

    def interact(self, state, terms, scale=1.0):
        """Apply exact within-cluster ZZ phases and reciprocal fields across cuts."""
        # A layer conserves every Z expectation. Compute the incoming values
        # once per participating cluster, even when several bonds share it.
        moments = {}
        fields = {}
        for i, j, coupling in terms:
            left, right = self.group[i], self.group[j]
            if left == right:
                continue
            for group in (left, right):
                if group not in moments:
                    ket = state if group == self.core else self.kets[group]
                    moments[group] = _core_z(ket[None, :], len(group))[0]
            angle = scale * coupling
            fields[i] = fields.get(i, 0.0) + angle * moments[right][self.bit[j]]
            fields[j] = fields.get(j, 0.0) + angle * moments[left][self.bit[i]]

        # Only one exterior vector needs a replacement buffer at a time.
        for i, j, coupling in terms:
            group = self.group[i]
            if group == self.group[j]:
                bits = (self.bit[i], self.bit[j])
                self.kets[group] = _phase(self.kets[group], len(group), bits, scale * coupling)
        for i, angle in fields.items():
            group = self.group[i]
            bit = (self.bit[i],)
            if group == self.core:
                state = _phase(state, len(group), bit, angle)
            else:
                self.kets[group] = _phase(self.kets[group], len(group), bit, angle)
        return state
