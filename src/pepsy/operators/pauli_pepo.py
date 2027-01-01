"""Real operator coefficients on a square lattice, in an orthonormal basis."""

import numpy as np
import quimb.tensor as qtn

from .pauli_mpo import _pauli_basis_tensor


# Columns expand a coefficient vector in (upper, lower) matrix units.
_PAULI = _pauli_basis_tensor().reshape(4, 4).T / np.sqrt(2)


def _check_network(state, *, coefficients=False):
    # Quimb's cyclic checks cannot distinguish parallel bonds on a size-two
    # axis. Check the actual virtual edges, including each site's multiplicity.
    endpoints = {}
    for site in state.gen_site_coos():
        tensor = state[site]
        if not isinstance(tensor, qtn.Tensor) or not isinstance(tensor.data, np.ndarray):
            raise TypeError("Expected one dense NumPy tensor per site")
        if tensor.data.dtype not in (
            (np.float64,) if coefficients else (np.float64, np.complex128)
        ):
            raise TypeError("Expected float64 Pauli cores or float64/complex128 PEPO tensors")
        if not np.isfinite(tensor.data).all():
            raise ValueError("Nonfinite PEPO data")
        if coefficients:
            physical = (state.site_ind(site),)
            if tensor.ind_size(physical[0]) != 4:
                raise ValueError("Pauli cores require a physical leg of dimension four")
        else:
            physical = (state.upper_ind(site), state.lower_ind(site))
            if any(tensor.ind_size(ix) != 2 for ix in physical):
                raise ValueError("Protected PEPO replay requires qubits")
        for ix in tensor.inds:
            if ix not in physical:
                endpoints.setdefault(ix, []).append(site)
    edges = set()
    for sites in endpoints.values():
        if len(sites) != 2 or sum(abs(a - b) for a, b in zip(*sites)) != 1:
            raise ValueError("Expected adjacent PEPO bonds and open boundaries")
        edge = frozenset(sites)
        if edge in edges:
            raise ValueError("Expected open boundaries with one bond per adjacent pair")
        edges.add(edge)


def _fuse_pepo(state, *, pauli):
    _check_network(state)
    network = state.copy()
    orders = {}
    for site in state.gen_site_coos():
        tensor = network[site]
        orders[site] = tensor.inds
        upper, lower = state.upper_ind(site), state.lower_ind(site)
        outer = tuple(i for i in tensor.inds if i not in (upper, lower))
        data = tensor.transpose(*outer, upper, lower).data
        data = data.reshape(*data.shape[:-2], 4)
        if pauli:
            data = data @ _PAULI.conj()
            # A small virtual slice can be amplified by its neighbour. Test
            # each local 2x2 operator against its own scale before projecting.
            if np.any(np.max(np.abs(data.imag), axis=-1) > 1e-13 * np.max(np.abs(data), axis=-1)):
                raise ValueError(
                    f"Complex Pauli core at {site}. Use basis='computational' "
                    "or supply a locally real Pauli gauge."
                )
            data = data.real.copy()
        else:
            data = data.astype(np.complex128)
        tensor.modify(data=data, inds=(*outer, upper), left_inds=None)
    network.view_as_(qtn.PEPS, site_ind_id=state.upper_ind_id)
    return network, orders


def _unfuse_pepo(network, lower_ind_id, orders, *, pauli):
    out = network.view_as(qtn.PEPO, upper_ind_id=network.site_ind_id, lower_ind_id=lower_ind_id)
    for site in network.gen_site_coos():
        tensor = out[site]
        upper, lower = out.upper_ind(site), out.lower_ind(site)
        outer = tuple(i for i in tensor.inds if i != upper)
        data = tensor.transpose(*outer, upper).data
        if pauli:
            data = data @ _PAULI.T
        tensor.modify(
            data=data.reshape(*data.shape[:-1], 2, 2), inds=(*outer, upper, lower), left_inds=None
        )
        if orders is not None:
            tensor.transpose_(*orders[site])
    return out


class PauliPEPO:
    """Unweighted real qubit operator in the local basis (I, X, Y, Z)/sqrt(2).

    Pass a float64 Quimb PEPS of coefficient tensors with physical dimension
    four, or use :meth:`from_pepo` for a Quimb density operator. The stored
    network has one physical index per site. Pauli weighting is a temporary
    optimizer metric and never part of this storage convention.
    """

    def __init__(self, network, *, lower_ind_id="b{},{}"):
        _check_network(network, coefficients=True)
        lower = {lower_ind_id.format(*s) for s in network.gen_site_coos()}
        if len(lower) != network.Lx * network.Ly or lower.intersection(network.ind_map):
            raise ValueError("lower_ind_id must generate distinct unused indices")
        self.network = network.copy()
        self.network.apply_to_arrays(np.copy)
        self.lower_ind_id = lower_ind_id
        self._orders = None

    @property
    def Lx(self):
        return self.network.Lx

    @property
    def Ly(self):
        return self.network.Ly

    def max_bond(self):
        """Largest virtual dimension of the coefficient network."""
        return self.network.max_bond()

    @classmethod
    def from_pepo(cls, state):
        """Convert a locally Hermitian ket/bra PEPO without a global contraction."""
        network, orders = _fuse_pepo(state, pauli=True)
        result = cls(network, lower_ind_id=state.lower_ind_id)
        result._orders = orders
        return result

    def copy(self):
        result = type(self)(self.network, lower_ind_id=self.lower_ind_id)
        result._orders = self._orders
        return result

    def to_pepo(self):
        """Expand into an ordinary complex128 Quimb PEPO."""
        return _unfuse_pepo(self.network, self.lower_ind_id, self._orders, pauli=True)
