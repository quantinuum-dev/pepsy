"""Physical input order, product preparations and gate export shared by CCS solvers."""

from math import prod

import autoray as ar
import numpy as np
import quimb.tensor as qtn

from pepsy._internal.validation import is_strict_integer
from pepsy.backends import backend_infer
from pepsy.operators import ClusterLattice, rx, rzz
from pepsy.tensors import OneDMap

from .._chain_geometry import _chain_support, _lattice_in_chain_order
from ._arrays import CoreArrays, snapshot
from ._schedule import Schedule, rotations


def _product_kets(state, sites):
    """Remove scalar bond gauges without expanding the product wavefunction."""
    if state.num_tensors != len(sites) or state.isfermionic():
        raise ValueError("Expected one dense qubit tensor per lattice site.")
    if backend_infer(state)["backend"] not in ("numpy", "torch"):
        raise TypeError("Product states require dense NumPy or Torch tensors.")
    vectors = []
    for site in sites:
        tensor = state[site]
        if tensor.ind_size(state.site_ind(site)) != 2 or prod(tensor.shape) != 2:
            raise ValueError("Expected a bond-one qubit product MPS or PEPS.")
        vectors.append(tensor.data.reshape(2))
    kets = ar.do("stack", vectors)
    norms = ar.do("linalg.norm", kets, axis=1, keepdims=True)
    if not ar.do("all", ar.do("isfinite", norms) & (norms > 0)):
        raise ValueError("Product tensors must be finite and nonzero.")
    return kets / norms


def _initial_state(initial, lattice, coordinates, to_backend, mixed_min_size):
    size = len(lattice.sites)
    if isinstance(initial, qtn.MatrixProductState):
        if initial.L != size or initial.cyclic:
            raise ValueError("Use an open qubit product MPS with one tensor per lattice site.")
        initial = _product_kets(initial, range(size))
    elif isinstance(initial, qtn.PEPS):
        sites = _peps_sites(lattice, coordinates)
        if set(sites) != set(initial.sites):
            raise ValueError("Product PEPS sites must match the lattice coordinates.")
        initial = _product_kets(initial, sites)
    arrays = CoreArrays(initial, to_backend, mixed_min_size=mixed_min_size)
    if isinstance(initial, str):
        if initial not in ("plus", "ground"):
            raise ValueError("initial_state must be 'plus', 'ground' or a product state.")
        return initial, arrays
    state = snapshot(arrays.complex(initial if hasattr(initial, "shape") else np.asarray(initial)))
    tol = max(1e-12, 16 * arrays.eps, 16 * arrays.source_eps)
    if state.shape != (size, 2) or not ar.do(
        "all", abs(ar.do("sum", abs(state) ** 2, axis=1) - 1) <= 2 * tol
    ):
        raise ValueError("Provide one normalized two-component ket per site.")
    return state, arrays


def _couplings(lattice, hamiltonian, arrays):
    bonds = snapshot(arrays.real(hamiltonian, "Ising bond strengths"))
    if not ar.do("all", ar.do("isfinite", bonds)):
        raise ValueError("Ising bond strengths must be finite.")
    if bonds.ndim == 0:
        bonds = ar.do("ones", (len(lattice.edges),), like=bonds) * bonds
    if bonds.shape != (len(lattice.edges),):
        raise ValueError("Provide a finite scalar J or one J per lattice edge.")
    return bonds


def _mapped_groups(groups, lattice, coordinates, name):
    if groups is None or coordinates is None:
        return groups
    mapped = []
    for group in groups:
        sites = _chain_support(group, coordinates, name)
        if any(i < 0 or i >= len(lattice.sites) for i in sites):
            raise ValueError(f"{name} contains a position outside the mapper.")
        mapped.append(tuple(lattice.sites[i] for i in sites))
    return mapped


def _mapped_lattice(lattice, mapper, initial):
    if isinstance(initial, qtn.TensorNetwork) and not isinstance(
        initial, (qtn.MatrixProductState, qtn.PEPS)
    ):
        raise TypeError("Expected a qubit product MPS or PEPS.")
    if mapper is not None and not isinstance(mapper, OneDMap):
        raise TypeError("mapper must be a OneDMap.")
    if lattice is None:
        if isinstance(initial, qtn.PEPS):
            cyclic = (initial.is_cyclic_x(), initial.is_cyclic_y())
            lattice = ClusterLattice.square(initial.Lx, initial.Ly, cyclic=cyclic)
        elif mapper is not None:
            if len(mapper.shape) != 2:
                raise ValueError("Supply the lattice explicitly for a 3D mapper.")
            lattice = ClusterLattice.square(*mapper.shape)
        else:
            if isinstance(initial, str):
                raise ValueError("Provide lattice or mapper for a named initial state.")
            n = initial.L if isinstance(initial, qtn.MatrixProductState) else len(initial)
            lattice = ClusterLattice(n, tuple((i, i + 1) for i in range(n - 1)))
    if not isinstance(lattice, ClusterLattice):
        raise TypeError("lattice must be a ClusterLattice.")
    if mapper is None:
        if isinstance(initial, qtn.PEPS):
            # A PEPS supplies its physical coordinates even without a OneDMap.
            return lattice, {site: i for i, site in enumerate(_peps_sites(lattice, None))}
        return lattice, None
    _, coordinates = mapper.build()
    return _lattice_in_chain_order(lattice, coordinates), coordinates


def _peps_sites(lattice, coordinates):
    """Map chain-indexed graphs back to physical PEPS supports when a mapper is given."""
    sites = (
        lattice.sites if coordinates is None else tuple(sorted(coordinates, key=coordinates.get))
    )
    if not all(
        isinstance(site, tuple) and len(site) == 2 and all(map(is_strict_integer, site))
        for site in sites
    ):
        raise ValueError("PEPS requires 2D lattice coordinates or a 2D mapper.")
    return sites


class IsingSimulator:
    """Shared physical model. Subclasses own propagation and readouts."""

    def __init__(self, initial, lattice, mapper, hamiltonian, to_backend, mixed_min_size=None):
        self._lattice, self._coordinates = _mapped_lattice(lattice, mapper, initial)
        self._initial, self._arrays = _initial_state(
            initial, self.lattice, self._coordinates, to_backend, mixed_min_size
        )
        self.backend, self.backend_dtype, self.backend_device = self._arrays.signature
        self._bonds = (
            None if hamiltonian is None else _couplings(self.lattice, hamiltonian, self._arrays)
        )

    @property
    def lattice(self):
        """Physical graph, with sites in the resolved readout order."""
        return self._lattice

    def backend_info(self):
        """Return the effective state backend, complex dtype and device."""
        return dict(self._arrays.info)

    def to_backend(self, array):
        """Prepare a dense gate on this simulator's state backend."""
        return self._arrays.complex(array)

    def ising_gates(self, schedule, dt=None, *, time_grid=None, format="symbolic"):
        """Yield physical RX/RZZ gates, excluding preparation and compression.

        The default symbolic stream uses chain positions for MPS, MPO, DMT and
        coherent-core replay. Use format="dense" for matrix/support pairs in
        chain order or "peps" for matrices with physical 2D supports.
        """
        if self._bonds is None:
            raise ValueError("ising_gates requires a Hamiltonian.")
        if format not in ("symbolic", "dense", "peps"):
            raise ValueError("format must be 'symbolic', 'dense' or 'peps'.")
        grid = Schedule(schedule, dt, time_grid)
        stream = rotations(grid, self._arrays, self.lattice, self._bonds)
        if format == "symbolic":
            yield from stream
            return
        sites = _peps_sites(self.lattice, self._coordinates) if format == "peps" else None
        for name, angle, *targets in stream:
            gate = rx(angle) if name == "rx" else rzz(angle)
            where = tuple(sites[i] for i in targets) if sites is not None else tuple(targets)
            yield self.to_backend(gate), where
