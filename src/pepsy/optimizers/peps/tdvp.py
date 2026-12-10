"""Experimental deterministic finite-PEPS TDVP using optional Torch or JAX.

The boundary contraction fuses each physical column, so this driver is intended
for small open lattices. It evolves a copy of the input PEPS at fixed bond sizes.
"""

from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from importlib.util import find_spec
from math import isfinite, isqrt, prod
from numbers import Integral

import autoray as ar
import numpy as np
from quimb.tensor import PEPS

from ...boundary._tdvp import (
    boundary_cores,
    column_operators,
    mixed_energy,
    overlap,
    prepare_projectors,
)
from ..energy.peps import PepsEnergyOptimizer


@dataclass(frozen=True)
class PepsTDVPInfo:
    """Diagnostics for one velocity solve using the frozen boundary maps."""

    energy: float
    shift: float
    relative_residual: float
    unshifted_relative_residual: float


def _site_layout(state, sites, *, detach):
    """Order site legs as previous row, next row, left, right, physical."""
    present = set(sites)
    arrays, storage = [], []
    for row, col in sites:
        site = (row, col)
        tensor = state[site]
        neighbors = ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1))
        virtual = tuple(
            state.bond(site, other) if other in present else None for other in neighbors
        )
        padded = (*virtual, state.site_ind(site))
        ordered = tuple(ind for ind in padded if ind is not None)
        if set(ordered) != set(tensor.inds) or len(ordered) != tensor.ndim:
            raise ValueError(
                "PepsTDVP expects an open nearest-neighbor PEPS with one tensor per site."
            )
        axes = tuple(tensor.inds.index(ind) for ind in ordered)
        shape = tuple(1 if ind is None else tensor.ind_size(ind) for ind in padded)
        data = tensor.data.detach() if detach else tensor.data
        arrays.append(ar.do("transpose", data, axes).reshape(shape))
        storage.append((tuple(tensor.shape[i] for i in axes), tuple(np.argsort(axes))))
    return tuple(arrays), tuple(storage)


def _balance_bonds(arrays, lattice_shape, sweeps, xp):
    """Return a balanced PEPS and the diagonal parameter map that produced it."""
    height, width = lattice_shape
    balanced = tuple(array.copy() if xp is np else array.clone() for array in arrays)
    scales = tuple(xp.ones_like(array.real) for array in arrays)
    limits = xp.finfo(arrays[0].real.dtype)
    bonds = []
    for row, col in np.ndindex(height, width):
        site = row * width + col
        if col + 1 < width:
            bonds.append((site, 3, site + 1, 2))
        if row + 1 < height:
            bonds.append((site, 1, site + width, 0))

    for _ in range(sweeps):
        for left, axis_left, right, axis_right in bonds:
            a = xp.moveaxis(balanced[left], axis_left, -1)
            b = xp.moveaxis(balanced[right], axis_right, -1)
            norm_a = xp.sum(xp.abs(a) ** 2, axis=tuple(range(a.ndim - 1)))
            norm_b = xp.sum(xp.abs(b) ** 2, axis=tuple(range(b.ndim - 1)))
            # A relative floor keeps inverse maps finite on inactive channels.
            floor = xp.maximum(
                xp.full_like(norm_a[0], limits.tiny),
                limits.eps * xp.maximum(norm_a.max(), norm_b.max()),
            )
            factor = (xp.maximum(norm_b, floor) / xp.maximum(norm_a, floor)) ** 0.25
            a *= factor
            b /= factor
            xp.moveaxis(scales[left], axis_left, -1)[:] *= factor
            xp.moveaxis(scales[right], axis_right, -1)[:] /= factor
    return balanced, xp.concatenate([scale.ravel() for scale in scales])


def _make_velocity_solver(jax, jnp, unpack, lattice_shape, ridge, tol, maxiter):
    from jax.scipy.sparse.linalg import cg

    @jax.jit
    def solve(flat, projectors, operators, previous):
        def compressed_cores(parameters):
            return boundary_cores(unpack(parameters), lattice_shape, projectors, jnp)

        cores, push = jax.linearize(compressed_cores, flat)
        transpose = jax.linear_transpose(push, flat)
        bra = jax.tree.map(jnp.conj, cores)

        def bra_gradient(ket):
            return jax.grad(lambda x: jnp.log(overlap(x, ket, jnp)), holomorphic=True)(bra)

        _, core_metric = jax.linearize(bra_gradient, cores)

        def pull(vector):
            # JAX transposes holomorphic linear maps without conjugating them.
            return transpose(jax.tree.map(jnp.conj, vector))[0].conj()

        def metric(direction):
            return pull(core_metric(push(direction)))

        energy, core_force = jax.value_and_grad(
            lambda x: mixed_energy(x, cores, operators, jnp), holomorphic=True
        )(bra)
        rhs = -1j * pull(core_force)
        rhs_norm = jnp.linalg.norm(rhs)
        denominator = jnp.maximum(rhs_norm, jnp.finfo(rhs.real.dtype).tiny)
        shift = ridge * (jnp.linalg.norm(metric(rhs)) / denominator)

        def action(direction):
            return metric(direction) + shift * direction

        initial = jnp.where(rhs_norm > 0, previous, 0)
        velocity, _ = cg(action, rhs, x0=initial, tol=tol, maxiter=maxiter)
        residual = metric(velocity) - rhs
        unshifted = jnp.linalg.norm(residual) / denominator
        shifted = jnp.linalg.norm(residual + shift * velocity) / denominator
        return velocity, energy, shift, shifted, unshifted

    return solve


class PepsTDVP:
    """Evolve a small dense open-boundary PEPS by matrix-free real-time TDVP.

    Accepts local Hermitian one-site and nearest-neighbor two-site terms as a
    mapping or a Quimb LocalHam2D. Torch contracts explicit tangent and adjoint
    networks. JAX provides the autodiff reference. Both freeze compression maps
    at each velocity solve. The rank per ket half is
    floor(sqrt(boundary_chi)). The diagonal shift is scaled by the metric
    action on the right-hand side. Positive balance_sweeps equalizes virtual
    bond slice norms before each solve and returns velocities in the original
    tensor coordinates.
    """

    def __init__(
        self,
        state,
        hamiltonian,
        *,
        boundary_chi=16,
        ridge=1e-4,
        tol=None,
        maxiter=250,
        balance_sweeps=0,
        backend="auto",
    ):
        if not isinstance(state, PEPS):
            raise TypeError("PepsTDVP requires a quimb PEPS.")
        if state.is_cyclic_x() or state.is_cyclic_y():
            raise ValueError("PepsTDVP requires open boundary conditions.")
        for name, value in (("boundary_chi", boundary_chi), ("maxiter", maxiter)):
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if not isfinite(ridge) or ridge < 0:
            raise ValueError("ridge must be finite and nonnegative.")
        if (
            isinstance(balance_sweeps, bool)
            or not isinstance(balance_sweeps, Integral)
            or balance_sweeps < 0
        ):
            raise ValueError("balance_sweeps must be a nonnegative integer.")
        self._lattice_shape = state.Lx, state.Ly
        self._sites = tuple(np.ndindex(self._lattice_shape))
        if len(state.tensors) != len(self._sites):
            raise ValueError("PepsTDVP expects one tensor per lattice site.")
        backends = {ar.infer_backend(tensor.data) for tensor in state.tensors}
        if backends not in ({"numpy"}, {"jax"}, {"torch"}):
            raise TypeError("PepsTDVP requires dense tensors on one NumPy, Torch, or JAX backend.")
        input_backend = next(iter(backends))
        if backend == "auto":
            backend = input_backend
            if backend == "numpy":
                backend = "torch" if find_spec("torch") is not None else "jax"
        if backend not in {"torch", "jax"}:
            raise ValueError("backend must be 'auto', 'torch', or 'jax'.")
        if input_backend not in {"numpy", backend}:
            raise ValueError("The TDVP backend must match a native Torch or JAX PEPS.")

        arrays, self._storage = _site_layout(state, self._sites, detach=input_backend == "torch")
        dtype = np.result_type(*(ar.get_dtype_name(array) for array in arrays), np.complex64)
        if dtype not in (np.complex64, np.complex128):
            raise TypeError("PepsTDVP requires single or double precision dense tensors.")
        tol = (1e-7 if dtype == np.complex128 else 1e-5) if tol is None else tol
        if not isfinite(tol) or tol <= 0:
            raise ValueError("tol must be finite and positive.")

        self._backend = backend
        self._numpy_output = input_backend == "numpy"
        self._rank = isqrt(boundary_chi)
        self._balance_sweeps = balance_sweeps
        self._tol = tol
        self._template = state.copy()
        if input_backend == "torch":
            self._template.apply_to_arrays(lambda array: array.detach())
        self._shapes = tuple(array.shape for array in arrays)
        self._limits = tuple(np.cumsum([0, *map(prod, self._shapes)]))
        dimensions = {site: array.shape[-1] for site, array in zip(self._sites, arrays)}
        terms = PepsEnergyOptimizer._terms_from_hamiltonian(hamiltonian)
        operators = column_operators(terms, dimensions, self._lattice_shape, dtype)

        if backend == "torch":
            try:
                import torch
            except ImportError as exc:
                raise ImportError("The Torch PepsTDVP backend requires PyTorch.") from exc
            from ._tdvp_torch import make_velocity_solver

            devices = {torch.device("cpu")} if self._numpy_output else {a.device for a in arrays}
            if len(devices) != 1:
                raise ValueError("PepsTDVP requires input Torch tensors on a single device.")
            device = devices.pop()
            self._xp = torch
            self._precision = torch.no_grad
            convert = partial(torch.as_tensor, device=device, dtype=getattr(torch, dtype.name))
            self._solver = make_velocity_solver(
                torch, self._unpack, self._lattice_shape, self._rank, ridge, tol, maxiter
            )
        else:
            try:
                import jax
                import jax.numpy as jnp
            except ImportError as exc:
                raise ImportError("PepsTDVP requires PyTorch or JAX.") from exc

            device = None
            if not self._numpy_output:
                devices = set().union(*(array.devices() for array in arrays))
                if len(devices) != 1:
                    raise ValueError("PepsTDVP requires input JAX tensors on a single device.")
                device = devices.pop()
            enable_x64 = getattr(jax, "enable_x64", None)
            if enable_x64 is None:
                from jax.experimental import enable_x64
            self._precision = enable_x64 if dtype == np.complex128 else nullcontext
            self._jax = jax
            self._xp = jnp
            convert = partial(jnp.asarray, device=device, dtype=dtype)
            self._solver = _make_velocity_solver(
                jax, jnp, self._unpack, self._lattice_shape, ridge, tol, maxiter
            )
        with self._precision():
            self._flat = self._xp.concatenate([convert(a).ravel() for a in arrays])
            onsite, across = operators
            self._operators = (
                tuple(convert(op) for op in onsite),
                tuple((convert(left), convert(right)) for left, right in across),
            )
            self._previous = self._xp.zeros_like(self._flat)

    @property
    def backend(self):
        """Numerical backend used for the velocity solve."""
        return self._backend

    def _unpack(self, flat):
        return tuple(
            flat[start:stop].reshape(shape)
            for start, stop, shape in zip(self._limits, self._limits[1:], self._shapes)
        )

    def _site_arrays(self, flat):
        for array, (shape, axes) in zip(self._unpack(flat), self._storage):
            data = ar.do("transpose", array.reshape(shape), axes)
            if self._numpy_output:
                data = np.array(ar.to_numpy(data))
            elif self.backend == "torch":
                data = data.clone()
            yield data

    def _solve(self, flat, previous):
        xp = self._xp if self.backend == "torch" else np
        arrays = self._unpack(flat if self.backend == "torch" else np.asarray(flat))
        scale = None
        if self._balance_sweeps:
            arrays, scale = _balance_bonds(arrays, self._lattice_shape, self._balance_sweeps, xp)
            if not bool(xp.all(xp.isfinite(scale) & (scale > 0))):
                raise RuntimeError("PEPS TDVP bond balancing produced a singular parameter map.")
            if self.backend == "jax":
                scale = self._jax.device_put(scale, flat.device)
            # Treat the balancing map as fixed at this stage. Transport the
            # warm start into its coordinates and return the velocity in the
            # original coordinates so both midpoint stages use the same basis.
            flat, previous = flat * scale, previous * scale
        if self.backend == "torch":
            velocity, energy, shift, shifted, unshifted = self._solver(
                flat, self._operators, previous
            )
        else:
            maps = prepare_projectors(arrays, self._lattice_shape, self._rank)
            maps = self._jax.device_put(maps, flat.device)
            velocity, energy, shift, shifted, unshifted = self._solver(
                flat, maps, self._operators, previous
            )
        diagnostics = PepsTDVPInfo(
            float(energy.real), float(shift), float(shifted), float(unshifted)
        )
        if (
            not all(
                isfinite(value)
                for value in (
                    diagnostics.energy,
                    diagnostics.shift,
                    diagnostics.relative_residual,
                    diagnostics.unshifted_relative_residual,
                )
            )
            or diagnostics.relative_residual > 10 * self._tol
        ):
            raise RuntimeError(
                "PEPS TDVP velocity solve failed with relative residual "
                f"{diagnostics.relative_residual:.3e}."
            )
        if scale is not None:
            velocity = velocity / scale
            if not bool(self._xp.all(self._xp.isfinite(velocity))):
                raise RuntimeError("PEPS TDVP inverse bond scaling produced a nonfinite velocity.")
        return velocity, diagnostics

    def get_state(self):
        """Return a copy of the current PEPS in the input site's index order."""
        state = self._template.copy()
        with self._precision():
            for site, data in zip(self._sites, self._site_arrays(self._flat)):
                state[site].modify(data=data)
        return state

    def velocity(self):
        """Return a mapping from sites to velocity tensors, plus solve diagnostics."""
        with self._precision():
            velocity, info = self._solve(self._flat, self._previous)
            return dict(zip(self._sites, self._site_arrays(velocity))), info

    def step(self, dt):
        """Advance by explicit midpoint and return the two velocity diagnostics."""
        if not isfinite(dt) or dt == 0:
            raise ValueError("dt must be finite and nonzero.")
        with self._precision():
            initial, first = self._solve(self._flat, self._previous)
            midpoint = self._flat + (dt / 2) * initial
            velocity, second = self._solve(midpoint, initial)
            updated = self._flat + dt * velocity
            if not bool(self._xp.all(self._xp.isfinite(updated))):
                raise RuntimeError("PEPS TDVP time step produced nonfinite tensors.")
            # Commit the updated tensors and warm start together after both solves.
            self._flat, self._previous = updated, velocity
        return first, second
