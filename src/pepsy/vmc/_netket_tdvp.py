"""Sample-space stages for the optional NetKet TDVP integration."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import lru_cache

from flax import struct
import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree
import netket as nk
from netket.experimental.driver.tdvp_common import odefun
import numpy as np
import quimb.tensor as qtn


@dataclass(frozen=True)
class _SampleDesign:
    """Weighted centered tangent map and its sample-space Gram matrix."""

    kernel: jax.Array
    apply: Callable
    adjoint: Callable
    jacobian_bytes: int


def _dense_peps_layout(setup, holomorphic):
    ansatz = getattr(setup, "ansatz", None)
    if (ansatz is None or ansatz.uses_flat_symmray is not None
            or not ansatz.site_inds or len(ansatz.leaves) != ansatz.n_sites):
        raise TypeError("This TDVP option requires one dense tensor per PEPS site.")
    network = qtn.unpack(ansatz.params, ansatz.skeleton)
    positions = jax.tree_util.tree_unflatten(ansatz.treedef, range(len(ansatz.leaves)))
    names = {tid: f"t{index}" for tid, index in positions.items()}
    parameters = setup.vstate.parameters
    if not holomorphic and any(not isinstance(parameters[name], Mapping) for name in names.values()):
        raise ValueError("This TDVP option requires holomorphic or explicit real-imag PEPS parameters.")
    return ansatz, network, names


@struct.dataclass
class _GaugeProjectedQGT:
    base: object
    basis: jax.Array
    shift: float

    def project_flat(self, vector):
        return vector - self.basis @ (self.basis.conj().T @ vector)

    def __matmul__(self, vector):
        flat, unravel = ravel_pytree(vector)
        projected = self.project_flat(flat)
        result = self.project_flat(self.base @ projected) + self.shift * (flat - projected)
        return unravel(result)

    __call__ = __matmul__

    def to_dense(self):
        matrix = self.base.to_dense()
        left = self.project_flat(matrix)
        projected = self.project_flat(left.conj().T).conj().T
        return projected + self.shift * (self.basis @ self.basis.conj().T)

    def solve(self, solve, rhs, *, x0=None):
        flat, unravel = ravel_pytree(rhs)
        initial = None if x0 is None else self.project_flat(ravel_pytree(x0)[0])
        result, info = solve(self, self.project_flat(flat), x0=initial)
        return unravel(self.project_flat(result)), info


def make_gauge_projected_qgt(setup, holomorphic, shift):
    """Keep the native TDVP force and remove exact dense virtual-bond nulls."""
    _, network, names = _dense_peps_layout(setup, holomorphic)
    bonds = []
    for index in network.inner_inds():
        tids = tuple(network.ind_map[index])
        if len(tids) != 2:
            raise ValueError("TDVP gauge projection requires pairwise virtual bonds.")
        first, second = (network.tensor_map[tid] for tid in tids)
        bonds.append((names[tids[0]], names[tids[1]], first.inds.index(index), second.inds.index(index)))

    @jax.jit
    def gauge_basis(parameters):
        tensors = {name: leaf if holomorphic else leaf["real"] + 1j * leaf["imag"]
                   for name, leaf in parameters.items()}
        zero = jax.tree.map(jnp.zeros_like, tensors)

        def flatten(deltas):
            if not holomorphic:
                deltas = {name: {"real": leaf.real, "imag": leaf.imag} for name, leaf in deltas.items()}
            return ravel_pytree(deltas)[0]

        columns = []
        for a_name, b_name, a_axis, b_axis in bonds:
            a, b = tensors[a_name], tensors[b_name]
            dimension = a.shape[a_axis]
            generators = jnp.eye(dimension**2, dtype=a.dtype).reshape(-1, dimension, dimension)

            def column(e):
                da = jnp.moveaxis(jnp.tensordot(a, e, axes=((a_axis,), (0,))), -1, a_axis)
                db = -jnp.moveaxis(jnp.tensordot(e, b, axes=((1,), (b_axis,))), 0, b_axis)
                updates = {**zero, a_name: da, b_name: db}
                if holomorphic:
                    return flatten(updates)[None, :]
                return jnp.stack((flatten(updates), flatten({**zero, a_name: 1j * da, b_name: 1j * db})))

            block = jax.vmap(column)(generators)
            columns.append(block.reshape(-1, block.shape[-1]))

        first_name = next(iter(tensors))
        scale = {**zero, first_name: tensors[first_name]}
        columns.append(flatten(scale)[None, :])
        if not holomorphic:
            columns.append(flatten({**zero, first_name: 1j * tensors[first_name]})[None, :])
        gauge = jnp.concatenate(columns, axis=0).T
        left, singular, _ = jnp.linalg.svd(gauge, full_matrices=False)
        tolerance = jnp.finfo(singular.dtype).eps * max(gauge.shape) * singular[0]
        return jnp.where(singular[None, :] > tolerance, left, 0)

    def qgt(state):
        base = nk.optimizer.qgt.QGTJacobianDense(state, holomorphic=holomorphic, diag_shift=shift)
        return _GaugeProjectedQGT(base, gauge_basis(state.parameters), shift)

    return qgt


def make_physical_slice_design(setup, holomorphic):
    """Differentiate only the physical slice selected at each sampled site."""
    ansatz, network, names = _dense_peps_layout(setup, holomorphic)
    config_map = setup.config_map
    if config_map is None:
        raise TypeError("Physical-slice TDVP requires a local spin configuration map.")
    columns = dict(zip(ansatz.site_inds, ansatz.site_to_config, strict=True))
    tensor_names, axes, config_columns = [], [], []
    for tid, tensor in network.tensor_map.items():
        physical, = (index for index in tensor.inds if index in columns)
        tensor_names.append(names[tid])
        axes.append(tensor.inds.index(physical))
        config_columns.append(columns[physical])
    sliced = network.isel(dict.fromkeys(ansatz.site_inds, 0))
    tree = sliced.contraction_tree(output_inds=(), optimize="greedy")
    config_columns = jnp.asarray(config_columns)

    def to_local(parameters):
        tensors = (parameters[name] for name in tensor_names)
        if not holomorphic:
            tensors = (leaf["real"] + 1j * leaf["imag"] for leaf in tensors)
        return tuple(jnp.moveaxis(tensor, axis, 0) for tensor, axis in zip(tensors, axes, strict=True))

    def log_amplitude(slices):
        return jnp.log(tree.contract(slices, backend="jax") + 0j)

    log_gradient = jax.grad(log_amplitude, holomorphic=True)

    def evaluate(tensors, codes):
        slices = tuple(tensor[code] for tensor, code in zip(tensors, codes, strict=True))
        return tuple(row.reshape(-1) for row in log_gradient(slices))

    @lru_cache(maxsize=4)
    def batched_derivatives(chunk_size):
        return jax.jit(nk.jax.vmap_chunked(evaluate, in_axes=(None, 0), chunk_size=chunk_size))

    @jax.jit
    def sample_kernel(rows, codes, weights):
        kernel = sum((row @ row.conj().T) * (code[:, None] == code[None, :])
                     for row, code in zip(rows, codes.T, strict=True))
        average = kernel @ weights
        centered = kernel - average[:, None] - average.conj()[None, :] + weights @ average
        root = jnp.sqrt(weights)
        gram = root[:, None] * centered * root[None, :]
        if holomorphic:
            return gram
        # Explicit real/imag coordinates represent a complex-linear map by
        # its doubled real matrix. Its sample Gram uses the same complex K.
        return jnp.block([[gram.real, -gram.imag], [gram.imag, gram.real]])

    def build(parameters, configurations, weights, chunk_size, max_jacobian_bytes):
        _, unravel = ravel_pytree(parameters)
        tensors = to_local(parameters)
        n = len(configurations)
        jacobian_bytes = n * sum(tensor.nbytes // tensor.shape[0] for tensor in tensors)
        if max_jacobian_bytes is not None and jacobian_bytes > max_jacobian_bytes:
            raise ValueError("The TDVP diagnostic Jacobian exceeds max_jacobian_bytes.")
        codes = jnp.zeros(configurations.shape, dtype=jnp.int32)
        for value, physical in zip(config_map.values, config_map.phys_indices, strict=True):
            codes = jnp.where(configurations == value, physical, codes)
        codes = codes[:, config_columns]
        rows = batched_derivatives(chunk_size)(tensors, codes)
        root = jnp.sqrt(weights)

        def apply(velocity):
            delta = to_local(unravel(velocity))
            result = sum(jnp.einsum("av,av->a", row, tensor[code].reshape(n, -1))
                         for row, code, tensor in zip(rows, codes.T, delta, strict=True))
            return root * (result - weights @ result)

        def adjoint(y):
            if not holomorphic:
                y = y[:n] + 1j * y[n:]
            y = root * y
            y = y - weights * y.sum()
            result = {}
            for name, axis, row, code, tensor in zip(tensor_names, axes, rows, codes.T, tensors, strict=True):
                flat = jnp.zeros((tensor.shape[0], row.shape[1]), dtype=row.dtype)
                delta = flat.at[code].add(row.conj() * y[:, None]).reshape(tensor.shape)
                delta = jnp.moveaxis(delta, 0, axis)
                result[name] = delta if holomorphic else {"real": delta.real, "imag": delta.imag}
            return ravel_pytree(result)[0]

        return _SampleDesign(sample_kernel(rows, codes, weights), apply, adjoint, jacobian_bytes)

    return build


def _dense_design(jacobian, weights, holomorphic):
    centered = jacobian - weights @ jacobian
    rows = jnp.sqrt(weights)[:, None] * centered
    design = rows if holomorphic else jnp.concatenate((rows.real, rows.imag), axis=0)
    return _SampleDesign(
        design @ design.conj().T, lambda v: rows @ v,
        lambda rhs: design.conj().T @ rhs, jacobian.nbytes,
    )


def _sample_rhs(target, holomorphic):
    return target if holomorphic else jnp.concatenate((target.real, target.imag))


def _solve_design(design, target, holomorphic, shift, solver):
    kernel = design.kernel + shift * jnp.eye(design.kernel.shape[0], dtype=design.kernel.dtype)
    y, _ = solver(kernel, _sample_rhs(target, holomorphic), x0=None)
    return design.adjoint(y)


class NetKetMinSRTDVP(nk.experimental.TDVP):
    """NetKet's integrator with a centered sample-space TDVP stage."""

    def __init__(self, *args, holomorphic, diag_shift, solver_tolerance,
                 max_dense_solver_bytes, design_builder=None, **kwargs):
        self.holomorphic = holomorphic
        self.diag_shift = diag_shift
        self.solver_tolerance = solver_tolerance
        self.max_dense_solver_bytes = max_dense_solver_bytes
        self.design_builder = design_builder
        super().__init__(*args, **kwargs)

        apply = self.state.model.apply

        def complex_output(variables, configurations):
            return apply(variables, configurations) + 0j

        self._jacobian_apply = apply if holomorphic else complex_output

    def _sample_inputs(self, operator):
        state = self.state
        if isinstance(state, nk.vqs.FullSumState):
            vector = np.asarray(state.to_array())
            supported = abs(vector) > 0
            configs = jnp.asarray(state.hilbert.all_states()[supported])
            weights = jnp.asarray(abs(vector[supported])**2)
            weights = weights / weights.sum()
            energy = jnp.asarray((operator.to_sparse() @ vector)[supported] / vector[supported])
            mean = weights @ energy
            stats = nk.stats.Stats(mean=mean, variance=weights @ abs(energy - mean)**2)
            return configs, weights, energy, stats

        samples = state.samples
        configs = samples.reshape(-1, samples.shape[-1])
        estimators = state.local_estimators(operator)
        chain_energies = jnp.asarray(getattr(estimators, "data", estimators))
        energy = chain_energies.reshape(-1)
        weights = jnp.full(energy.shape, 1 / energy.size, dtype=energy.real.dtype)
        return configs, weights, energy, nk.stats.statistics(chain_energies)

    def _sample_system(self, operator, *, max_jacobian_bytes=None):
        state = self.state
        parameters = state.parameters
        vector, unravel = ravel_pytree(parameters)
        configs, weights, energy, stats = self._sample_inputs(operator)
        rows = configs.shape[0] * (1 if self.holomorphic else 2)
        metric_bytes = rows**2 * jnp.result_type(vector.dtype, weights.dtype).itemsize
        if self.max_dense_solver_bytes is not None and metric_bytes > self.max_dense_solver_bytes:
            raise ValueError(f"The sample-space TDVP metric needs {metric_bytes / 2**30:.2f} GiB, "
                             "exceeding max_dense_solver_bytes. Reduce the sample count or use parameter-space CG.")
        jacobian_bytes = rows * vector.size * vector.dtype.itemsize
        if self.design_builder is None:
            if max_jacobian_bytes is not None and jacobian_bytes > max_jacobian_bytes:
                raise ValueError("The TDVP diagnostic Jacobian exceeds max_jacobian_bytes.")
            mode = "holomorphic" if self.holomorphic else "complex"
            jac = nk.jax.jacobian(self._jacobian_apply, parameters, configs, state.model_state,
                                  mode=mode, dense=True, chunk_size=state.chunk_size)
            if not self.holomorphic:
                jac = jac[:, 0, :] + 1j * jac[:, 1, :]
            design = _dense_design(jac, weights, self.holomorphic)
        else:
            design = self.design_builder(parameters, configs, weights, state.chunk_size, max_jacobian_bytes)
        factor = -1j if self.propagation_type == "real" else -1.
        target = factor * jnp.sqrt(weights) * (energy - weights @ energy)
        return design, target, stats, unravel

    def _velocity(self, design, target):
        velocity = _solve_design(design, target, self.holomorphic, self.diag_shift, self.linear_solver)
        dtype = jnp.result_type(*jax.tree.leaves(self.state.parameters))
        return velocity.astype(dtype)

    def _residuals(self, design, target, velocity):
        tangent = design.apply(velocity) - target
        rhs = design.adjoint(_sample_rhs(target, self.holomorphic))
        residual = design.adjoint(_sample_rhs(tangent, self.holomorphic))
        return rhs, residual, tangent

    def sample_diagnostics(self, *, max_jacobian_bytes):
        from .netket import _netket_sampling_diagnostics

        design, target, stats, _ = self._sample_system(self.generator(self.t),
                                                       max_jacobian_bytes=max_jacobian_bytes)
        velocity = self._velocity(design, target)
        rhs, residual, tangent = self._residuals(design, target, velocity)
        regularized = residual + self.diag_shift * velocity
        norms = np.asarray([jnp.linalg.norm(x) for x in (
            rhs, residual, regularized, tangent, target,
        )])
        if not np.isfinite(norms).all():
            raise RuntimeError("Non-finite accepted-state sample-space TDVP diagnostic.")

        def relative(num, den):
            return float(num / den) if den > 0 else (0. if num == 0 else np.inf)

        if isinstance(self.state, nk.vqs.MCState):
            sampling = _netket_sampling_diagnostics(self.state, self.state.sampler)
            sampling["method"] = "monte_carlo"
            for key, attribute in (("energy_standard_error", "error_of_mean"),
                                   ("r_hat", "R_hat"), ("tau_corr", "tau_corr"),
                                   ("tau_corr_max", "tau_corr_max")):
                value = float(getattr(stats, attribute, np.nan))
                sampling[key] = value if np.isfinite(value) else None
        else:
            sampling = {"method": "full_sum", "n_configurations": target.size,
                        "hilbert_size": self.state.hilbert.n_states}
        solve_relative = relative(norms[1], norms[0])
        return {
            "time": float(self.t), "parameter_mode": "holomorphic" if self.holomorphic else "real-imag",
            "propagation_type": self.propagation_type, "n_coordinates": velocity.size,
            "solver_space": "sample", "sample_metric_shape": tuple(design.kernel.shape),
            "jacobian_storage": "dense" if self.design_builder is None else "physical_slice",
            "jacobian_bytes": int(design.jacobian_bytes), "tdvp_relative_residual": solve_relative,
            "tdvp_relative_residual_squared": solve_relative**2,
            "regularized_relative_residual": relative(norms[2], norms[0]),
            "tangent_relative_residual": relative(norms[3], norms[4]),
            "tangent_residual_norm": float(norms[3]), "tangent_rhs_norm": float(norms[4]),
            "energy_mean": {"real": float(np.real(stats.mean)), "imag": float(np.imag(stats.mean))},
            "energy_variance": float(stats.variance), "sampling": sampling,
        }


@odefun.dispatch
def _sample_space_ode(state: nk.vqs.MCState | nk.vqs.FullSumState,
                      driver: NetKetMinSRTDVP, t, w, *, stage=0):
    state.parameters = w
    design, target, stats, unravel = driver._sample_system(driver.generator(t))
    velocity = driver._velocity(design, target)
    if driver.solver_tolerance is not None:
        rhs, residual, _ = driver._residuals(design, target, velocity)
        residual = residual + driver.diag_shift * velocity
        valid = jnp.linalg.norm(residual) <= driver.solver_tolerance * jnp.linalg.norm(rhs)
        velocity = jnp.where(valid, velocity, jnp.nan)
    driver._loss_stats = stats
    driver._dw = unravel(velocity)
    return driver._dw
