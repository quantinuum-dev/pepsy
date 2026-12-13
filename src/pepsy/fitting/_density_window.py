"""Fixed-exterior gate seeds and cached RDM contractions."""

from collections import defaultdict
from functools import cache, lru_cache, partial
from math import isfinite, isqrt, prod, sqrt

import autoray as ar
import quimb.tensor as qtn
from cotengra import array_contract_expression

from ..backends.convert import to_float
from ..solvers.gradient import _LossWithData
from ._density_objective import _square_norm


def _compress_window(state, window, max_bond, optimize):
    start, stop = window
    tags = tuple(state.site_tag(i) for i in range(start, stop))
    _, block = state.partition(tags, which="any", inplace=True)
    qtn.tensor_network_1d_compress(
        block, site_tags=tags, method="direct", max_bond=max_bond, cutoff=0.,
        optimize=optimize, permute_arrays=False, inplace=True,
    )
    state |= block
    return state


def _gate_window_seed(state, gates, window, max_bond, optimize, *, previous, exact_targets):
    """Canonicalize once and build the capped seed and optional exact local action."""
    start, stop = window
    state.canonicalize_((start, stop - 1))
    for site in range(state.L - 1):
        if not start <= site < stop - 1 and state.bond_size(site, site + 1) > max_bond:
            raise ValueError("A frozen gate-window bond exceeds max_bond. Supply a capped input state.")

    evolved, layered = None, False
    if not previous or exact_targets:
        evolved = state.copy() if previous else state
        for gate, sites in gates:
            if isinstance(gate, qtn.MatrixProductOperator):
                evolved.gate_with_op_lazy_(gate, inplace_op=True)
                layered = True
                continue
            width = len(sites)
            if width == 1:
                evolved.gate_(gate, sites, contract=True)
                continue
            order = tuple(sorted(range(width), key=sites.__getitem__))
            mpo = qtn.MatrixProductOperator.from_dense(
                ar.do("transpose", gate, order + tuple(i + width for i in order)),
                dims=(2,) * width, sites=tuple(sites[i] for i in order), L=state.L,
                site_tag_id=evolved.site_tag_id, method="qr",
            )
            evolved.gate_with_op_lazy_(mpo, inplace_op=True)
            layered = True
    exact = evolved.copy() if exact_targets else None
    if exact is not None and layered:
        exact = _compress_window(exact, window, None, optimize)
    seed = state if previous else evolved
    if (layered and not previous) or (seed.max_bond() or 1) > max_bond:
        seed = _compress_window(seed, window, max_bond, optimize)
    return seed, exact


def _bra_layers(ket, physical, bra_inds):
    opened = tuple(bra_inds[ix] for ix in ket.inds)
    closed = tuple(ix if ix == physical else bra_inds[ix] for ix in ket.inds)
    data = ket.data.conj()
    return qtn.Tensor(data, inds=opened), qtn.Tensor(data, inds=closed)


@lru_cache(maxsize=16)
def _window_functions(sites, backend, norm_forward, groups, density_mpo):
    """Keep plans stable across batches and pass changing environments as data."""
    patch_count = sum(len(positions) for positions, _, _ in groups)

    def read(params, environments):
        if density_mpo:
            active = tuple(params[site] for site in sites)
        else:
            active = tuple(array for site in sites for array in (params[site], params[site].conj()))
        norm_env, patch_envs = environments
        norm = norm_forward(*active, *norm_env, backend=backend).real
        densities = [None] * patch_count
        for (positions, forward, dim), arrays in zip(groups, patch_envs):
            panels = forward(*active, *arrays, backend=backend).reshape(-1, dim, dim) / norm
            for i, position in enumerate(positions):
                densities[position] = panels[i if panels.shape[0] > 1 else 0]
        return norm, densities

    def evaluate(params, environments, targets):
        norm, densities = read(params, environments)
        residual = ar.do("concatenate", tuple(rho.reshape(-1) - target.reshape(-1)
                                              for rho, target in zip(densities, targets)))
        return _square_norm(residual) / patch_count, norm

    def loss(params, environments, targets, weight):
        return weight * evaluate(params, environments, targets)[0]

    if backend == "jax":
        import jax

        return jax.jit(read), jax.jit(evaluate), loss
    return read, evaluate, loss


class _WindowRDMs:
    """Contract varying cores against fixed left and right patch environments."""

    def __init__(self, state, window, patches, optimize, *, density_mpo=False):
        start, stop = window
        self.sites = range(start, stop)
        indices = tuple(state[i].inds for i in self.sites)
        physical_inds = tuple(state.site_inds)
        bra_inds = {ix: qtn.rand_uuid() for ix in state.ind_map}
        backend = ar.infer_backend(state[start].data)
        contract = partial(
            qtn.tensor_contract, optimize=optimize, backend=backend,
            preserve_tensor=True, drop_tags=True,
        )

        @cache
        def exterior(keep, left):
            sites = range(start) if left else range(stop, state.L)
            layers = []
            for site in sites:
                ket = state[site]
                physical = physical_inds[site]
                if density_mpo:
                    layers.append(ket if site in keep else ket.isel({physical: 0}) * sqrt(sqrt(ket.ind_size(physical))))
                else:
                    opened, closed = _bra_layers(ket, physical, bra_inds)
                    layers.extend((ket, opened if site in keep else closed))
            return (contract(*layers),) if layers else ()

        @cache
        def identity(site):
            # Use the core's dtype and device for the trace selector.
            core = state[site]
            physical = physical_inds[site]
            size = core.ind_size(physical)
            sample = core.data.reshape(-1)[:size]
            data = ar.do("concatenate", (ar.do("ones_like", sample[:1]), ar.do("zeros_like", sample[1:])))
            return qtn.Tensor(data * sqrt(sqrt(size)), inds=(physical,))

        copies = 1 if density_mpo else 2
        active_shapes = tuple(shape for site in self.sites for shape in (state[site].shape,) * copies)
        def layout(patch):
            left = tuple(sorted(i for i in patch if i < start))
            right = tuple(sorted(i for i in patch if i >= stop))
            outside = exterior(left, True) + exterior(right, False)
            ket = tuple(physical_inds[i] for i in patch)
            if density_mpo:
                active_inds, outer = indices, ket
                outside += tuple(identity(site) for site in self.sites if site not in patch)
            else:
                active_inds = []
                for site, inds in zip(self.sites, indices):
                    physical = physical_inds[site]
                    bra = tuple(ix if ix == physical and site not in patch else bra_inds[ix] for ix in inds)
                    active_inds.extend((inds, bra))
                outer = ket + tuple(bra_inds[ix] for ix in ket)
            labels = {}

            def label(ix):
                return labels.setdefault(ix, len(labels) + 1)

            inputs = tuple(tuple(map(label, inds)) for inds in active_inds)
            output = tuple(map(label, outer))
            environment_inds, arrays = [], []
            for tensor in outside:
                order = sorted(tensor.inds, key=labels.__getitem__)
                environment_inds.append(tuple(map(label, order)))
                arrays.append(tensor.transpose(*order).data)
            return inputs, tuple(environment_inds), output, tuple(arrays)

        inputs, environment_inds, _, norm_arrays = layout(())
        norm_forward = array_contract_expression(
            inputs + environment_inds, (),
            shapes=active_shapes + tuple(array.shape for array in norm_arrays), optimize=optimize,
        )
        buckets = defaultdict(list)
        for position, patch in enumerate(patches):
            inputs, environment_inds, output, arrays = layout(patch)
            shape = tuple(array.shape for array in arrays)
            dim = prod(state.phys_dim(i) for i in patch)
            if density_mpo:
                dim = isqrt(dim)
            buckets[(inputs, environment_inds, shape, output, dim)].append((position, arrays))

        groups, patch_arrays = [], []
        for (inputs, environment_inds, shape, output, dim), rows in buckets.items():
            chunk_size = max(1, (1 << 20) // (sum(map(prod, shape)) + dim**2))
            for offset in range(0, len(rows), chunk_size):
                positions, environments = zip(*rows[offset:offset + chunk_size])
                if len(positions) > 1 and environments[0]:
                    arrays = tuple(ar.do("stack", items, axis=0) for items in zip(*environments))
                    outer_inputs = tuple((0, *inds) for inds in environment_inds)
                    panel_output = (0, *output)
                else:
                    arrays, outer_inputs, panel_output = environments[0], environment_inds, output
                forward = array_contract_expression(
                    inputs + outer_inputs, panel_output,
                    shapes=active_shapes + tuple(array.shape for array in arrays), optimize=optimize,
                )
                groups.append((positions, forward, dim))
                patch_arrays.append(arrays)
        self.environments = (norm_arrays, tuple(patch_arrays))
        self.read, self.evaluate, self.loss = _window_functions(
            tuple(self.sites), backend, norm_forward, tuple(groups), density_mpo,
        )

    def __call__(self, params):
        return self.read(params, self.environments)


def _fit_window(seed, window, patches, targets, optimize, optimizer, weight, previous_layout, *, center_site,
                density_mpo=False):
    """Optimize the window cores jointly, preserving their exterior gauge."""
    span = (window[0], window[1] - 1)
    seed.canonicalize_(center_site, cur_orthog=span)
    read = _WindowRDMs(seed, window, patches, optimize, density_mpo=density_mpo)
    initial = {site: seed[site].data for site in read.sites}

    data = (read.environments, targets)
    layout = (read.loss, ar.get_dtype_name(seed[window[0]].data))
    start_error, norm = map(to_float, read.evaluate(initial, *data))
    if not isfinite(start_error) or not isfinite(norm) or norm <= 0.:
        raise FloatingPointError("The DensityFit gate-window seed has invalid norm or loss.")
    best, error, history, reason = initial, start_error, [], None
    if optimizer.n_steps:
        result = optimizer.run(params_init=initial, loss_fn=_LossWithData(read.loss, (*data, weight)))
        history, reason = result.history, result.convergence_reason
        proposed_error, proposed_norm = map(to_float, read.evaluate(result.params, *data))
        if isfinite(proposed_error) and isfinite(proposed_norm) and proposed_norm > 0. and proposed_error <= error:
            best, error, norm = result.params, proposed_error, proposed_norm
    if best is not initial:
        for site, data in best.items():
            seed[site].modify(data=data, left_inds=None)
        seed.canonicalize_(center_site, cur_orthog=span)
    center = seed[center_site]
    normalization = norm if density_mpo else ar.do("linalg.norm", center.data)
    center.modify(data=center.data / normalization, left_inds=None)
    return seed, {
        "initial_loss": weight * start_error, "loss": weight * error,
        "initial_density_error": start_error, "density_error": error,
        "initial_observable_error": 0., "observable_error": 0.,
        "history": history, "solver_reason": reason, "reused_loss_layout": layout == previous_layout,
        "warmup_density_errors": [], "center_site": center_site,
    }, layout
