"""Fixed-exterior gate seeds and cached RDM contractions for dense MPSs."""

from collections import defaultdict
from functools import cache, partial
from math import isfinite, prod, sqrt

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
            raise ValueError("A frozen gate-window bond exceeds max_bond. Supply a capped input MPS.")

    evolved, layered = None, False
    if not previous or exact_targets:
        evolved = state.copy() if previous else state
        for gate, sites in gates:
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


class _WindowRDMs:
    """Contract varying cores against fixed left and right patch environments."""

    def __init__(self, state, window, patches, optimize):
        start, stop = window
        self.sites = range(start, stop)
        self.indices = tuple(state[i].inds for i in self.sites)
        self.physical = tuple(state.site_inds)
        self.bra_inds = {ix: qtn.rand_uuid() for ix in state.ind_map}
        self.backend = ar.infer_backend(state[start].data)
        self.contract = partial(
            qtn.tensor_contract, optimize=optimize, backend=self.backend,
            preserve_tensor=True, drop_tags=True,
        )

        @cache
        def exterior(keep, left):
            sites = range(start) if left else range(stop, state.L)
            layers = []
            for site in sites:
                ket = state[site]
                opened, closed = _bra_layers(ket, self.physical[site], self.bra_inds)
                layers.extend((ket, opened if site in keep else closed))
            return (self.contract(*layers),) if layers else ()

        self.norm_exterior = exterior((), True) + exterior((), False)
        self.patch_count = len(patches)
        active_shapes = tuple(shape for site in self.sites for shape in (state[site].shape,) * 2)
        buckets = defaultdict(list)
        for position, patch in enumerate(patches):
            left = tuple(sorted(i for i in patch if i < start))
            right = tuple(sorted(i for i in patch if i >= stop))
            outside = exterior(left, True) + exterior(right, False)
            active_inds = []
            for site, inds in zip(self.sites, self.indices):
                physical = self.physical[site]
                bra = tuple(ix if ix == physical and site not in patch else self.bra_inds[ix] for ix in inds)
                active_inds.extend((inds, bra))
            ket = tuple(self.physical[i] for i in patch)
            outer = ket + tuple(self.bra_inds[ix] for ix in ket)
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
            shape = tuple(array.shape for array in arrays)
            dim = prod(state.phys_dim(i) for i in patch)
            buckets[(inputs, tuple(environment_inds), shape, output, dim)].append((position, tuple(arrays)))

        self.groups = []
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
                self.groups.append((positions, arrays, forward, dim))

    def __call__(self, params):
        norm_layers, active = [], []
        for site, inds in zip(self.sites, self.indices):
            ket = qtn.Tensor(params[site], inds=inds)
            opened, closed = _bra_layers(ket, self.physical[site], self.bra_inds)
            norm_layers.extend((ket, closed))
            active.extend((ket.data, opened.data))
        norm = self.contract(*self.norm_exterior, *norm_layers, output_inds=()).data.real
        densities = [None] * self.patch_count
        for positions, arrays, forward, dim in self.groups:
            panels = forward(*active, *arrays, backend=self.backend).reshape(-1, dim, dim) / norm
            for i, position in enumerate(positions):
                densities[position] = panels[i if panels.shape[0] > 1 else 0]
        return norm, densities


def _fit_window(seed, window, patches, targets, optimize, optimizer, weight):
    """Optimize the window cores jointly, preserving their exterior gauge."""
    read = _WindowRDMs(seed, window, patches, optimize)
    initial = {site: seed[site].data for site in read.sites}

    def evaluate(params, targets):
        norm, densities = read(params)
        residual = ar.do("concatenate", tuple((rho - target).reshape(-1) for rho, target in zip(densities, targets)))
        error = _square_norm(residual) / len(patches)
        return error, norm

    def loss(params, targets):
        return weight * evaluate(params, targets)[0]

    start_error, norm = map(to_float, evaluate(initial, targets))
    if not isfinite(start_error) or not isfinite(norm) or norm <= 0.:
        raise FloatingPointError("The DensityFit gate-window seed has invalid norm or loss.")
    best, error, history, reason = initial, start_error, [], None
    if optimizer.n_steps:
        result = optimizer.run(params_init=initial, loss_fn=_LossWithData(loss, (targets,)))
        history, reason = result.history, result.convergence_reason
        proposed_error, proposed_norm = map(to_float, evaluate(result.params, targets))
        if isfinite(proposed_error) and isfinite(proposed_norm) and proposed_norm > 0. and proposed_error <= error:
            best, error, norm = result.params, proposed_error, proposed_norm
    for site, data in best.items():
        seed[site].modify(data=data / sqrt(norm) if site == window[0] else data, left_inds=None)
    return seed, {
        "initial_loss": weight * start_error, "loss": weight * error,
        "initial_density_error": start_error, "density_error": error,
        "initial_observable_error": 0., "observable_error": 0.,
        "history": history, "solver_reason": reason, "reused_loss_layout": False,
        "warmup_density_errors": [],
    }
