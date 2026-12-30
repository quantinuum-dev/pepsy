"""Independent virtual cuts of one frozen open-patch double layer."""

from collections import Counter, defaultdict

import autoray as ar
import cotengra as ctg

from ..bp import _backend as be
from ..bp.cluster import _intersection_closure
from ..bp.reduced_update import _project_boundary_message
from ..tensors._batch import stack_columns, strip_peak
from ._open_patches import (
    _finish_open, _layouts, _normalize, _open_outputs, _validate_open, _working_network,
)


def _cover_counts(plan):
    from quimb.tensor.belief_propagation.regions import gen_region_counts

    # Pinning S commutes with intersection: (A | S) & (B | S) = (A & B) | S.
    # The empty intersection becomes the support-only term on each cut.
    with plan._lock:
        if plan._bond_counts is None:
            regions = _intersection_closure(plan.patches)
            plan._bond_counts = tuple(gen_region_counts((*regions, frozenset()), autocomplete=False))
        return plan._bond_counts


def _local_counts(counts, pins, neighbors):
    # A disconnected spectator contributes the same scalar to numerator
    # and denominator, even for finite BP sweeps. Cancel it before planning.
    merged = Counter()
    for region, count in counts:
        component = set(pins)
        todo = list(pins)
        while todo:
            new = (neighbors[todo.pop()] & region) - component
            component.update(new)
            todo.extend(new)
        merged[frozenset(component)] += count
    return tuple((region, c) for region, c in merged.items() if c)


def _contract_rows(plan, tree, rows, backend):
    if len(rows) == 1 or tree.sliced_inds:
        return ar.do("stack", [tree.contract(row, backend=backend, autojit=False) for row in rows])
    args, axes = stack_columns(zip(*rows, strict=True))
    if backend in ("torch", "jax"):
        return plan._mapped.contract(tree, args, axes, backend)
    # NumPy/CuPy have no vmap. Attach a shared free batch leg only to
    # operands that differ, reusing the unbatched contraction order.
    batch = "_batch"
    inputs = tuple((batch, *inds) if axis == 0 else tuple(inds)
                   for inds, axis in zip(tree.inputs, axes, strict=True))
    expression = ctg.array_contract_expression(
        inputs, (batch, *tree.output), shapes=tuple(a.shape for a in args), optimize=tree.get_path(),
    )
    return expression(*args, backend=backend)


def _references(values):
    return be.einsum("naabb->n", values)[:, None, None, None, None]


def contract_bonds(plan, tn, bonds, gauges, messages, psd_project, layers):
    _validate_open(plan, tn, psd_project)
    if bonds is None:
        bonds = tuple(tn.inner_inds())
    else:
        bonds = (bonds,) if isinstance(bonds, str) else tuple(bonds)
    if len(set(bonds)) != len(bonds) or any(len(tn.ind_map.get(ix, ())) != 2 for ix in bonds):
        raise ValueError("bonds must be distinct internal indices")
    if not bonds:
        return {}
    if any(not plan._patch_tids.issuperset(tn.ind_map[ix]) for ix in bonds):
        raise ValueError("The patch cover must contain all output endpoints")
    if layers is not None:
        from ._layered_bonds import LayeredBonds, contract_layered

        if plan.boundary != "bp" or gauges is not None:
            raise ValueError("Layered cuts require boundary='bp' without SU gauges")
        if not isinstance(layers, LayeredBonds):
            # Public callers supply Quimb's tagged L2BP tensors. The optimizer
            # already has the joint matrices in the order needed for ALS.
            layers = LayeredBonds(tn, layers)
            if messages is not None:
                messages = layers.matrices(messages)
        if messages is None:
            messages, _ = layers.solve(plan.optimize, plan.bp_options)
        return contract_layered(plan, layers, bonds, messages, psd_project)

    work, weights, caps = _working_network(plan, tn, gauges, messages, True)
    return _contract_snapshot(plan, work, bonds, weights, caps, psd_project)


def _contract_snapshot(plan, work, bonds, weights, caps, psd_project, *, reopen=None):
    """Allow the two endpoints of each cut to reopen in the original basis."""
    tensors = {t: a for t, a in work.tensor_map.items() if t in plan._patch_tids}
    ket = {t: strip_peak(a.data)[0] for t, a in tensors.items()}
    bra = {t: be.conj(a) for t, a in ket.items()}
    neighbors = {t: set().union(*(work.ind_map[ix] for ix in a.inds)) for t, a in tensors.items()}
    counts = _cover_counts(plan)
    jobs = defaultdict(list)
    outputs, boundary, raw_caps = {}, {}, {}
    sizes = {}
    for ix in bonds:
        cluster, pins, _ = _open_outputs(work, weights, caps, (ix,), {ix})
        cluster.caps = raw_caps
        outputs[ix] = cluster.outputs
        sizes[ix] = work.ind_size(ix)
        local_ket, local_bra = {}, {}
        if reopen is not None:
            # Only the active bond changes size. Every other axis is still
            # in the provisional PEPS basis of the shared boundary messages.
            for t in pins:
                tensor = cluster.replacements.get(t, tensors[t]).copy()
                tensor.modify(data=reopen(t, ix))
                cluster.replacements[t] = tensor
                sizes[ix] = tensor.shape[tensors[t].inds.index(ix)]
                local_ket[t] = strip_peak(tensor.data)[0]
                local_bra[t] = be.conj(local_ket[t])
        local = _local_counts(counts, pins, neighbors)
        layouts = _layouts(plan, cluster, ("bond", ix), local,
                           {**tensors, **cluster.replacements}, canonical=True)
        for (_, count), (tids, cuts, tree) in zip(local, layouts, strict=True):
            for key in cuts:
                if key not in boundary:
                    msg = raw_caps.get(key)
                    if msg is None:
                        msg = cluster._boundary_message(*key)
                    if plan.boundary == "bp":
                        msg = _project_boundary_message(msg)
                    boundary[key] = strip_peak(msg)[0]
            row = (*(local_ket.get(t, ket[t]) for t in tids), *(local_bra.get(t, bra[t]) for t in tids),
                   *(boundary[k] for k in cuts))
            jobs[tree].append((ix, count, row))
    return _evaluate(plan, jobs, work.backend, outputs, sizes, psd_project)


def _reference(value):
    return be.einsum("aabb->", value)


def _evaluate(plan, jobs, backend, outputs, sizes, psd_project):
    """Fuse only the open legs, after the regional contractions finish."""
    totals = {}
    for tree, group in jobs.items():
        for start in range(0, len(group), plan.batch_size):
            chunk = group[start:start + plan.batch_size]
            rows = [row for _, _, row in chunk]
            shape = (len(rows),) + (sizes[chunk[0][0]],) * 4
            values = be.reshape(_contract_rows(plan, tree, rows, backend), shape)
            values = _normalize(values, _references)
            for (ix, count, _), data in zip(chunk, values, strict=True):
                term = count * data
                totals[ix] = totals[ix] + term if ix in totals else term
    return {ix: _finish_open(totals[ix], inds, _reference, psd_project)[0] for ix, inds in outputs.items()}
