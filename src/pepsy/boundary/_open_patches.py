"""Support-preserving, normalized double-layer patch contractions."""

from math import prod

import autoray as ar
import quimb.tensor as qtn

from ..backends.config import _ensure_dense_backend_dispatch
from ..bp import _backend as be
from ..bp._compression_utils import prepare_working_network, resolve_d2bp_boundaries
from ..bp.cluster import _intersection_closure
from ..bp.reduced_update import (
    ReducedBondPair,
    _OpenCluster,
    _project_boundary_message,
    _psd_project_metric,
    _single_tid,
    _stable_private_index,
)
from ..tensors._batch import strip_peak
from .patches import PatchContractionReport, _region_cost, _su_patch_input


def _counts(plan, support):
    from quimb.tensor.belief_propagation.regions import gen_region_counts

    if not support <= plan._patch_tids:
        raise ValueError("The patch cover must contain all output endpoints and support IDs")
    with plan._lock:
        if support not in plan._open_counts:
            # Quimb factors out sites shared by all regions. Complete the
            # intersections first so the support-only subtraction survives.
            regions = _intersection_closure(r | support for r in plan.patches)
            counts = tuple(gen_region_counts(regions, autocomplete=False))
            if sum(c for _, c in counts) != 1:
                raise RuntimeError("Open patch counts must sum to one")
            plan._open_counts[support] = counts
        return plan._open_counts[support]


def _working_network(plan, tn, gauges, messages, cut_virtual):
    if plan.boundary == "su":
        if messages is not None:
            raise ValueError("Use boundary='bp' for directed D2BP messages")
        if gauges is None:
            if cut_virtual:
                # An automatic gauge sweep changes the basis of the very
                # link being requested. Keep the caller's choice explicit.
                raise ValueError("Open virtual bonds require explicit SU gauges")
            tn, gauges, _ = _su_patch_input(tn, plan.su_options)
        work, weights, _ = prepare_working_network(tn, gauges, input_mode="auto")
        return work, weights, None
    if gauges is not None:
        raise ValueError("Use boundary='su' for separate gauges")
    opts = dict(plan.bp_options)
    run = opts.pop("run_bp", messages is None)
    if not isinstance(run, bool):
        raise TypeError("run_bp must be a bool")
    if run and messages is not None:
        if "init_messages" in opts:
            raise ValueError("Pass either messages or init_messages")
        opts["init_messages"], messages = messages, None
    work = tn.copy()
    caps, _ = resolve_d2bp_boundaries(
        work, messages, {}, run_bp=run,
        bp_runner=opts.pop("bp_runner", "plain"),
        bp_convergence=opts.pop("bp_convergence", "ignore"), bp_opts=opts,
    )
    return work, {}, caps


def _network_outputs(plan, tn, output_inds, gauges, messages):
    if not output_inds or len(set(output_inds)) != len(output_inds):
        raise ValueError("output_inds must contain distinct indices of the network")
    unknown = set(output_inds).difference(tn.ind_map)
    if unknown:
        raise ValueError(f"Unknown output indices: {unknown!r}")
    if any(not plan._patch_tids.issuperset(tn.ind_map[ix]) for ix in output_inds):
        raise ValueError("The patch cover must contain all output endpoints")
    internal = {ix for ix in output_inds if len(tn.ind_map[ix]) == 2}
    work, weights, caps = _working_network(plan, tn, gauges, messages, internal)
    return _open_outputs(work, weights, caps, output_inds, internal)


def _open_outputs(work, weights, caps, output_inds, internal):
    """Split virtual outputs on an already prepared physical snapshot."""
    pins = set()
    ket = []
    replacements = {}
    # Store a permutation for the reference contraction. A physical output
    # traces ket against bra. A cut link reconnects within each layer.
    physical, virtual = [], []
    for ix in output_inds:
        endpoints = work.ind_map[ix]
        pins.update(endpoints)
        if ix not in internal:
            physical.append(len(ket))
            ket.append(ix)
            continue
        _, second = (t for t in work.tensor_map if t in endpoints)
        other = _stable_private_index(work, "cut", ix, reserved=ket)
        t = replacements.get(second, work.tensor_map[second])
        replacements[second] = t.reindex({ix: other})
        virtual.append(len(ket))
        ket.extend((ix, other))
    n = len(ket)
    left = physical + virtual + [i + n for i in virtual]
    right = [i + n for i in physical] + [i + 1 for i in virtual] + [i + n + 1 for i in virtual]

    def reference(data):
        size = prod(data.shape[:n])
        matrix = be.reshape(be.transpose(data, left + right), (size, size))
        return be.einsum("ii->", matrix)

    return _OpenCluster(work, weights, caps, ket, replacements=replacements), pins, reference


def _pair_outputs(plan, pair, output_inds, gauges, messages):
    if output_inds is not None or gauges is not None or messages is not None:
        raise ValueError("A prepared pair already defines the output indices and boundary data")
    if pair.boundary_messages is not None and plan.boundary != "bp":
        raise ValueError("A pair with D2BP messages requires boundary='bp'")
    if pair.boundary_messages is None and pair.su_gauges and plan.boundary != "su":
        raise ValueError("A pair with SU weights requires boundary='su'")
    theta = pair.theta_array()

    # Keep the scale in the backend graph, including the dependence of
    # every regional denominator on the same pre-gate tensor.
    def reference(data):
        return be.einsum("abAB,aijb,AijB->", data, theta, be.conj(theta))

    return pair._open_cluster(), (pair.left_tid, pair.right_tid), reference


def _normalize(data, reference):
    value = reference(data)
    scale = be.real(value)
    if not be.all_finite(value) or not be.scalar_bool(ar.do("all", scale > 0)):
        raise ValueError("Open patch reference norm must be finite and positive")
    if be.is_complex(value):
        tol = 1e-5 if be.dtype_name(value) == "complex64" else 1e-10
        if be.scalar_bool(ar.do("any", be.abs(ar.do("imag", value)) > tol * scale)):
            raise ValueError("Open patch reference norm must be real")
    return data / scale


def _layouts(plan, cluster, support, counts, tensors, *, canonical=False):
    """Cache only input positions and trees, never a state or its messages."""
    # An edge leaving the cover can become a dangling physical index without
    # changing any tensor shape or name inside the cover. Include its arity.
    tn = cluster.tn
    key = (
        cluster.outputs, repr(plan.optimize),
        tuple((t, a.inds, a.shape) for t, a in tensors.items()),
        tuple(ix for ix in tn.inner_inds() if not plan._patch_tids.isdisjoint(tn.ind_map[ix])),
    )
    with plan._lock:
        previous = plan._open_layouts.get(support)
        if previous is not None and previous[0] == key:
            plan._paths.hits += len(counts)
            return previous[1]
        layouts = []
        for region, _ in counts:
            tids = tuple(t for t in tensors if t in region)
            network, cuts = cluster.network(tids)
            plan._check_frontier_size(network, "open", (cluster.outputs,))
            outputs = cluster.outputs
            signature = None
            if canonical:
                # Translated cuts can share one tree and one mapped kernel.
                # Label the four outputs first so their order is in the key.
                names = dict.fromkeys((*outputs, *network.ind_map))
                labels = {ix: f"_leg{i}" for i, ix in enumerate(names)}
                network.reindex_(labels)
                outputs = tuple(labels[ix] for ix in outputs)
                signature = ("open", tuple((t.inds, t.shape) for t in network))
            tree, _, _ = plan._paths.plan_for(
                network, output_inds=outputs, optimize=plan.optimize, signature=signature,
            )
            destinations = tuple(
                (ix, next(t for t in tn.ind_map[ix] if t in region)) for ix in cuts
            )
            layouts.append((tids, destinations, tree))
        plan._open_layouts[support] = key, layouts
        return layouts


def _validate_open(plan, tn, psd_project):
    if plan.boundary not in ("su", "bp"):
        raise ValueError("contract_open requires boundary='su' or boundary='bp'")
    if not isinstance(psd_project, bool):
        raise TypeError("psd_project must be a bool")
    plan._check_connected_topology(tn)
    if not plan._patch_tids.issubset(tn.tensor_map):
        raise ValueError("A patch contains unknown tensor ids")
    if tn.backend not in ("numpy", "torch", "jax", "cupy"):
        raise TypeError("Open patch contractions require a dense network")
    if any(len(tids) > 2 for tids in tn.ind_map.values()):
        raise ValueError("Open patches require pairwise virtual bonds")
    _ensure_dense_backend_dispatch(tn.backend)


def contract_open(plan, source, *, output_inds, support, gauges, messages,
                  psd_project, return_report):
    """Accumulate signed tensors without carrying any numerical state across calls."""
    pair = isinstance(source, ReducedBondPair)
    tn = source.tn if pair else source
    _validate_open(plan, tn, psd_project)
    if pair:
        cluster, pins, reference = _pair_outputs(plan, source, output_inds, gauges, messages)
    else:
        inds = (output_inds,) if isinstance(output_inds, str) else tuple(output_inds or ())
        cluster, pins, reference = _network_outputs(plan, tn, inds, gauges, messages)
    # PEPS users can pin a larger base plaquette by site coordinates.
    # Explicit tensor IDs take priority on networks with tuple-valued IDs.
    support = frozenset(pins).union(
        _single_tid(tn, t) if isinstance(t, tuple) and t not in tn.tensor_map
        and hasattr(tn, "site_tag") else t for t in support
    )
    counts = _counts(plan, support)
    tensors = {t: cluster.replacements.get(t, a) for t, a in cluster.tn.tensor_map.items()
               if t in plan._patch_tids}
    layouts = _layouts(plan, cluster, support, counts, tensors)
    # Positive local scales cancel from each numerator/denominator pair.
    # Remove them before the first tensor product can overflow.
    ket = {t: strip_peak(a.data)[0] for t, a in tensors.items()}
    bra = {t: be.conj(a) for t, a in ket.items()}
    caps = {}
    costs = []
    total = None
    for (region, count), (tids, cuts, tree) in zip(counts, layouts, strict=True):
        for key in cuts:
            if key not in caps:
                msg = cluster.caps.get(key)
                if msg is None:
                    msg = cluster._boundary_message(*key)
                if not pair and plan.boundary == "bp":
                    # A finite DIIS solve can leave a small anti-Hermitian
                    # part. Use the same density closure as pair preparation,
                    # without ever replacing a caller's directed message.
                    msg = _project_boundary_message(msg)
                caps[key] = strip_peak(msg)[0]
        # Match the ket, bra, cut order in _OpenCluster.network.
        arrays = (*(ket[t] for t in tids), *(bra[t] for t in tids), *(caps[k] for k in cuts))
        data = tree.contract(arrays, backend=tn.backend, autojit=False)
        term = count * _normalize(data, reference)
        total = term if total is None else total + term
        if return_report:
            costs.append(_region_cost(region, (tree,)))

    result, minimum, clipped = _finish_open(total, cluster.outputs, reference, psd_project)
    if not return_report:
        return result
    return result, PatchContractionReport(
        len(plan.patches), tuple(costs), region_counts=tuple(c for _, c in counts),
        raw_min_eigenvalue=minimum, clipped_eigenvalues=clipped,
    )


def _finish_open(total, outputs, reference, psd_project):
    # A signed sum need not be PSD even when all individual regions are.
    # Projection is nonlinear, so only apply it after all subtractions.
    size = prod(total.shape[:len(outputs) // 2])
    matrix = be.reshape(total, (size, size))
    matrix = (matrix + be.dag(matrix)) * 0.5
    minimum, clipped = None, 0
    if psd_project:
        projected, minimum, clipped = _psd_project_metric(matrix, 0.0)
        if clipped:
            matrix = projected
    result = qtn.Tensor(
        _normalize(be.reshape(matrix, total.shape), reference), inds=outputs
    )
    return result, minimum, clipped
