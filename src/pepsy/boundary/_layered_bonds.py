"""Keep separate site factors on both sides of an open virtual cut."""

from collections import defaultdict
from dataclasses import dataclass
from math import isfinite, prod

import autoray as ar
import quimb.tensor as qtn

from ..bp import _backend as be
from ..bp.reduced_update import _project_boundary_message
from ..tensors._batch import contraction_signature, strip_peak
from ._bond_patches import _contract_rows, _cover_counts, _evaluate, _local_counts


class LayeredBonds:
    """Group factors by site and parallel virtual indices by lattice edge."""

    def __init__(self, state, network):
        from ..bp.relay import _prepare_l2bp_network

        self.state = state
        network = _prepare_l2bp_network(network)
        self.network = network
        self.tags = {}
        self.factors = {}
        owners = {}
        for site in state.gen_site_coos():
            tag = state.site_tag(*site)
            tid, = state.tag_map[tag]
            self.tags[tid] = tag
            self.factors[tid] = tuple(network.tag_map[tag])
            for fid in self.factors[tid]:
                if fid in owners:
                    raise ValueError("Each layered factor must belong to exactly one site")
                owners[fid] = tid
        if owners.keys() != network.tensor_map.keys() or set(network.outer_inds()) != set(state.outer_inds()):
            raise ValueError("Layered factors must cover the PEPS and preserve its physical outputs")
        edges = {frozenset(state.ind_map[ix]): ix for ix in state.inner_inds()}
        if len(edges) != len(state.inner_inds()):
            raise ValueError("The base PEPS must have one virtual index per neighboring pair")
        groups = {ix: [] for ix in edges.values()}
        # First occurrence in the ordered factors fixes the joint basis.
        # Quimb's lazy application puts the PEPS before the PEPO.
        for ix in dict.fromkeys(i for a in network.tensors for i in a.inds):
            ends = network.ind_map[ix]
            pair = frozenset(owners[t] for t in ends)
            if len(pair) > 1:
                if pair not in edges or len(ends) != 2:
                    raise ValueError("Layered bonds must follow the base PEPS graph")
                groups[edges[pair]].append(ix)
        if not all(groups.values()):
            raise ValueError("Layered factors must retain every base PEPS edge")
        self.legs = {ix: tuple(group) for ix, group in groups.items()}
        self.dims = {ix: tuple(network.ind_size(i) for i in group) for ix, group in self.legs.items()}
        self.sizes = {ix: prod(dims) for ix, dims in self.dims.items()}
        self.site_sizes = {
            t: prod(self.sizes[ix] if ix in self.sizes else state.ind_size(ix) for ix in a.inds)
            for t, a in state.tensor_map.items()
        }
        order = {tid: pos for pos, tid in enumerate(state.tensor_map)}
        self.ends = {ix: tuple(sorted(state.ind_map[ix], key=order.get)) for ix in groups}

    def solve(self, optimize, options, *, warm=None, retry_iterations=0):
        """Prepare a single set of joint densities shared by patches and ALS."""
        from ..bp.relay import two_norm_bp

        opts = {"optimize": optimize, **(options or {})}
        tags = tuple(self.tags.values())
        if warm is not None and opts.get("init_messages") is None and self._compatible(warm):
            opts["init_messages"] = lambda templates: self._lift(warm, templates)
        result = two_norm_bp(self.network, method="l2bp", site_tags=tags, **opts)
        iterations = result.iterations
        retried = not result.converged and retry_iterations > 0
        if retried:
            # Preserve the tolerance. Retain the better finite residual if
            # neither the original solve nor the damped continuation converges.
            recovery = dict(opts, max_iterations=retry_iterations, update="parallel",
                            damping=0.5, diis=False, init_messages=result.snapshot())
            other = two_norm_bp(self.network, method="l2bp", site_tags=tags, **recovery)
            iterations += other.iterations
            if other.converged or not isfinite(result.max_mdiff) or other.max_mdiff < result.max_mdiff:
                result = other
        info = dict(source="l2bp", converged=result.converged, iterations=iterations,
                    max_mdiff=result.max_mdiff, warm_started=opts.get("init_messages") is not None,
                    retried=retried)
        return self.matrices(result.messages), info

    def _compatible(self, warm):
        sample = next(iter(self.network)).data
        if set(warm) != {(ix, t) for ix, ends in self.ends.items() for t in ends}:
            return False
        return all(
            x.shape == (self.dims[ix][0],) * 2 and x.dtype == sample.dtype
            and be.backend(x) == be.backend(sample)
            and getattr(x, "device", None) == getattr(sample, "device", None)
            for (ix, _), x in warm.items()
        )

    def _lift(self, warm, templates):
        """Lift the compressed PEPS densities into the new operator basis."""
        arrays = {}
        for ix, (a, b) in self.ends.items():
            legs, dims = self.legs[ix], self.dims[ix]
            n = len(legs)
            for src, dst in ((a, b), (b, a)):
                key = self.tags[src], self.tags[dst]
                order = tuple(legs.index(i) for i in templates[key].inds[n:])
                rho = warm[ix, dst]
                if n > 1:
                    eye = be.eye(prod(dims[1:]), like=rho)
                    rho = be.einsum("Aa,Ii->AIai", rho, eye)
                array = be.reshape(rho / ar.do("linalg.norm", rho), dims * 2)
                arrays[key] = be.transpose(array, (*order, *(i + n for i in order)))
        return arrays

    def transport(self, matrices, maps):
        """Push a directed density through its source map into the output basis."""
        warm = {}
        for (ix, dst), msg in matrices.items():
            if ix in maps:
                left, right = maps[ix]
                source = left if dst == self.ends[ix][1] else right.T
                msg = be.dag(source) @ msg @ source
            if hasattr(msg, "detach"):
                msg = msg.detach()
            if not be.all_finite(msg) or not be.scalar_bool(ar.do("linalg.norm", msg) > 0):
                return None
            warm[ix, dst] = msg
        return warm

    def matrices(self, messages):
        """Order each directed density as (bra layers, ket layers) in the cut basis."""
        matrices = {}
        for ix, (a, b) in self.ends.items():
            legs = self.legs[ix]
            n = len(legs)
            for src, dst in ((a, b), (b, a)):
                msg = messages[self.tags[src], self.tags[dst]]
                if len(msg.inds) != 2 * n or set(msg.inds[n:]) != set(legs):
                    raise ValueError("L2BP message does not match the layered bond")
                order = tuple(msg.inds[n:].index(i) for i in legs)
                data = be.transpose(msg.data, (*order, *(i + n for i in order)))
                matrices[ix, dst] = be.reshape(data, (self.sizes[ix],) * 2)
        return matrices

    def project(self, maps, optimize):
        """Absorb the rectangular maps while contracting each local stack."""
        out = self.state.copy()
        out.exponent = self.network.exponent
        for tid, tensor in out.tensor_map.items():
            tensor.modify(data=self.project_site(tid, maps, optimize))
        return out

    def project_site(self, tid, maps, optimize, *, reopen=None):
        """Leave one chosen edge unprojected for a conditional refit."""
        tensor = self.state.tensor_map[tid]
        factors = [self.network.tensor_map[f] for f in self.factors[tid]]
        outputs, shape, projectors = [], [], []
        for ix in tensor.inds:
            if ix not in self.legs:
                outputs.append(ix)
                shape.append(tensor.ind_size(ix))
            elif ix == reopen or ix not in maps:
                outputs.extend(self.legs[ix])
                shape.append(self.sizes[ix])
            else:
                left, right = maps[ix]
                matrix = left.T if tid == self.ends[ix][0] else right
                new = qtn.rand_uuid()
                data = be.reshape(matrix, (matrix.shape[0], *self.dims[ix]))
                projectors.append(qtn.Tensor(data, inds=(new, *self.legs[ix])))
                outputs.append(new)
                shape.append(matrix.shape[0])
        if projectors:
            # Force a map into one incident factor first. Even a path
            # optimizer that favors the physical link cannot build the
            # whole enlarged site before reducing a virtual edge.
            first = projectors.pop(0)
            candidates = [i for i, f in enumerate(factors) if f.bonds(first)]
            i = min(candidates, key=lambda i: factors[i].size / factors[i].bonds_size(first)**2)
            factors[i] = factors[i] @ first
        value = qtn.tensor_contract(*factors, *projectors, output_inds=outputs, optimize=optimize)
        return be.reshape(value.data, tuple(shape))


def _region(plan, layers, ix, region, cap, *, sender=None):
    """Build a canonical four-layer contraction with separate output legs."""
    state = layers.state
    active = layers.legs[ix]
    # Each logical endpoint can have several virtual legs. Make the
    # flattening order explicit before handing the tree to the batch runner.
    names = {}

    def label(ind, tid, dual):
        key = (ind, tid if ind in active else None, dual and ind not in outer)
        return names.setdefault(key, f"l{len(names)}")

    outer = set(layers.network.outer_inds())
    if sender is None:
        outputs = tuple(label(ind, tid, dual) for dual in (False, True)
                        for tid in layers.ends[ix] for ind in active)
    else:
        # A peeled branch becomes a directed boundary density. Keep its
        # bra legs first, in exactly the same order as the frozen messages.
        outputs = tuple(label(ind, sender, dual) for dual in (True, False) for ind in active)
    sites = [t for t in state.tensor_map if t in region]
    factors = tuple(fid for t in sites for fid in layers.factors[t])
    tensors = []
    for dual in (False, True):
        for t in sites:
            for fid in layers.factors[t]:
                tensor = layers.network.tensor_map[fid]
                inds = tuple(label(ind, t, dual) for ind in tensor.inds)
                tensors.append(qtn.Tensor(tensor.data, inds=inds))
    cuts = []
    for t in sites:
        for edge in state.tensor_map[t].inds:
            if edge == ix or edge not in layers.legs or region.issuperset(layers.ends[edge]):
                continue
            inds = tuple(label(ind, t, dual) for dual in (True, False) for ind in layers.legs[edge])
            cuts.append((edge, t))
            tensors.append(qtn.Tensor(cap((edge, t)), inds=inds))
    if not region:
        # A tree cut separates into the product of its two branch densities.
        for tid in layers.ends[ix]:
            inds = tuple(label(ind, tid, dual) for dual in (True, False) for ind in active)
            cuts.append((ix, tid))
            tensors.append(qtn.Tensor(cap((ix, tid)), inds=inds))
    signature = ("layered", tuple((t.inds, t.shape) for t in tensors))
    network = qtn.TensorNetwork(tensors, virtual=True)
    plan._check_frontier_size(network, "open", (outputs,))
    tree, _, _ = plan._paths.plan_for(
        network, output_inds=outputs, optimize=plan.optimize, signature=signature,
    )
    return tree, factors, tuple(cuts)


@dataclass(frozen=True)
class _Branch:
    level: int
    position: int


def _branch_layouts(plan, layers, bonds, cap, neighbors):
    """Eliminate dangling trees exactly, even for unconverged BP messages."""
    edges = {frozenset(ends): ix for ix, ends in layers.ends.items()}
    counts = _cover_counts(plan)
    paths, branches, jobs, layouts = {}, {}, defaultdict(list), []

    def path(ix, region, sender=None):
        key = ix, region, sender
        if key not in paths:
            paths[key] = _region(plan, layers, ix, region, cap, sender=sender)
        return paths[key]

    def emit(t, edge, inputs):
        tree, factors, cuts = path(edge, frozenset((t,)), t)
        sources = tuple(inputs.get(k, k) for k in cuts)
        key = t, edge, sources
        if key not in branches:
            # Branch references denote earlier contractions. Tuple references
            # point directly to the exterior BP snapshot.
            level = 1 + max((x.level for x in sources if isinstance(x, _Branch)), default=0)
            ref = _Branch(level, len(branches))
            branches[key] = ref
            jobs[level, tree].append((ref, factors, sources))
        return branches[key]

    for ix in bonds:
        pins = layers.ends[ix]
        for region, count in _local_counts(counts, pins, neighbors):
            adj = {t: neighbors[t] & region for t in region}
            queue = [t for t in adj if t not in pins and len(adj[t]) == 1]
            inputs = {}
            while queue:
                t = queue.pop()
                dst, = adj.pop(t)
                edge = edges[frozenset((t, dst))]
                inputs[edge, dst] = emit(t, edge, inputs)
                adj[dst].remove(t)
                if dst not in pins and len(adj[dst]) == 1:
                    queue.append(dst)
            if len(adj) == 2:
                for t in pins:
                    inputs[ix, t] = emit(t, ix, inputs)
                adj.clear()
            tree, factors, cuts = path(ix, frozenset(adj))
            layouts.append((ix, count, tree, factors, tuple(inputs.get(k, k) for k in cuts)))
    return tuple((tree, jobs[level, tree]) for level, tree in sorted(jobs, key=lambda k: k[0])), layouts


def _layered_layouts(plan, layers, bonds, cap):
    """Keep only positions and paths across applications with fresh vertical labels."""
    key = (
        repr(plan.optimize), tuple(bonds), tuple(layers.ends.items()), tuple(layers.factors.items()),
        tuple(layers.network.tensor_map), contraction_signature(layers.network.tensors),
    )
    with plan._lock:
        previous = plan._open_layouts.get("layered")
        if previous is not None and previous[0] == key:
            plan._paths.hits += len(previous[1][1])
            return previous[1]
        neighbors = {t: set() for t in layers.tags}
        for a, b in layers.ends.values():
            neighbors[a].add(b)
            neighbors[b].add(a)
        layouts = _branch_layouts(plan, layers, bonds, cap, neighbors)
        plan._open_layouts["layered"] = key, layouts
        return layouts


def contract_layered(plan, layers, bonds, matrices, psd_project):
    ket = {t: strip_peak(a.data)[0] for t, a in layers.network.tensor_map.items()}
    bra = {t: be.conj(data) for t, data in ket.items()}
    caps = {}

    def cap(key):
        if key not in caps:
            msg = strip_peak(_project_boundary_message(matrices[key]))[0]
            caps[key] = be.reshape(msg, layers.dims[key[0]] * 2)
        return caps[key]

    jobs = defaultdict(list)
    outputs = {ix: tuple(f"{ix}_{leg}" for leg in ("left", "right", "left_bra", "right_bra"))
               for ix in bonds}
    def row(factors, cuts):
        return (*(ket[f] for f in factors), *(bra[f] for f in factors), *(cap(k) for k in cuts))

    branches, layouts = _layered_layouts(plan, layers, bonds, cap)
    for tree, group in branches:
        for start in range(0, len(group), plan.batch_size):
            chunk = group[start:start + plan.batch_size]
            rows = [row(factors, cuts) for _, factors, cuts in chunk]
            values = _contract_rows(plan, tree, rows, layers.network.backend)
            for (ref, _, _), value in zip(chunk, values, strict=True):
                caps[ref] = value
    for ix, count, tree, factors, cuts in layouts:
        jobs[tree].append((ix, count, row(factors, cuts)))
    return _evaluate(plan, jobs, layers.network.backend, outputs, layers.sizes, psd_project)
