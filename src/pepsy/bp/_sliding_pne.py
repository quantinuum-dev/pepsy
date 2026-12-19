"""Bounded partitioned expansions on ordered layers of a scalar network."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from time import perf_counter

import cotengra as ctg
import numpy as np

from .._internal.validation import normalize_integer
from ._compression_utils import CompressionBudgetError


@dataclass(frozen=True)
class PNESeamProjector:
    """Product-mode cap vectors indexed by bond on the two sides of a seam.

    Each mapping value has shape ``(rank, bond_dimension)``. A vector is
    shorthand for rank one. For complex data, supply the desired left and
    right caps explicitly, including any conjugation.
    """

    left: Mapping
    right: Mapping


@dataclass(frozen=True)
class SlidingPNELevel:
    """Estimate and cumulative slab contraction work at a single width."""

    width: int
    estimate: float | complex | tuple[float | complex, float]
    contractions: int
    flops: int
    peak_entries: int
    seconds: float = field(compare=False)


@dataclass(frozen=True)
class SlidingPNEResult:
    """Completed widths and any rejected wider contraction plan."""

    levels: tuple[SlidingPNELevel, ...]
    n_layers: int
    blocked_width: int | None = None
    blocked_peak_entries: int | None = None

    @property
    def estimate(self):
        return self.levels[-1].estimate

    @property
    def exact(self):
        return self.levels[-1].width == self.n_layers


def _layers_and_seams(tn, layers):
    layers = tuple(tuple(layer) for layer in layers)
    if not layers or any(not layer for layer in layers):
        raise ValueError("layers must contain nonempty sets of tensor IDs")
    locations = {tid: i for i, layer in enumerate(layers) for tid in layer}
    if locations.keys() != tn.tensor_map.keys() or len(locations) != sum(map(len, layers)):
        raise ValueError("layers must partition the tensor IDs exactly once")
    seams = [{} for _ in range(len(layers) + 1)]
    for ix, tids in tn.ind_map.items():
        if len(tids) != 2 or any(tn.tensor_map[tid].inds.count(ix) != 1 for tid in tids):
            raise ValueError("Sliding PNE requires a closed network with pairwise bonds")
        left, right = sorted(tids, key=locations.__getitem__)
        gap = locations[right] - locations[left]
        if gap > 1:
            raise ValueError(f"Bond {ix!r} skips a layer; group its endpoints into adjacent layers")
        if gap:
            seams[locations[right]][ix] = (left, right)
    return layers, seams


def _numeric_array(data):
    if not isinstance(data, np.ndarray) or data.dtype.kind not in "iufc":
        raise TypeError("Sliding PNE requires dense NumPy numeric arrays")
    if not np.isfinite(data).all():
        raise ValueError("Sliding PNE requires finite tensors and cap vectors")
    return data


def _seam_caps(tn, seam, projector):
    if projector is None:
        caps = {
            (ix, tid): np.full(tn.ind_size(ix), tn.ind_size(ix) ** -0.5)
            for ix, tids in seam.items()
            for tid in tids
        }
        return ((caps, caps),), np.ones((1, 1))
    if not isinstance(projector, PNESeamProjector):
        raise TypeError("Each projector must be a PNESeamProjector")
    if not seam or projector.left.keys() != seam.keys() or projector.right.keys() != seam.keys():
        raise ValueError("Both projector sides must specify every bond on a nonempty seam")
    left_caps, right_caps = {}, {}
    overlap = None
    rank = None
    for ix, (left, right) in seam.items():
        sides = [
            np.atleast_2d(_numeric_array(x)) for x in (projector.left[ix], projector.right[ix])
        ]
        rank = sides[0].shape[0] if rank is None else rank
        if rank < 1 or any(x.shape != (rank, tn.ind_size(ix)) for x in sides):
            raise ValueError(
                f"Projector caps on {ix!r} must have a common shape (rank, bond_dimension)"
            )
        normalized = []
        # Independent rescaling of each product mode cancels in the overlap
        # inverse. Normalize factors before forming products across the cut.
        for vectors in sides:
            vectors = vectors.astype(np.result_type(vectors, np.float64), copy=False)
            largest = np.maximum(np.abs(vectors.real), np.abs(vectors.imag)).max(
                axis=1, keepdims=True
            )
            if np.any(largest == 0):
                raise ValueError(f"Projector caps on {ix!r} must have nonzero rows")
            vectors = _divide_by_real(vectors, largest)
            normalized.append(vectors / np.linalg.norm(vectors, axis=1, keepdims=True))
        a, b = normalized
        left_caps[ix, left], right_caps[ix, right] = a, b
        pair = b @ a.T
        overlap = pair if overlap is None else overlap * pair
    if np.linalg.matrix_rank(overlap) < rank:
        raise ValueError("Sliding PNE seam modes have a singular overlap matrix")
    caps = tuple(
        (
            {key: rows[i] for key, rows in left_caps.items()},
            {key: rows[i] for key, rows in right_caps.items()},
        )
        for i in range(rank)
    )
    return caps, np.linalg.inv(overlap)


def _divide_by_real(array, scale):
    if np.iscomplexobj(array):
        return array.real / scale + 1j * (array.imag / scale)
    return array / scale


def _scaled(array, exponent=0.0):
    largest = float(np.maximum(np.abs(array.real), np.abs(array.imag)).max())
    if largest == 0:
        return array, -np.inf
    if not np.isfinite(largest) or not np.isfinite(exponent):
        raise FloatingPointError("Sliding PNE produced a non-finite contraction")
    return _divide_by_real(array, largest), exponent + np.log10(largest)


def _scaled_sum(terms):
    scale = max(exponent for _, exponent in terms)
    if scale == -np.inf:
        return np.zeros_like(terms[0][0]), scale
    return _scaled(sum(array * 10.0 ** (exponent - scale) for array, exponent in terms), scale)


def _scaled_product(a, b):
    if a[1] == -np.inf or b[1] == -np.inf:
        return a[0] @ b[0], -np.inf
    return _scaled(a[0] @ b[0], a[1] + b[1])


class _SlabContractions:
    def __init__(self, tn, optimize, sweep_orders, budget):
        self.tn = tn
        self.optimize = optimize
        self.positions = tuple({tid: i for i, tid in enumerate(order)} for order in sweep_orders)
        if any(
            order.keys() != tn.tensor_map.keys() or len(order) != len(ids)
            for order, ids in zip(self.positions, sweep_orders, strict=True)
        ):
            raise ValueError("Each sweep order must contain every tensor ID exactly once")
        self.budget = budget
        self.trees = {}
        self.tensors = {}
        for tid, tensor in tn.tensor_map.items():
            array = _numeric_array(tensor.data)
            self.tensors[tid] = _scaled(array.astype(np.result_type(array, np.float64), copy=False))

    def plan(self, tids):
        selected = set(tids)
        labels, parts, inputs = {}, [], []
        for tid in tids:
            tensor = self.tn.tensor_map[tid]
            internal, external = [], []
            for axis, ix in enumerate(tensor.inds):
                if selected.issuperset(self.tn.ind_map[ix]):
                    internal.append(axis)
                else:
                    external.append((axis, (ix, tid)))
            parts.append((tid, internal, external))
            inputs.append(
                tuple(
                    labels.setdefault(tensor.inds[a], ctg.get_symbol(len(labels))) for a in internal
                )
            )
        orders = tuple(
            tuple(sorted(range(len(tids)), key=lambda i: positions[tids[i]]))
            for positions in self.positions
        )
        sizes = {label: self.tn.ind_size(ix) for ix, label in labels.items()}
        key = tuple(inputs), tuple(sizes.values()), orders
        if key not in self.trees:
            candidates = [
                ctg.array_contract_tree(inputs, output=(), size_dict=sizes, optimize=self.optimize)
            ]
            for order in orders:
                head = order[0]
                path = []
                for following in order[1:]:
                    path.append((head, following))
                    head = len(order) + len(path) - 1
                candidates.append(ctg.ContractionTree.from_path(inputs, (), sizes, ssa_path=path))
            feasible = [
                t for t in candidates if self.budget is None or t.peak_size() <= self.budget
            ]
            self.trees[key] = (
                min(feasible, key=lambda t: (t.total_flops(), t.peak_size()))
                if feasible
                else min(candidates, key=lambda t: t.peak_size())
            )
        return parts, self.trees[key]

    def contract(self, plan, caps):
        parts, tree = plan
        arrays, exponent = [], 0.0
        for tid, internal, external in parts:
            data, shift = self.tensors[tid]
            exponent += shift
            if external:
                args = [data, list(range(data.ndim))]
                for axis, key in external:
                    args.extend((caps[key], [axis]))
                data = np.einsum(*args, internal, optimize=True)
            arrays.append(data)
        options = dict(backend="numpy", strip_exponent=True, check_zero=True)
        if tree.sliced_inds:
            # Scale and sum each slice independently, including exact zeros.
            total = np.zeros(()), -np.inf
            for i in range(tree.multiplicity):
                slice_value, slice_exponent = tree.contract_slice(arrays, i, **options)
                total = _scaled_sum((total, _scaled(np.asarray(slice_value), slice_exponent)))
            value, shift = total
        else:
            value, shift = tree.contract(arrays, **options)
        return _scaled(np.asarray(value), exponent + shift)


def _value(scaled, exponent, strip_exponent):
    array, scale = scaled
    mantissa = array.item()
    if not mantissa:
        return (mantissa, 0.0) if strip_exponent else mantissa
    scale += exponent
    if strip_exponent:
        return mantissa, float(scale)
    with np.errstate(over="ignore"):
        magnitude = np.power(10.0, scale)
    if not np.isfinite(magnitude) or magnitude == 0:
        raise FloatingPointError(
            "Sliding PNE estimate is outside float64 range; use strip_exponent=True"
        )
    return mantissa * float(magnitude)


def sliding_partitioned_expand(
    tn,
    layers,
    *,
    max_width,
    projectors=None,
    optimize="greedy",
    sweep_orders=(),
    max_peak_entries=None,
    strip_exponent=False,
) -> SlidingPNEResult:
    """Contract a layered scalar network with bounded runs of complementary projectors.

    ``layers`` is an ordered partition of the tensor IDs. Bonds may be within
    a layer or between consecutive layers. At width ``w`` the expansion
    keeps all terms whose runs of Q seams span at most ``w`` layers. The
    full-width endpoint contracts the original scalar exactly.

    ``projectors`` maps interior cut numbers to :class:`PNESeamProjector`.
    Cut 1 follows the first layer. Unspecified cuts use uniform rank-one
    product caps. Use ``sweep_orders`` to offer additional tensor-ID paths
    alongside the Cotengra optimizer. If a new width exceeds
    ``max_peak_entries``, return completed widths and report the blocked
    width. Raise ``CompressionBudgetError`` if even width one exceeds it.

    The input is a closed dense NumPy network. Scalar and small-matrix
    reductions use at least double precision. With ``strip_exponent=True``
    each estimate is a mantissa and a base-ten exponent.
    """
    started = perf_counter()
    max_width = normalize_integer(max_width, name="max_width")
    layers, seams = _layers_and_seams(tn, layers)
    length = len(layers)
    if not 1 <= max_width <= length:
        raise ValueError("max_width must be between one and the number of layers")
    if max_peak_entries is not None:
        max_peak_entries = normalize_integer(max_peak_entries, name="max_peak_entries")
        if max_peak_entries < 1:
            raise ValueError("max_peak_entries must be positive")
    projectors = {} if projectors is None else dict(projectors)
    if any(not 1 <= normalize_integer(cut, name="projector cut") < length for cut in projectors):
        raise ValueError("projectors must be keyed by interior cut numbers")
    cuts = tuple(_seam_caps(tn, seam, projectors.get(i)) for i, seam in enumerate(seams))
    contractions = _SlabContractions(
        tn, optimize, tuple(map(tuple, sweep_orders)), max_peak_entries
    )
    intact, residue, levels = {}, {}, []
    jobs = flops = peak = 0
    for width in range(1, max_width + 1):
        plans = [
            contractions.plan(tuple(tid for layer in layers[i : i + width] for tid in layer))
            for i in range(length - width + 1)
        ]
        largest = max(int(tree.peak_size()) for _, tree in plans)
        if max_peak_entries is not None and largest > max_peak_entries:
            if not levels:
                raise CompressionBudgetError(
                    f"PNE width {width} needs {largest} estimated live entries, "
                    f"exceeding max_peak_entries={max_peak_entries}"
                )
            return SlidingPNEResult(tuple(levels), length, width, largest)
        peak = max(peak, largest)
        for i, plan in enumerate(plans):
            j = i + width
            left, _ = cuts[i]
            right, inverse = cuts[j]
            elements = [contractions.contract(plan, a[1] | b[0]) for a in left for b in right]
            scale = max(exponent for _, exponent in elements)
            if scale == -np.inf:
                matrix = np.zeros((len(left), len(right)), dtype=inverse.dtype)
                intact[i, j] = matrix, scale
            else:
                matrix = np.array([x * 10.0 ** (e - scale) for x, e in elements]).reshape(
                    len(left), len(right)
                )
                intact[i, j] = _scaled(matrix @ inverse, scale)
            jobs += len(elements)
            flops += len(elements) * int(plan[1].total_flops())
            # Resolve the first P inside the slab so the remaining term
            # has Q at every interior seam. Each matrix uses P at its ends.
            terms = [intact[i, j]]
            for mid in range(i + 1, j):
                scaled, exponent = _scaled_product(residue[i, mid], intact[mid, j])
                terms.append((-scaled, exponent))
            residue[i, j] = _scaled_sum(terms)
        if width == length:
            estimate = intact[0, length]
        else:
            prefix = [(np.ones(1), 0.0)]
            for j in range(1, length + 1):
                prefix.append(
                    _scaled_sum(
                        [
                            _scaled_product(prefix[i], residue[i, j])
                            for i in range(max(0, j - width), j)
                        ]
                    )
                )
            estimate = prefix[-1]
        levels.append(
            SlidingPNELevel(
                width,
                _value(estimate, tn.exponent, strip_exponent),
                jobs,
                flops,
                peak,
                perf_counter() - started,
            )
        )
    return SlidingPNEResult(tuple(levels), length)
