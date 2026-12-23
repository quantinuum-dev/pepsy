"""Reduced-tensor update environments for SU- or BP-closed PEPS.

The finite-system exact contraction is the reference for the reduced
loop-cluster update plan. The local cluster approximation retains the same
QR/LQ-reduced open legs, replacing only the exterior contraction with either
SU density closures or directed D2BP matrix messages. When neither closure is
supplied, the public preparation and compression helpers can run a fresh D2BP
solve before constructing the local environment.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
import math
from typing import Any, TypeAlias
import warnings

import numpy as np
import autoray as ar

from ..backends.config import _ensure_dense_backend_dispatch
from ._backend import (
    abs as _backend_abs,
    all_finite as _all_finite,
    array as _backend_array,
    cast_like as _cast_like,
    conj as _conj,
    copy as _backend_copy,
    dag as _dag,
    einsum as _einsum,
    eye as _eye,
    is_complex as _is_complex,
    native as _native,
    normalize_message_pairs as _normalize_message_pairs,
    ones as _ones,
    real as _real,
    reshape as _reshape,
    scalar_bool as _scalar_bool,
    scalar_float as _scalar_float,
    scalar_int as _scalar_int,
    transpose as _transpose,
    zeros as _zeros,
    lstsq_solution as _lstsq_solution,
)
from ._compression_utils import (
    aggregate_costs,
    contract_many_with_preflight,
    contract_with_preflight,
    cost_check_requested,
    ContractionPlanCache,
    prepare_working_network,
    resolve_d2bp_boundaries,
    validate_cost_options,
)
from ._symmray import align_message_to_bond as _align_message_to_bond
from ._symmray import from_blocks_compatible as _from_blocks_compatible
from ._symmray import is_symmray_array

__all__ = [
    "ExactReducedUpdateProblem",
    "ReducedEnvironmentUpdateProblem",
    "ReducedLoopClusterGateResult",
    "LoopClusterReducedUpdateProblem",
    "LoopClusterTerm",
    "ReducedALSSolution",
    "ReducedBondPair",
    "ReducedLoopClusterCache",
    "ReducedLoopClusterCompressionResult",
    "ReducedUpdateProblem",
    "SUClusterReducedUpdateProblem",
    "apply_reduced_loop_cluster_gate",
    "compress_reduced_loop_cluster",
    "exact_reduced_update_problem",
    "loop_cluster_reduced_update_problem",
    "prepare_reduced_bond_pair",
    "solve_reduced_als",
    "su_cluster_reduced_update_problem",
]


def _copy_array(value):
    # Autoray's Torch copy is detach().clone(). Reduced evolution must keep
    # derivatives through copied targets and, especially, extracted SU values.
    value = _native(value)
    return value.clone() if ar.infer_backend(value) == 'torch' else _backend_copy(value)


def _require_bool(name: str, value: bool) -> None:
    """Validate a public boolean option without accepting integer lookalikes."""
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool")


def _copy_boundary_messages(boundary_messages):
    """Copy and validate a directed D2BP message dictionary."""
    if not hasattr(boundary_messages, "items"):
        raise TypeError(
            "boundary_messages must be a mapping keyed by "
            "(bond_index, destination_tid)"
        )

    copied = {}
    for key, message in boundary_messages.items():
        if not isinstance(key, tuple) or len(key) != 2:
            raise ValueError(
                "D2BP boundary message keys must be "
                "(bond_index, destination_tid) tuples; got "
                f"{key!r}"
            )
        copied[key] = _copy_array(message)
    return copied


def _site_physical_inds(tn, site, which=None) -> tuple[str, ...]:
    """Return the local physical indices for a PEPS or PEPO site.

    PEPS expose one physical index through ``site_ind``.  PEPOs expose their
    operator legs separately. A one-sided selector retains only the acted
    leg in the reduced factors; the other physical leg stays on Q.
    """
    if hasattr(tn, "site_ind"):
        if which is not None:
            raise ValueError("which selects a PEPO operator leg, not a PEPS physical leg")
        return (tn.site_ind(site),)
    if hasattr(tn, "lower_ind") and hasattr(tn, "upper_ind"):
        if which in {"lower", "upper"}:
            return (getattr(tn, which + "_ind")(site),)
        if which not in {None, "both"}:
            raise ValueError("which must be 'upper', 'lower', 'both', or None")
        return (tn.lower_ind(site), tn.upper_ind(site))
    raise TypeError(
        "reduced bond updates require a PEPS-like tensor network exposing "
        "site_ind(), or a PEPO exposing lower_ind()/upper_ind()"
    )


def _replace_tensor(tn, tid, tensor) -> None:
    """Replace one tensor while preserving its tensor id and network owner."""
    tn.pop_tensor(tid)
    tn.add_tensor(tensor, tid=tid, virtual=True)


def _project_boundary_message(message, *, psd_floor: float = 0.0):
    """Hermitian/PSD-project one dense D2 boundary message."""
    message = 0.5 * (message + _dag(message))
    if is_symmray_array(message):
        blocks = {}
        for sector, block in message.blocks.items():
            if len(sector) != 2 or sector[0] != sector[1]:
                raise ValueError(
                    "native D2BP boundary messages must be charge-preserving"
                )
            block = 0.5 * (block + _dag(block))
            eigenvalues, eigenvectors = ar.do("linalg.eigh", block)
            scale = (
                max(
                    1.0,
                    _scalar_float(ar.do("max", _backend_abs(eigenvalues))),
                )
                if eigenvalues.shape[0]
                else 1.0
            )
            floor = float(psd_floor) * scale
            projected = ar.do(
                "maximum",
                eigenvalues,
                _backend_array(floor, like=eigenvalues),
            )
            blocks[sector] = (eigenvectors * projected) @ _dag(eigenvectors)
        return _from_blocks_compatible(
            type(message),
            blocks,
            duals=message.indices,
            charge=getattr(message, "charge", None),
            symmetry=getattr(message, "symmetry", None),
        )
    eigenvalues, eigenvectors = ar.do("linalg.eigh", message)
    scale = (
        max(1.0, _scalar_float(ar.do("max", _backend_abs(eigenvalues))))
        if eigenvalues.shape[0]
        else 1.0
    )
    floor = float(psd_floor) * scale
    projected = ar.do(
        "maximum",
        eigenvalues,
        _backend_array(floor, like=eigenvalues),
    )
    message = (eigenvectors * projected) @ _dag(eigenvectors)
    return 0.5 * (message + _dag(message))


def _single_tid(tn, site):
    tids = tuple(tn._get_tids_from_tags((tn.site_tag(site),), "any"))
    if len(tids) != 1:
        raise ValueError(
            f"expected exactly one tensor for site {site!r}, found {tids!r}"
        )
    return tids[0]


def _reordered(tensor, inds):
    tensor = tensor.copy()
    tensor.transpose_(*inds)
    return tensor


def _open_environment_data(environment):
    """Return ``E`` data ordered as ket ``(r_L, r_R)`` then bra legs.

    The dense compatibility metric reorders these axes to put bra indices on
    matrix rows and ket indices on columns. Keeping this convention explicit
    prevents accidental transposes when passing ``E`` to Quimb ALS.
    """
    # Unwrap a labeled Quimb tensor only. Torch Tensor.data detaches autograd,
    # and NumPy ndarray.data exposes a memoryview rather than the array.
    data = environment.data if hasattr(environment, "inds") else environment
    return _native(data)


def _open_environment_tensor(pair: "ReducedBondPair", data):
    """Build a public Quimb tensor for a reduced open environment."""
    import quimb.tensor as qtn

    left_dim, _, _, right_dim = pair.theta_shape
    data = _native(data)
    expected = (
        left_dim,
        right_dim,
        left_dim,
        right_dim,
    )
    if data.shape != expected:
        raise ValueError(
            f"open reduced environment has shape {data.shape}, expected {expected}"
        )
    return qtn.Tensor(
        data,
        inds=(
            pair.reduced_left_ind,
            pair.reduced_right_ind,
            pair.reduced_left_bra_ind,
            pair.reduced_right_bra_ind,
        ),
    )


def _hermitian_open_environment(pair: "ReducedBondPair", environment):
    """Hermitian-symmetrize an open environment without adding physical legs."""
    data = _open_environment_data(environment)
    if is_symmray_array(data):
        data = 0.5 * (
            data
            + _transpose(_conj(data), (2, 3, 0, 1))
        )
        return _open_environment_tensor(pair, data)
    left_dim, _, _, right_dim = pair.theta_shape
    matrix = _reshape(
        _transpose(data, (2, 3, 0, 1)),
        (left_dim * right_dim, left_dim * right_dim),
    )
    matrix = 0.5 * (matrix + _dag(matrix))
    data = _transpose(
        _reshape(matrix, (left_dim, right_dim, left_dim, right_dim)),
        (2, 3, 0, 1),
    )
    return _open_environment_tensor(pair, data)


def _open_environment_quadratic(pair: "ReducedBondPair", environment, theta):
    """Evaluate ``theta.H @ N_red @ theta`` from the smaller open tensor."""
    data = _open_environment_data(environment)
    theta = _native(theta)
    expected = pair.theta_shape
    if theta.shape != expected:
        raise ValueError(
            f"reduced tensor has shape {theta.shape}, expected {expected}"
        )
    return _scalar_float(
        _real(_einsum("abAB,ApqB,apqb->", data, _conj(theta), theta))
    )


def _open_environment_apply(pair: "ReducedBondPair", environment, theta):
    """Apply the implicit-physical-identity reduced metric to ``theta``."""
    data = _open_environment_data(environment)
    theta = _native(theta)
    expected = pair.theta_shape
    if theta.shape != expected:
        raise ValueError(
            f"reduced tensor has shape {theta.shape}, expected {expected}"
        )
    return _einsum("abAB,apqb->ApqB", data, theta)


class _LazyReducedMetric:
    """Lazy compatibility view of the implicit-physical-identity metric."""

    __array_priority__ = 1000

    def __init__(self, pair: "ReducedBondPair", environment):
        self.pair = pair
        self.environment = environment
        size = int(np.prod(pair.theta_shape))
        self.shape = (size, size)

    @property
    def dtype(self):
        return _open_environment_data(self.environment).dtype

    def to_dense(self):
        """Materialize ``N_red`` for an explicitly dense consumer."""
        return _metric_from_environment(self.pair, self.environment)

    def __array__(self, dtype=None):
        metric = self.to_dense()
        return metric.astype(dtype, copy=False) if dtype is not None else metric

    def __matmul__(self, other):
        return self.to_dense() @ other

    def __rmatmul__(self, other):
        return other @ self.to_dense()

    def __sub__(self, other):
        return self.to_dense() - other

    def __rsub__(self, other):
        return other - self.to_dense()

    def __add__(self, other):
        return self.to_dense() + other

    def __radd__(self, other):
        return other + self.to_dense()

    def __getitem__(self, item):
        return self.to_dense()[item]

    def __getattr__(self, name):
        # Preserve common ndarray attributes for existing callers. Any such
        # request is an explicit dense-consumer signal and may materialize N.
        return getattr(self.to_dense(), name)


class _LazyReducedVector:
    """Lazy compatibility view of ``N_red @ vector``."""

    __array_priority__ = 1000

    def __init__(self, pair: "ReducedBondPair", environment, theta):
        self.pair = pair
        self.environment = environment
        self.theta = _copy_array(theta)
        self.shape = (int(np.prod(pair.theta_shape)),)

    @property
    def dtype(self):
        return _open_environment_data(self.environment).dtype

    def to_dense(self):
        return _open_environment_apply(self.pair, self.environment, self.theta).reshape(-1)

    def __array__(self, dtype=None):
        vector = self.to_dense()
        return vector.astype(dtype, copy=False) if dtype is not None else vector


def _metric_views(pair, environment, target, *, materialize_metric: bool):
    """Return compatibility ``(metric, linear_term)`` views."""
    if materialize_metric:
        metric = _metric_from_environment(pair, environment)
        linear_term = metric @ target.reshape(-1)
    else:
        metric = _LazyReducedMetric(pair, environment)
        linear_term = _LazyReducedVector(pair, environment, target)
    return metric, linear_term


class _ReducedUpdateProblemMixin:
    """Shared public diagnostics for all reduced-update problem variants."""

    @property
    def shape(self) -> tuple[int, int, int, int]:
        """Joint reduced-tensor shape ``(r_L, p_L, p_R, r_R)``."""
        return self.pair.theta_shape

    def dense_metric(self):
        """Return the physical-identity-expanded metric ``N_red``.

        This is an explicit materialization point. Native Quimb ALS does not
        call it and instead consumes :attr:`environment` directly.
        """
        return _dense_problem_metric(self)

    def dense_linear_term(self):
        """Return the dense vector ``b_red = N_red @ target``."""
        return _dense_problem_linear_term(self, self.dense_metric())

    @property
    def target_norm(self) -> float:
        """Return the environment-weighted norm of the gate target."""
        if self.metric is None or isinstance(self.metric, _LazyReducedMetric):
            return _open_environment_quadratic(
                self.pair,
                self.environment,
                self.target,
            )
        target = self.target.reshape(-1)
        metric = _native(self.metric)
        return _scalar_float(
            _real(_einsum("i,ij,j->", _conj(target), metric, target))
        )

    def cost(self, theta) -> float:
        """Return the environment-weighted squared target error."""
        if self.metric is None or isinstance(self.metric, _LazyReducedMetric):
            theta = _native(theta)
            if is_symmray_array(theta):
                theta = theta.copy_with(indices=self.target.indices)
                theta.fill_missing_blocks()
            delta = theta - self.target
            return _open_environment_quadratic(self.pair, self.environment, delta)
        delta = _native(theta).reshape(-1) - self.target.reshape(-1)
        metric = _native(self.metric)
        return _scalar_float(
            _real(_einsum("i,ij,j->", _conj(delta), metric, delta))
        )


@dataclass
class ReducedLoopClusterCache:
    """Cache Quimb loop geometry for one reduced active bond.

    The generalized-loop search depends only on the tensor topology and the
    selected active bond, not on tensor values, BP messages, or the gate. A
    cutoff sweep such as ``0, 4, 6, 8, 10`` would otherwise rerun Quimb's
    breadth-first region search from the active pair for every cutoff. This
    cache keeps the transformed loop network, reuses a previously generated
    larger cutoff for smaller cutoffs, and caches the associated
    inclusion-exclusion region counts.

    For an increasing cutoff sweep, call :meth:`precompute` once at the
    largest desired cutoff before building the individual environments. The
    geometry still comes from Quimb's public ``gen_gloops`` and
    ``gen_region_counts`` APIs; this class only reuses their topology-only
    results.
    """

    loops_by_max_size: dict[int, tuple[frozenset[Any], ...]] = field(
        default_factory=dict
    )
    counted_regions: dict[
        tuple[frozenset[frozenset[Any]], bool],
        tuple[tuple[frozenset[Any], int], ...],
    ] = field(default_factory=dict)
    _topology_signature: Any = field(default=None, init=False, repr=False)
    _loop_tn: Any = field(default=None, init=False, repr=False)
    _all_loops: tuple[frozenset[Any], ...] = field(
        default_factory=tuple,
        init=False,
        repr=False,
    )
    _generated_max_size: int = field(default=-1, init=False, repr=False)

    @staticmethod
    def _signature(pair: "ReducedBondPair"):
        """Return the topology and active-bond identity for ``pair``."""
        return (
            frozenset(pair.tn.tensor_map),
            frozenset(
                (index, frozenset(tids))
                for index, tids in pair.tn.ind_map.items()
                if len(tids) > 1
            ),
            pair.left_tid,
            pair.right_tid,
            pair.bond_ind,
        )

    def _check_pair(self, pair: "ReducedBondPair") -> None:
        """Prepare the active-bond loop network and reject mismatched pairs."""
        signature = self._signature(pair)
        if self._topology_signature is None:
            import quimb.tensor as qtn

            loop_tn = pair.tn.copy()
            loop_tn.tensor_map[pair.right_tid].reindex_({
                pair.bond_ind: qtn.rand_uuid(),
            })
            self._topology_signature = signature
            self._loop_tn = loop_tn
        elif signature != self._topology_signature:
            raise ValueError(
                "ReducedLoopClusterCache belongs to a different tensor-network "
                "topology or active bond; create a fresh cache"
            )

    @property
    def generated_max_size(self) -> int:
        """Largest generalized-loop cutoff generated so far."""
        return self._generated_max_size

    @property
    def raw_loop_count(self) -> int:
        """Number of unique raw Quimb loop regions currently cached."""
        return len(self._all_loops)

    def clear(self) -> None:
        """Clear cached topology, loop regions, and counting numbers."""
        self.loops_by_max_size.clear()
        self.counted_regions.clear()
        self._topology_signature = None
        self._loop_tn = None
        self._all_loops = ()
        self._generated_max_size = -1

    def loops_for(
        self,
        pair: "ReducedBondPair",
        max_loop_size: int,
    ) -> tuple[frozenset[Any], ...]:
        """Return all cached Quimb loop regions up to ``max_loop_size``."""
        if not isinstance(max_loop_size, (int, np.integer)) or max_loop_size < 0:
            raise ValueError("max_loop_size must be a nonnegative integer")
        max_loop_size = int(max_loop_size)
        self._check_pair(pair)
        if max_loop_size == 0:
            return ()

        if max_loop_size > self._generated_max_size:
            loops = tuple(
                frozenset(loop)
                for loop in self._loop_tn.gen_gloops(
                    max_size=max_loop_size,
                    tids=(pair.left_tid, pair.right_tid),
                    grow_from="alldangle",
                )
            )
            self._all_loops = tuple(
                sorted(set(loops), key=_region_sort_key)
            )
            self._generated_max_size = max_loop_size

        try:
            return self.loops_by_max_size[max_loop_size]
        except KeyError:
            loops = tuple(
                loop
                for loop in self._all_loops
                if len(loop) <= max_loop_size
            )
            self.loops_by_max_size[max_loop_size] = loops
            return loops

    def precompute(
        self,
        pair: "ReducedBondPair",
        max_loop_size: int,
    ) -> tuple[frozenset[Any], ...]:
        """Generate and retain geometry through one largest desired cutoff."""
        return self.loops_for(pair, max_loop_size)

    def regions_for(
        self,
        pair: "ReducedBondPair",
        *,
        max_loop_size: int,
        base_radius: int,
        include_full_system: bool | None,
        autocomplete: bool,
        max_cluster_size: int | None = None,
        tree_reduction: bool = True,
        cluster_mode: str = "graphdistance",
        fillin: bool | int = False,
    ):
        """Return counted active-anchored regions and raw loop regions."""
        from quimb.tensor.belief_propagation.regions import gen_region_counts

        anchor = frozenset(
            {pair.left_tid, pair.right_tid, *pair._cluster_tids(
                base_radius, mode=cluster_mode, fillin=fillin,
            )}
        )
        if max_cluster_size is not None:
            if not isinstance(max_cluster_size, (int, np.integer)):
                raise ValueError("max_cluster_size must be a nonnegative integer")
            max_cluster_size = int(max_cluster_size)
            if max_cluster_size < len(anchor):
                raise ValueError(
                    "max_cluster_size cannot be smaller than the base cluster "
                    f"size {len(anchor)}"
                )
        known_tids = frozenset(pair.tn.tensor_map)
        regions = {anchor}

        if include_full_system is None:
            include_full_system = (
                max_loop_size >= len(known_tids)
                if max_cluster_size is None
                else max_cluster_size >= len(known_tids)
            )

        # Once the paper-facing cutoff covers every tensor, the inclusion-
        # exclusion sum contains the full-system region with unit weight and
        # all nested regions cancel. Contracting that one open full-system
        # region directly is algebraically identical, and avoids asking
        # ``gen_gloops`` to enumerate every possible loop on larger lattices.
        # Keep this shortcut restricted to the non-reduced path: tree
        # reduction is an approximation for intermediate regions and should
        # not silently change the full-system endpoint.
        if (
            include_full_system
            and not tree_reduction
            and max_cluster_size is not None
            and max_cluster_size >= len(known_tids)
        ):
            return ((known_tids, 1),), ()

        loop_cutoff = (
            max_loop_size if max_cluster_size is None else max_cluster_size
        )
        loop_regions = self.loops_for(pair, loop_cutoff)
        if max_cluster_size is not None:
            loop_regions = tuple(
                loop
                for loop in loop_regions
                if len(anchor | loop) <= max_cluster_size
            )
        for loop in loop_regions:
            unknown_tids = loop.difference(known_tids)
            if unknown_tids:
                raise RuntimeError(
                    "quimb generated a loop region with unknown tensor ids: "
                    f"{unknown_tids!r}"
                )
            region = frozenset(anchor | loop)
            if region != anchor:
                regions.add(region)

        if include_full_system:
            regions.add(known_tids)

        region_key = (frozenset(regions), bool(autocomplete))
        try:
            region_counts = self.counted_regions[region_key]
        except KeyError:
            region_counts = tuple(
                sorted(
                    gen_region_counts(
                        sorted(regions, key=_region_sort_key),
                        autocomplete=autocomplete,
                    ),
                    key=lambda item: _region_sort_key(item[0]),
                )
            )
            self.counted_regions[region_key] = region_counts

        if tree_reduction:
            reduced_counts: dict[frozenset[Any], int] = {}
            for region, count in region_counts:
                reduced = _reduce_tree_like_region(
                    pair,
                    region,
                    protected_tids=anchor,
                )
                reduced_counts[reduced] = reduced_counts.get(reduced, 0) + int(
                    count
                )
            region_counts = tuple(
                sorted(
                    (
                        (region, count)
                        for region, count in reduced_counts.items()
                        if count
                    ),
                    key=lambda item: _region_sort_key(item[0]),
                )
            )

        return region_counts, tuple(
            sorted(
                {
                    loop
                    for loop in loop_regions
                    if frozenset(anchor | loop) != anchor
                },
                key=_region_sort_key,
            )
        )


def _reduce_tree_like_region(
    pair: "ReducedBondPair",
    region,
    *,
    protected_tids: frozenset[Any],
) -> frozenset[Any]:
    """Prune non-target dangling tensors from a counted region.

    ``gen_gloops`` already generates 2-core generalized loops. Intersection
    closure can still create tree-like appendages, which reduce to BP boundary
    messages at a fixed point. The active/base support remains protected.
    """
    remaining = set(region)
    protected_tids = set(protected_tids)
    degree = {tid: 0 for tid in remaining}
    neighbors = {tid: set() for tid in remaining}
    for index, tids in pair.tn.ind_map.items():
        if index == pair.bond_ind or len(tids) != 2:
            continue
        left, right = tuple(tids)
        if left in remaining and right in remaining:
            neighbors[left].add(right)
            neighbors[right].add(left)
            degree[left] += 1
            degree[right] += 1

    queue = deque(
        tid
        for tid in remaining
        if tid not in protected_tids and degree[tid] < 2
    )
    while queue:
        tid = queue.popleft()
        if tid not in remaining or tid in protected_tids:
            continue
        remaining.remove(tid)
        for neighbor in neighbors[tid]:
            if neighbor in remaining:
                degree[neighbor] -= 1
                if neighbor not in protected_tids and degree[neighbor] < 2:
                    queue.append(neighbor)
    return frozenset(remaining)


class _OpenCluster:
    """Build double layers for one frozen state, sharing bras and cut messages.

    The cache lifetime is one environment evaluation. Only the contraction
    trees and region memberships may outlive the input state.
    """

    def __init__(self, tn, su_gauges, boundary_messages, ket_inds, *,
                 replacements=None, bra_inds=None):
        self.tn = tn
        self.su_gauges = su_gauges
        self.boundary_messages = boundary_messages
        self.replacements = {} if replacements is None else replacements
        self.dual = _stable_dual_index_map(tn, set(tn.inner_inds()) | set(ket_inds))
        if bra_inds is not None:
            self.dual.update(zip(ket_inds, bra_inds, strict=True))
        self.outputs = (*ket_inds, *(self.dual[ix] for ix in ket_inds))
        self.bras = {}
        self.caps = {}

    def _su_boundary_message(self, index: str, inside_tid):
        """Return the unnormalized two-norm SU closure on one cut bond."""
        try:
            gauge = self.su_gauges[index]
        except KeyError as exc:
            raise ValueError(
                "SU-boundary cluster needs a stored gauge for each cut "
                f"virtual bond; missing gauge for {index!r}"
            ) from exc

        if is_symmray_array(gauge) and hasattr(gauge, "blocks"):
            from .gauges import _d2bp_diagonal_message

            return _d2bp_diagonal_message(
                self.tn,
                index,
                inside_tid,
                gauge,
            )

        gauge = _native(gauge)
        if gauge.ndim != 1 or gauge.shape != (self.tn.ind_size(index),):
            raise ValueError(
                f"SU gauge for {index!r} has shape {gauge.shape}, expected "
                f"({self.tn.ind_size(index)},)"
            )
        if _is_complex(gauge):
            if _scalar_float(
                ar.do("max", _backend_abs(ar.do("imag", gauge)))
            ) > 1e-12:
                raise ValueError(
                    f"SU gauge for {index!r} must be a finite real vector"
                )
            gauge = _real(gauge)
        if not _all_finite(gauge):
            raise ValueError(
                f"SU gauge for {index!r} must be a finite real vector"
            )
        if _scalar_bool(ar.do("any", gauge < 0.0)):
            raise ValueError(
                f"SU gauge for {index!r} must be nonnegative"
            )

        # gauge_simple_insert has put sqrt(lambda) on both endpoint tensors.
        # The discarded endpoint's two-layer (D2) SU environment is therefore
        # diag(lambda), with bra index first and ket index second.
        message = ar.do("diag", _real(gauge))
        reference = self.tn.tensor_map[tuple(self.tn.ind_map[index])[0]].data
        return _cast_like(message, reference)

    def _boundary_message(self, index: str, inside_tid: Any):
        """Return the D2 boundary closure for a cluster cut.

        D2BP stores directed messages as messages[index, destination_tid].
        The destination is the tensor retained inside the local cluster, so
        the selected message is the contraction of the omitted exterior into
        that tensor.
        """
        if self.boundary_messages is None:
            return self._su_boundary_message(index, inside_tid)

        key = (index, inside_tid)
        try:
            message = self.boundary_messages[key]
        except KeyError as exc:
            raise ValueError(
                "D2BP boundary cluster needs a message for every cut bond; "
                f"missing directed message {key!r}"
            ) from exc

        message = _native(message)
        expected = (self.tn.ind_size(index),) * 2
        if message.shape != expected:
            raise ValueError(
                f"D2BP boundary message {key!r} has shape {message.shape}, "
                f"expected {expected}"
            )
        if not _all_finite(message):
            raise ValueError(
                f"D2BP boundary message {key!r} contains non-finite values"
            )
        reference = self.tn.tensor_map[inside_tid].data
        return _cast_like(message, reference)

    def network(self, tids):
        """Keep the same outputs and close just the omitted exterior."""
        import quimb.tensor as qtn

        tensors = []
        for tid in tids:
            ket = self.replacements.get(tid, self.tn.tensor_map[tid])
            tensors.append(ket)
            if tid not in self.bras:
                bra = ket.conj()
                bra.reindex_({i: self.dual[i] for i in ket.inds if i in self.dual})
                self.bras[tid] = bra
        environment = qtn.TensorNetwork((*tensors, *(self.bras[t] for t in tids)))
        outer = set(environment.outer_inds()).difference(self.outputs)
        boundary_inds = []
        for ix in self.tn.inner_inds():
            if ix not in outer:
                continue
            ixc = self.dual[ix]
            if ixc not in outer:
                raise RuntimeError(f"cluster boundary index {ix!r} lacks its bra leg")
            inside = [tid for tid in self.tn.ind_map[ix] if tid in tids]
            if len(inside) != 1:
                raise RuntimeError(
                    f"cluster boundary index {ix!r} has "
                    f"{len(inside)} retained endpoints; expected one"
                )
            key = ix, inside[0]
            if key not in self.caps:
                self.caps[key] = self._boundary_message(*key)
            environment.add_tensor(qtn.Tensor(self.caps[key], inds=(ixc, ix)))
            boundary_inds.append(ix)
        return environment, tuple(boundary_inds)


@dataclass
class ReducedBondPair:
    """QR/LQ reduced representation of one PEPS or PEPO bond.

    ``tn`` is the physical PEPS with all supplied external SU gauges inserted.
    On the selected bond, ``q_left @ r_left`` and ``l_right @ q_right``
    reconstruct its two original site tensors exactly. The reduced tensors have
    canonical index layouts ``(r_left, physical_left, bond)`` and
    ``(bond, physical_right, r_right)``. With one-sided PEPO ``which``, the
    untouched physical leg stays on Q. With ``which=None`` or ``'both'``,
    ``tn`` fuses both operator legs temporarily and reconstruction unfuses them.
    """

    tn: Any
    where: tuple[Any, Any]
    left_tid: Any
    right_tid: Any
    bond_ind: str
    physical_left_ind: str
    physical_right_ind: str
    reduced_left_ind: str
    reduced_right_ind: str
    reduced_left_bra_ind: str
    reduced_right_bra_ind: str
    q_left: Any
    r_left: Any
    l_right: Any
    q_right: Any
    left_original_inds: tuple[str, ...]
    right_original_inds: tuple[str, ...]
    physical_left_original_inds: tuple[str, ...]
    physical_right_original_inds: tuple[str, ...]
    physical_left_original_dims: tuple[int, ...]
    physical_right_original_dims: tuple[int, ...]
    input_mode: str
    su_gauges: dict[str, Any]
    boundary_messages: dict[tuple[str, Any], Any] | None
    bp_info: dict[str, Any] | None = None
    loop_cache: ReducedLoopClusterCache = field(
        default_factory=ReducedLoopClusterCache,
        repr=False,
    )
    which: str | None = None

    @property
    def bond_dimension(self) -> int:
        """The retained dimension of the active virtual bond."""
        return self.r_left.ind_size(self.bond_ind)

    @property
    def theta_shape(self) -> tuple[int, int, int, int]:
        """Shape of the joint reduced tensor ``Theta = R_L L_R``."""
        return (
            self.q_left.ind_size(self.reduced_left_ind),
            self.r_left.ind_size(self.physical_left_ind),
            self.l_right.ind_size(self.physical_right_ind),
            self.q_right.ind_size(self.reduced_right_ind),
        )

    def theta(self) -> Any:
        """Return the current joint reduced tensor in canonical index order."""
        theta = self.r_left @ self.l_right
        theta = _reordered(
            theta,
            (
                self.reduced_left_ind,
                self.physical_left_ind,
                self.physical_right_ind,
                self.reduced_right_ind,
            ),
        )
        if is_symmray_array(theta.data):
            # Contraction may omit empty sectors, but the physical spaces
            # remain those of the prepared pair, including zero amplitudes.
            data = theta.data.copy_with(indices=(
                *self.r_left.data.indices[:2], *self.l_right.data.indices[1:],
            ))
            data.fill_missing_blocks()
            theta.modify(data=data)
        return theta

    def theta_array(self):
        """Return :meth:`theta` in its native Quimb backend."""
        return _native(self.theta().data)

    def reconstruct_tn(self, left=None, right=None) -> Any:
        """Rebuild the gauged PEPS with optional reduced-tensor replacements.

        ``left`` and ``right`` have canonical shapes
        ``(r_left, physical_left, bond)`` and
        ``(bond, physical_right, r_right)``. Leaving both as ``None`` is an
        exact QR/LQ reconstruction check of the original SU-gauged PEPS.
        """
        import quimb.tensor as qtn

        if (left is None) != (right is None):
            raise ValueError("supply both reduced factors or neither")

        if left is None:
            r_left = self.r_left
            l_right = self.l_right
        else:
            left = _native(left)
            right = _native(right)
            expected_left_prefix = self.theta_shape[:2]
            expected_right_suffix = self.theta_shape[2:]
            if left.ndim != 3 or left.shape[:2] != expected_left_prefix:
                raise ValueError(
                    f"left reduced tensor has shape {left.shape}, expected "
                    f"({expected_left_prefix[0]}, {expected_left_prefix[1]}, bond)"
                )
            if right.ndim != 3 or right.shape[1:] != expected_right_suffix:
                raise ValueError(
                    f"right reduced tensor has shape {right.shape}, expected "
                    f"(bond, {expected_right_suffix[0]}, "
                    f"{expected_right_suffix[1]})"
                )
            if left.shape[2] != right.shape[0]:
                raise ValueError(
                    "left and right reduced tensors disagree on the active "
                    f"bond dimension: {left.shape[2]} != {right.shape[0]}"
                )
            if left.shape[2] < 1:
                raise ValueError("active bond dimension must be positive")
            r_left = qtn.Tensor(
                left,
                inds=(
                    self.reduced_left_ind,
                    self.physical_left_ind,
                    self.bond_ind,
                ),
                tags=self.r_left.tags,
            )
            l_right = qtn.Tensor(
                right,
                inds=(
                    self.bond_ind,
                    self.physical_right_ind,
                    self.reduced_right_ind,
                ),
                tags=self.l_right.tags,
            )

        left_tensor = _reordered(
            self.q_left @ r_left,
            self.left_original_inds,
        )
        right_tensor = _reordered(
            l_right @ self.q_right,
            self.right_original_inds,
        )
        out = self.tn.copy()
        out.tensor_map[self.left_tid].modify(data=left_tensor.data)
        out.tensor_map[self.right_tid].modify(data=right_tensor.data)

        if len(self.physical_left_original_inds) > 1:
            left_tensor = out.tensor_map[self.left_tid].unfuse(
                {self.physical_left_ind: self.physical_left_original_inds},
                {self.physical_left_ind: self.physical_left_original_dims},
            )
            _replace_tensor(out, self.left_tid, left_tensor)
        if len(self.physical_right_original_inds) > 1:
            right_tensor = out.tensor_map[self.right_tid].unfuse(
                {self.physical_right_ind: self.physical_right_original_inds},
                {self.physical_right_ind: self.physical_right_original_dims},
            )
            _replace_tensor(out, self.right_tid, right_tensor)
        return out

    def gate_target_tn(self, gate) -> Any:
        """Return the untruncated, gate-applied target state for this bond."""
        if getattr(self, "which", None) == 'both':
            target = _reduced_gate_target(self, gate)
            rank = min(target.shape[0]*target.shape[1], target.shape[2]*target.shape[3])
            return self.reconstruct_tn(*_svd_initial_factors(target, rank))
        if getattr(self, "which", None) in {"upper", "lower"}:
            return self.tn.gate_inds(
                gate, (self.physical_left_ind, self.physical_right_ind), contract=True,
            )
        return self.tn.gate(gate, where=self.where, contract=True)

    def _site_distances(self) -> dict[Any, int]:
        """Return shortest tensor-graph distances from the active bond."""
        active_tids = {self.left_tid, self.right_tid}
        distances = {tid: 0 for tid in active_tids}
        pending = deque(active_tids)

        while pending:
            tid = pending.popleft()
            for ix in self.tn.tensor_map[tid].inds:
                for neighbor in self.tn.ind_map.get(ix, ()):
                    if neighbor not in distances:
                        distances[neighbor] = distances[tid] + 1
                        pending.append(neighbor)

        return distances

    def full_cluster_radius(self) -> int:
        """Smallest radius whose cluster contains every spectator site.

        The active sites themselves are represented by ``q_left`` and
        ``q_right``. Thus a radius zero cluster contains only these fixed outer
        factors, and this value is the largest graph distance among the
        remaining physical-site tensors.
        """
        distances = self._site_distances()
        return max(
            (
                distance
                for tid, distance in distances.items()
                if tid not in {self.left_tid, self.right_tid}
            ),
            default=0,
        )

    def _cluster_tids(
        self, radius: int, *, mode: str = "graphdistance", fillin: bool | int = False,
    ) -> tuple[Any, ...]:
        """Return spectator tensors inside an active-bond-centred cluster."""
        if not isinstance(radius, (int, np.integer)) or radius < 0:
            raise ValueError("radius must be a nonnegative integer")
        if mode not in {"graphdistance", "loopunion"}:
            raise ValueError("cluster_mode must be 'graphdistance' or 'loopunion'")
        if not isinstance(fillin, (bool, int, np.integer)) or fillin < 0:
            raise ValueError("fillin must be a nonnegative integer or bool")
        # Select on the original site graph, before opening the active bond
        # for the environment. Both sites anchor every loop in loopunion mode.
        patch = self.tn.select_local(
            tuple(self.tn.site_tag(site) for site in self.where), which="any",
            max_distance=int(radius), mode=mode, fillin=int(fillin),
            grow_from="all", virtual=True,
        )
        active_tids = {self.left_tid, self.right_tid}
        return tuple(
            tid
            for tid in self.tn.tensor_map
            if tid not in active_tids and tid in patch.tensor_map
        )

    def _open_cluster(self):
        return _OpenCluster(
            self.tn, self.su_gauges, self.boundary_messages,
            (self.reduced_left_ind, self.reduced_right_ind),
            bra_inds=(self.reduced_left_bra_ind, self.reduced_right_bra_ind),
            replacements={self.left_tid: self.q_left, self.right_tid: self.q_right},
        )

    def _boundary_message(self, index, inside_tid):
        return self._open_cluster()._boundary_message(index, inside_tid)

    def _cluster_environment_network_from_tids(self, cluster_tids):
        """Build a locally closed environment network with reduced legs open.

        The cluster contains the selected spectator tensors plus the fixed
        QR/LQ outer factors. Every virtual bond cut by the cluster is closed by
        either a directed D2BP matrix message or the stored SU density
        ``diag(lambda)``. A system-covering cluster has no cut bonds and
        returns the exact exterior.
        """
        active_tids = {self.left_tid, self.right_tid}
        ordered_cluster_tids = []
        seen_tids = set()
        for tid in cluster_tids:
            if tid not in seen_tids:
                seen_tids.add(tid)
                ordered_cluster_tids.append(tid)
        cluster_tids = tuple(ordered_cluster_tids)
        unknown_tids = set(cluster_tids).difference(self.tn.tensor_map)
        if unknown_tids:
            raise ValueError(f"unknown cluster tensor ids: {unknown_tids!r}")
        if active_tids.intersection(cluster_tids):
            raise ValueError(
                "cluster_tids must contain only spectator tensor ids; the "
                "active pair is represented by q_left and q_right"
            )

        cluster = self._open_cluster()
        environment, cuts = cluster.network((self.left_tid, self.right_tid, *cluster_tids))
        return environment, cluster.outputs, cluster_tids, cuts

    def _cluster_environment_from_tids(
        self,
        cluster_tids,
        *,
        optimize="auto-hq",
        cost_check=False,
        max_flops_log10=None,
        max_peak_memory_log2=None,
        on_budget="raise",
    ):
        """Contract a locally closed exterior with reduced legs open."""
        environment, output_inds, cluster_tids, boundary_inds = (
            self._cluster_environment_network_from_tids(cluster_tids)
        )
        environment, contraction_cost = contract_with_preflight(
            environment,
            output_inds=output_inds,
            optimize=optimize,
            cost_check=cost_check,
            max_flops_log10=max_flops_log10,
            max_peak_memory_log2=max_peak_memory_log2,
            on_budget=on_budget,
            label="reduced cluster environment",
        )
        return environment, cluster_tids, boundary_inds, contraction_cost

    def _cluster_environment_tensor(
        self,
        radius: int,
        *,
        optimize="auto-hq",
        cluster_mode: str = "graphdistance",
        fillin: bool | int = False,
        cost_check=False,
        max_flops_log10=None,
        max_peak_memory_log2=None,
        on_budget="raise",
    ):
        """Contract an SU-closed local exterior with reduced legs open.

        The cluster contains all spectator tensors at tensor-graph distance at
        most ``radius`` from either active site, plus the fixed QR/LQ outer
        factors.
        """
        return self._cluster_environment_from_tids(
            self._cluster_tids(radius, mode=cluster_mode, fillin=fillin),
            optimize=optimize,
            cost_check=cost_check,
            max_flops_log10=max_flops_log10,
            max_peak_memory_log2=max_peak_memory_log2,
            on_budget=on_budget,
        )

    def _environment_network(self):
        """Build the exact exterior with reduced virtual legs left open."""
        import quimb.tensor as qtn

        inner_inds = set(self.tn.inner_inds())
        dual_inds = _stable_dual_index_map(self.tn, inner_inds)
        tensors = [
            self.tn.tensor_map[tid].copy()
            for tid in self.tn.tensor_map
            if tid not in {self.left_tid, self.right_tid}
        ]
        tensors.extend((self.q_left.copy(), self.q_right.copy()))

        bra_tensors = []
        for tensor in tensors:
            bra = tensor.conj()
            reindex_map = {
                ix: dual_inds[ix] for ix in tensor.inds if ix in dual_inds
            }
            if self.reduced_left_ind in tensor.inds:
                reindex_map[self.reduced_left_ind] = self.reduced_left_bra_ind
            if self.reduced_right_ind in tensor.inds:
                reindex_map[self.reduced_right_ind] = self.reduced_right_bra_ind
            bra.reindex_(reindex_map)
            bra_tensors.append(bra)

        environment = qtn.TensorNetwork((*tensors, *bra_tensors))
        output_inds = (
            self.reduced_left_ind,
            self.reduced_right_ind,
            self.reduced_left_bra_ind,
            self.reduced_right_bra_ind,
        )
        return environment, output_inds

    def _environment_tensor(
        self,
        *,
        optimize="auto-hq",
        cost_check=False,
        max_flops_log10=None,
        max_peak_memory_log2=None,
        on_budget="raise",
    ):
        """Contract the exact exterior with reduced virtual legs left open."""
        environment, output_inds = self._environment_network()
        return contract_with_preflight(
            environment,
            output_inds=output_inds,
            optimize=optimize,
            cost_check=cost_check,
            max_flops_log10=max_flops_log10,
            max_peak_memory_log2=max_peak_memory_log2,
            on_budget=on_budget,
            label="exact reduced environment",
        )


@dataclass(frozen=True)
class ReducedEnvironmentUpdateProblem(_ReducedUpdateProblemMixin):
    """Reduced fit with an externally contracted open environment.

    This allows boundary-MPS consumers to use the same ALS solver as BP
    consumers without running BP or rebuilding an exact exterior. Environment
    legs are ket-left, ket-right, bra-left, bra-right. ``target`` is ordered
    left-reduced, left-physical, right-physical, right-reduced. The caller owns
    environment approximation and Hermitian/PSD projection. ``environment``
    accepts a labeled Quimb tensor or a native backend array. Physical identity
    factors stay implicit when ``metric`` and ``linear_term`` are None.
    """

    pair: ReducedBondPair
    environment: Any
    target: Any
    metric: Any = None
    linear_term: Any = None

    @classmethod
    def from_patches(cls, pair, gate, patches, *, which=None, support=(), psd_project=True):
        """Build an ALS objective in the same fixed QR/LQ basis as the cover.

        Use a SU or BP :class:`pepsy.boundary.PatchContract` matching the
        pair's stored boundary data. The pre-gate pair sets the common scale,
        while the actual gate supplies the least-squares target.
        """
        target = _reduced_gate_target(pair, gate, which)
        environment = patches.contract_open(pair, support=support, psd_project=psd_project)
        return cls(pair, environment, target)


@dataclass(frozen=True)
class ExactReducedUpdateProblem(_ReducedUpdateProblemMixin):
    """Exact reduced-tensor least-squares problem for one two-site gate.

    ``environment`` is the preferred representation: it keeps only the open
    reduced virtual legs. ``metric`` and ``linear_term`` are lazy dense
    compatibility views unless a builder was explicitly asked to materialize
    them.
    """

    pair: ReducedBondPair
    gate: Any
    environment: Any
    metric: Any
    linear_term: Any
    target: Any
    psd_projected: bool = True
    raw_min_eigenvalue: float | None = None
    clipped_eigenvalues: int = 0
    contraction_cost: dict[str, float] | None = None

@dataclass(frozen=True)
class SUClusterReducedUpdateProblem(_ReducedUpdateProblemMixin):
    """SU- or BP-boundary cluster approximation to a reduced PEPS gate update.

    ``radius=0`` retains only the QR/LQ outer factors around the active bond.
    Larger radii retain physical-site tensors in the active-bond-centred
    cluster. The stored SU gauges, or supplied directed D2BP messages, close
    only the bonds cut by that cluster; no BP iteration is run. At
    :attr:`full_radius` in graph-distance mode, no boundary closure remains
    and the metric is the finite-system exact metric. In loop-union mode the
    cutoff instead bounds each loop's site count. The open environment is retained directly;
    the dense ``N_red`` view is lazy.
    """

    pair: ReducedBondPair
    gate: Any
    radius: int
    full_radius: int
    cluster_tids: tuple[Any, ...]
    boundary_inds: tuple[str, ...]
    environment: Any
    metric: Any
    linear_term: Any
    target: Any
    psd_projected: bool = True
    raw_min_eigenvalue: float | None = None
    clipped_eigenvalues: int = 0
    contraction_cost: dict[str, float] | None = None
    cluster_mode: str = "graphdistance"
    fillin: bool | int = False
    which: str | None = None


@dataclass(frozen=True)
class LoopClusterTerm:
    """One operator-valued loop-cluster region in the open-leg sum."""

    region_tids: frozenset[Any]
    count: int
    cluster_tids: tuple[Any, ...]
    boundary_inds: tuple[str, ...]


@dataclass(frozen=True)
class LoopClusterReducedUpdateProblem(_ReducedUpdateProblemMixin):
    """Additive open-leg loop-cluster approximation to a reduced update.

    Every counted region includes the active QR/LQ outer factors, so each
    contraction returns the same open-leg operator ``N_C``. These operators are
    combined with inclusion-exclusion counting numbers,
    ``N_red ~= sum_C c_C N_C``. This is an operator-valued approximation
    implemented by Pepsy; it is not implied by the scalar product formula for
    cluster observables. A Hessian derived from that scalar formula would also
    contain derivatives of cluster weights and cross-gradient terms. Boundaries
    are closed with stored two-norm SU
    messages ``diag(lambda)`` or supplied directed D2BP matrices; no D2BP
    solve is run. The counted open environments are combined before the
    physical identity factors are introduced, and the dense ``N_red`` view is
    lazy.
    """

    pair: ReducedBondPair
    gate: Any
    base_radius: int
    max_loop_size: int
    full_radius: int
    loop_regions: tuple[frozenset[Any], ...]
    terms: tuple[LoopClusterTerm, ...]
    environment: Any
    metric: Any
    raw_metric: Any
    linear_term: Any
    target: Any
    psd_projected: bool
    raw_min_eigenvalue: float | None
    clipped_eigenvalues: int
    max_cluster_size: int | None = None
    tree_reduction: bool = True
    combination: str = "additive"
    contraction_costs: tuple[dict[str, float], ...] = ()
    contraction_cost: dict[str, float] | None = None
    cluster_mode: str = "graphdistance"
    fillin: bool | int = False
    which: str | None = None

    @property
    def boundary_inds(self) -> tuple[str, ...]:
        """All virtual bonds closed by the counted cluster terms."""
        return tuple(
            sorted(
                {
                    index
                    for term in self.terms
                    for index in term.boundary_inds
                },
                key=repr,
            )
        )


ReducedUpdateProblem: TypeAlias = (
    ReducedEnvironmentUpdateProblem
    | ExactReducedUpdateProblem
    | SUClusterReducedUpdateProblem
    | LoopClusterReducedUpdateProblem
)


@dataclass(frozen=True)
class ReducedALSSolution:
    """Result of a reduced-tensor ALS solve.

    ``left`` and ``right`` use the canonical reduced layouts, and ``costs``
    records the initial objective followed by solver objective measurements.
    The native Quimb route reports initial/final objectives by default, or
    each complete sweep with ``monitor_convergence=True``. Monitoring also
    supplies ``iterations``, ``converged`` and ``termination_reason``.
    ``target_norm`` retains the scalar computed by the solver when available;
    it describes the solved problem, not subsequent mutations of its arrays.
    With random restarts these fields describe the selected trial; per-trial
    errors and total work are recorded in ``solver_report['restarts']``.
    """

    left: Any
    right: Any
    costs: tuple[float, ...]
    solver: str | None = None
    iterations: int | None = None
    converged: bool | None = None
    termination_reason: str | None = None
    local_fidelity: float | None = None
    local_infidelity: float | None = None
    fidelity_status: str = 'not_requested'
    solver_report: dict[str, Any] = field(default_factory=dict)
    target_norm: float | None = None

    def theta(self):
        """Return the optimized joint reduced tensor."""
        return _einsum("aps,sqb->apqb", self.left, self.right)


@dataclass(frozen=True)
class ReducedLoopClusterGateResult:
    """One reduced gate update; ``physical_tn`` is absent when not requested."""

    core: Any
    gauges: dict[str, Any]
    physical_tn: Any
    pair: ReducedBondPair
    problem: LoopClusterReducedUpdateProblem
    solution: ReducedALSSolution
    su_info: dict[str, Any]
    reused_gauge_count: int


@dataclass(frozen=True)
class ReducedLoopClusterCompressionResult:
    """Result of compressing one active bond with a BP/SU-closed cluster."""

    core: Any
    gauges: dict[str, Any]
    physical_tn: Any
    pair: ReducedBondPair
    problem: SUClusterReducedUpdateProblem | LoopClusterReducedUpdateProblem
    solution: ReducedALSSolution
    su_info: dict[str, Any]
    reused_gauge_count: int
    regauged: bool


def prepare_reduced_bond_pair(
    tn,
    gauges=None,
    *,
    where,
    boundary_messages=None,
    input_mode: str = "auto",
    run_bp: bool = True,
    bp_runner: str = "plain",
    bp_opts: dict[str, Any] | None = None,
    message_psd_project: bool = True,
    message_psd_floor: float = 0.0,
    bp_convergence: str = "ignore",
    smudge: float = 0.0,
    which: str | None = None,
) -> ReducedBondPair:
    """Prepare an adjacent physical PEPS or PEPO bond for a reduced update.

    Parameters
    ----------
    tn
        PEPS or PEPO core with external simple-update gauges removed. For a
        PEPO, ``which`` selects the physical legs retained in the reduced
        factors. Any fusion is private and restored on reconstruction.
    gauges
        Optional converged external SU/Vidal gauge vectors. With
        ``input_mode="su_core"`` they are inserted into a copied core; with
        ``input_mode="physical"`` they are boundary closures only.
    boundary_messages
        Optional directed D2BP messages keyed by (index, destination_tid).
        These matrix messages close omitted cluster boundaries. If ``gauges``
        is also supplied, both inputs must describe the working network after
        those gauges are inserted; the message matrices are then used for the
        boundary closure.
    input_mode
        ``"physical"`` means ``tn`` already includes SU factors;
        ``"su_core"`` means ``tn`` is a core; ``"auto"`` selects the latter
        when gauges are supplied.
    run_bp
        If neither messages nor gauges are supplied, run fresh D2BP. Set false
        to leave boundary data unresolved for a system-covering cluster.
    bp_runner, bp_opts
        Fresh-BP runner and options, forwarded to Pepsy's plain or relay D2BP.
    bp_convergence
        Policy for an unfinished fresh BP solve: ``"ignore"``, ``"warn"``,
        or ``"raise"``.
    message_psd_project
        Whether to Hermitian/PSD-project supplied D2BP boundary messages.
    message_psd_floor
        Relative eigenvalue floor used by ``message_psd_project``.
    where
        Ordered pair ``(left_site, right_site)`` of adjacent PEPS sites.
    which
        PEPO ``'lower'`` or ``'upper'`` leaves the untouched operator leg
        on each Q factor. ``None`` (default) or ``'both'`` retains both legs,
        for joint actions or gate-independent compression. PEPS use ``None``.
    smudge
        Optional regularizer passed to ``gauge_simple_insert``.

    Notes
    -----
    This prepares the QR/LQ factors and copies the boundary data used by the
    subsequent environment builder. If neither boundary source is supplied,
    it runs fresh D2BP by default. With SU gauges, ``diag(gauge)`` is the
    corresponding symmetric D2BP boundary message. Explicit
    ``boundary_messages`` instead allow a non-diagonal D2BP fixed point to
    close the omitted cluster boundary.
    """
    import quimb.tensor as qtn

    if not isinstance(where, (tuple, list)) or len(where) != 2:
        raise ValueError("where must be an ordered pair of adjacent sites")
    site_left, site_right = tuple(where)
    if site_left == site_right:
        raise ValueError("reduced bond sites must be distinct")

    if not isinstance(message_psd_project, bool):
        raise TypeError("message_psd_project must be a bool")
    if not np.isfinite(message_psd_floor) or message_psd_floor < 0.0:
        raise ValueError("message_psd_floor must be finite and nonnegative")

    if not isinstance(run_bp, bool):
        raise TypeError("run_bp must be a bool")
    if not isinstance(bp_opts, (dict, type(None))):
        raise TypeError("bp_opts must be a mapping or None")
    # On older Autoray a preceding NumPy contraction can otherwise route
    # Quimb's Torch QR reshapes through NumPy, even on a fresh BP call.
    _ensure_dense_backend_dispatch(tn.backend)
    work, gauge_inputs, resolved_input_mode = prepare_working_network(
        tn,
        gauges,
        input_mode=input_mode,
        smudge=smudge,
    )
    resolved_messages, bp_info = resolve_d2bp_boundaries(
        work,
        boundary_messages,
        gauge_inputs,
        run_bp=run_bp,
        bp_runner=bp_runner,
        bp_opts=bp_opts,
        bp_convergence=bp_convergence,
    )

    left_tid = _single_tid(work, site_left)
    right_tid = _single_tid(work, site_right)
    left_tensor = work.tensor_map[left_tid]
    right_tensor = work.tensor_map[right_tid]
    bond_inds = tuple(qtn.bonds(left_tensor, right_tensor))
    if len(bond_inds) != 1:
        raise ValueError(
            "reduced bond pair requires exactly one virtual bond between "
            f"{site_left!r} and {site_right!r}, found {bond_inds!r}"
        )
    bond_ind = bond_inds[0]
    physical_left_original_inds = _site_physical_inds(work, site_left, which)
    physical_right_original_inds = _site_physical_inds(work, site_right, which)
    if which in {"upper", "lower"} and is_symmray_array(left_tensor.data):
        raise NotImplementedError("one-sided reduced PEPO gates currently require dense arrays")
    for side, site, tensor, physical_inds in (
        ("left", site_left, left_tensor, physical_left_original_inds),
        ("right", site_right, right_tensor, physical_right_original_inds),
    ):
        missing = set(physical_inds).difference(tensor.inds)
        if missing:
            raise ValueError(
                f"{side} site {site!r} is missing physical indices {missing!r}"
            )

    physical_left_original_dims = tuple(
        left_tensor.ind_size(index) for index in physical_left_original_inds
    )
    physical_right_original_dims = tuple(
        right_tensor.ind_size(index) for index in physical_right_original_inds
    )

    if len(physical_left_original_inds) == 1:
        physical_left_ind = physical_left_original_inds[0]
    else:
        physical_left_ind = _stable_private_index(
            work,
            "fused_physical_left",
            bond_ind,
        )
        left_tensor = left_tensor.fuse(
            {physical_left_ind: physical_left_original_inds}
        )
        _replace_tensor(work, left_tid, left_tensor)

    if len(physical_right_original_inds) == 1:
        physical_right_ind = physical_right_original_inds[0]
    else:
        physical_right_ind = _stable_private_index(
            work,
            "fused_physical_right",
            bond_ind,
        )
        right_tensor = right_tensor.fuse(
            {physical_right_ind: physical_right_original_inds}
        )
        _replace_tensor(work, right_tid, right_tensor)

    left_outer = tuple(
        ix
        for ix in left_tensor.inds
        if ix not in {bond_ind, physical_left_ind}
    )
    right_outer = tuple(
        ix
        for ix in right_tensor.inds
        if ix not in {bond_ind, physical_right_ind}
    )
    if not left_outer or not right_outer:
        raise ValueError(
            "reduced PEPS pair requires at least one spectator virtual leg on "
            "each site"
        )

    reduced_left_ind = _stable_private_index(work, "reduced_left", bond_ind)
    reduced_right_ind = _stable_private_index(
        work,
        "reduced_right",
        bond_ind,
        reserved=(reduced_left_ind,),
    )
    reduced_left_bra_ind = _stable_private_index(
        work,
        "reduced_left_bra",
        bond_ind,
        reserved=(reduced_left_ind, reduced_right_ind),
    )
    reduced_right_bra_ind = _stable_private_index(
        work,
        "reduced_right_bra",
        bond_ind,
        reserved=(
            reduced_left_ind,
            reduced_right_ind,
            reduced_left_bra_ind,
        ),
    )
    q_left, r_left = left_tensor.split(
        left_inds=left_outer,
        method="qr",
        absorb="right",
        get="tensors",
        bond_ind=reduced_left_ind,
    )
    l_right, q_right = right_tensor.split(
        left_inds=(bond_ind, physical_right_ind),
        method="lq",
        absorb="left",
        get="tensors",
        bond_ind=reduced_right_ind,
    )

    # Put both reduced factors in the public canonical order. The QR/LQ split
    # itself is exact and only moves the order of tensor axes.
    r_left = _reordered(
        r_left,
        (reduced_left_ind, physical_left_ind, bond_ind),
    )
    l_right = _reordered(
        l_right,
        (bond_ind, physical_right_ind, reduced_right_ind),
    )

    copied_boundary_messages = (
        None
        if resolved_messages is None
        else _copy_boundary_messages(resolved_messages)
    )
    if copied_boundary_messages is not None:
        for (index, destination_tid), message in copied_boundary_messages.items():
            if index not in work.ind_map:
                raise ValueError(
                    f"D2BP boundary message refers to unknown bond {index!r}"
                )
            message = _align_message_to_bond(work, index, message)
            copied_boundary_messages[index, destination_tid] = message
            if destination_tid not in work.ind_map[index]:
                raise ValueError(
                    "D2BP boundary message destination "
                    f"{destination_tid!r} is not an endpoint of bond {index!r}"
                )
            expected = (work.ind_size(index),) * 2
            if message.shape != expected:
                raise ValueError(
                    f"D2BP boundary message {(index, destination_tid)!r} has "
                    f"shape {message.shape}, expected {expected}"
                )
            if not _all_finite(message):
                raise ValueError(
                    "D2BP boundary message "
                    f"{(index, destination_tid)!r} contains non-finite values"
                )
            if message_psd_project:
                copied_boundary_messages[index, destination_tid] = (
                    _project_boundary_message(
                        message,
                        psd_floor=message_psd_floor,
                    )
                )
        copied_boundary_messages = _normalize_message_pairs(
            copied_boundary_messages,
            work.ind_map,
        )

    return ReducedBondPair(
        tn=work,
        where=(site_left, site_right),
        left_tid=left_tid,
        right_tid=right_tid,
        bond_ind=bond_ind,
        physical_left_ind=physical_left_ind,
        physical_right_ind=physical_right_ind,
        reduced_left_ind=reduced_left_ind,
        reduced_right_ind=reduced_right_ind,
        reduced_left_bra_ind=reduced_left_bra_ind,
        reduced_right_bra_ind=reduced_right_bra_ind,
        q_left=q_left,
        r_left=r_left,
        l_right=l_right,
        q_right=q_right,
        left_original_inds=tuple(left_tensor.inds),
        right_original_inds=tuple(right_tensor.inds),
        physical_left_original_inds=physical_left_original_inds,
        physical_right_original_inds=physical_right_original_inds,
        physical_left_original_dims=physical_left_original_dims,
        physical_right_original_dims=physical_right_original_dims,
        input_mode=resolved_input_mode,
        # The cluster closure must correspond to the same physical state as
        # the QR/LQ factors, even if a time-evolution driver subsequently
        # updates its mutable gauge dictionary in place.
        su_gauges=(
            {}
            if gauges is None
            else {
                index: _copy_array(gauge)
                for index, gauge in gauge_inputs.items()
            }
        ),
        boundary_messages=copied_boundary_messages,
        bp_info=bp_info,
        which=which,
    )


def _apply_two_site_gate(theta, gate):
    """Apply a physical two-site gate to a joint reduced tensor."""
    if gate is None:
        return theta
    if is_symmray_array(theta) or is_symmray_array(gate):
        if getattr(gate, "ndim", None) != 4:
            raise ValueError(
                "native Symmray two-site gates must be rank-four tensors"
            )
        target = _einsum("xyuv,auvb->axyb", gate, theta)
        target = target.copy_with(indices=(
            theta.indices[0], gate.indices[0], gate.indices[1], theta.indices[3],
        ))
        target.fill_missing_blocks()
        return target
    d_left = theta.shape[1]
    d_right = theta.shape[2]
    gate = _native(gate)
    matrix_shape = (d_left * d_right, d_left * d_right)
    tensor_shape = (d_left, d_right, d_left, d_right)
    if gate.shape == matrix_shape:
        gate = _reshape(gate, tensor_shape)
    elif gate.shape != tensor_shape:
        raise ValueError(
            f"two-site gate has shape {gate.shape}, expected {matrix_shape} "
            f"or {tensor_shape}"
        )
    return _einsum("xyuv,auvb->axyb", gate, theta)


def _reduced_gate_target(pair, gate, which=None, *, theta=None):
    """Apply one PEPS or explicit PEPO-leg gate without lifting G tensor I."""
    theta = pair.theta_array() if theta is None else theta
    selected = getattr(pair, "which", None)
    which = selected if which is None else which
    if selected in {"upper", "lower"}:
        if which != selected:
            raise ValueError('gate leg does not match the prepared reduced pair')
        return _apply_two_site_gate(theta, None if gate is None else _cast_like(gate, theta))
    if which is None or gate is None:
        return _apply_two_site_gate(theta, gate)
    if which == "both":
        if not isinstance(gate, (tuple, list)) or len(gate) != 2:
            raise ValueError("paired PEPO update requires upper and lower gates")
        theta = _reduced_gate_target(pair, gate[0], 'upper', theta=theta)
        return _reduced_gate_target(pair, gate[1], 'lower', theta=theta)
    if which not in {"upper", "lower"}:
        raise ValueError("which must be 'upper', 'lower', 'both', or None")
    if len(pair.physical_left_original_inds) != 2:
        raise ValueError("which selects a PEPO operator leg, not a PEPS physical leg")
    if is_symmray_array(theta):
        raise NotImplementedError("one-sided reduced PEPO gates currently require dense arrays")
    dims_left = pair.physical_left_original_dims
    dims_right = pair.physical_right_original_dims
    axis = 1 if which == "upper" else 0
    dl, dr = dims_left[axis], dims_right[axis]
    gate = _cast_like(gate, theta)
    if gate.shape not in {(dl * dr, dl * dr), (dl, dr, dl, dr)}:
        raise ValueError(f"{which} PEPO gate has incompatible shape {gate.shape}")
    gate = _reshape(gate, (dl, dr, dl, dr))
    expanded = _reshape(theta, (theta.shape[0], *dims_left, *dims_right, theta.shape[3]))
    # The unacted operator legs remain batch axes. Lower-leg action follows
    # Quimb's O G^T convention; callers transpose a right-applied G once.
    expression = "PQpq,axpyqb->axPyQb" if which == "upper" else "XYxy,axpyqb->aXpYqb"
    return _reshape(_einsum(expression, gate, expanded), theta.shape)


def _metric_from_environment(pair: ReducedBondPair, environment):
    """Expand ``E`` with physical identity factors to form dense ``N_red``.

    The active reduced tensors carry the acted physical legs. Any untouched
    operator legs on Q have already been traced into the exterior. Thus
    ``N_red`` is ``E`` tensored with the two acted physical
    identity operators, with rows ordered as bra ``(r_L, p_L, p_R, r_R)``.
    """
    environment = _open_environment_data(environment)
    left_dim, physical_left, physical_right, right_dim = pair.theta_shape
    expected_environment_shape = (left_dim, right_dim, left_dim, right_dim)
    if environment.shape != expected_environment_shape:
        raise RuntimeError(
            "unexpected open environment shape "
            f"{environment.shape}, expected {expected_environment_shape}"
        )

    eye_left = _eye(physical_left, like=environment)
    eye_right = _eye(physical_right, like=environment)
    # The exterior is indexed as ket left/right then bra left/right. Add
    # physical identities and reorder to matrix rows=bra, columns=ket.
    metric = _einsum("abAB,pP,qQ->APQBapqb", environment, eye_left, eye_right)
    size = int(np.prod(pair.theta_shape))
    metric = _reshape(metric, (size, size))
    return 0.5 * (metric + _dag(metric))


def exact_reduced_update_problem(
    pair: ReducedBondPair,
    gate,
    *,
    optimize="auto-hq",
    materialize_metric: bool = False,
    psd_project: bool = True,
    psd_floor: float = 0.0,
    cost_check: bool = False,
    max_flops_log10: float | None = None,
    max_peak_memory_log2: float | None = None,
    on_budget: str = "raise",
) -> ExactReducedUpdateProblem:
    """Build the exact reduced open environment and gate target.

    The open Quimb environment is retained directly. ``metric`` and
    ``linear_term`` remain available as lazy dense compatibility views; set
    ``materialize_metric=True`` when an explicit ``N_red`` is required.

    Parameters
    ----------
    pair
        Prepared adjacent-bond QR/LQ reduction.
    gate
        Two-site physical gate in matrix or rank-four tensor form.
    optimize
        Quimb/Cotengra contraction optimizer for the exact exterior.
    materialize_metric
        Eagerly build the physical-identity-expanded dense metric and linear
        term. Leave false for native Quimb ALS.
    psd_project, psd_floor
        Hermitian/PSD projection controls. The projection is applied to the
        smaller open environment before any physical identity factors are
        introduced. With ``psd_project=False`` only Hermitianization runs,
        and ``raw_min_eigenvalue`` is None (no spectral diagnostic).
    cost_check, max_flops_log10, max_peak_memory_log2, on_budget
        Optional Cotengra preflight and budget controls.
    """
    _require_bool("materialize_metric", materialize_metric)
    _require_bool("psd_project", psd_project)
    if not np.isfinite(psd_floor) or psd_floor < 0.0:
        raise ValueError("psd_floor must be finite and nonnegative")
    (
        max_flops_log10,
        max_peak_memory_log2,
        on_budget,
    ) = validate_cost_options(
        max_flops_log10,
        max_peak_memory_log2,
        on_budget,
    )
    cost_check = cost_check_requested(
        cost_check,
        max_flops_log10,
        max_peak_memory_log2,
    )
    environment, contraction_cost = pair._environment_tensor(
        optimize=optimize,
        cost_check=cost_check,
        max_flops_log10=max_flops_log10,
        max_peak_memory_log2=max_peak_memory_log2,
        on_budget=on_budget,
    )
    # Project the smaller open environment before tensoring in physical
    # identity factors. This preserves the native backend and avoids creating
    # the much larger D^2 D^2 dense metric just to repair Hermiticity/PSD.
    environment, raw_min, clipped = _project_open_environment_if_requested(
        pair,
        environment,
        psd_project=psd_project,
        psd_floor=psd_floor,
    )

    target = _reduced_gate_target(pair, gate)
    metric, linear_term = _metric_views(
        pair,
        environment,
        target,
        materialize_metric=materialize_metric,
    )
    return ExactReducedUpdateProblem(
        pair=pair,
        gate=gate,
        environment=environment,
        metric=metric,
        linear_term=linear_term,
        target=target,
        psd_projected=bool(psd_project),
        raw_min_eigenvalue=raw_min,
        clipped_eigenvalues=clipped,
        contraction_cost=contraction_cost,
    )


def su_cluster_reduced_update_problem(
    pair: ReducedBondPair,
    gate,
    *,
    which: str | None = None,
    radius: int = 0,
    cluster_mode: str = "graphdistance",
    fillin: bool | int = False,
    optimize="auto-hq",
    materialize_metric: bool = False,
    psd_project: bool = True,
    psd_floor: float = 0.0,
    cost_check: bool = False,
    max_flops_log10: float | None = None,
    max_peak_memory_log2: float | None = None,
    on_budget: str = "raise",
) -> SUClusterReducedUpdateProblem:
    """Build a boundary-closed open environment and matching gate target.

    This is the scalable zeroth-order environment in the reduced loop-cluster
    workflow. It neither runs nor assumes a new D2BP solve: the pair's stored
    SU gauges close the cluster boundary as density messages ``diag(lambda)``,
    or its explicit directed D2BP messages close it directly. Since the
    physical gate acts only inside the fixed QR/LQ reduced pair, the consistent
    linear term is computed as ``b_red = N_red @ theta_target``.

    Parameters
    ----------
    pair
        A reduced bond pair prepared with SU gauges or directed D2BP messages
        that are to close the cluster boundary.
    gate
        The two-site physical gate, in matrix or rank-four tensor form.
    radius
        Nonnegative tensor-graph radius about either active site. Radius zero
        keeps no spectator physical-site tensors. At or above
        ``pair.full_cluster_radius()``, the cluster contains every spectator
        and this function equals :func:`exact_reduced_update_problem` up to
        numerical contraction error.
    cluster_mode, fillin
        Quimb patch selection: ``graphdistance`` preserves the radius default;
        ``loopunion`` interprets radius as the maximum loop size, with both
        active sites required in each loop. At cutoff four, an interior square
        lattice bond selects its two adjacent plaquettes (six sites).
        ``fillin`` adds multiply-connected corner sites as in Quimb.
    which
        For dense PEPOs, ``upper`` or ``lower`` selects one operator leg.
        With ``None``, gate acts on the full (possibly fused) physical space.
    materialize_metric
        If true, eagerly form the physical-identity-expanded dense ``N_red``
        and ``b_red``. The default keeps both as lazy compatibility views.
    psd_project, psd_floor
        Hermitian/PSD projection controls applied to the smaller open
        environment. With ``psd_project=False`` no eigensolve runs and
        ``raw_min_eigenvalue`` is None.
    cost_check, max_flops_log10, max_peak_memory_log2, on_budget
        Optional Cotengra preflight and budget controls.
    """
    _require_bool("materialize_metric", materialize_metric)
    _require_bool("psd_project", psd_project)
    if not np.isfinite(psd_floor) or psd_floor < 0.0:
        raise ValueError("psd_floor must be finite and nonnegative")
    (
        max_flops_log10,
        max_peak_memory_log2,
        on_budget,
    ) = validate_cost_options(
        max_flops_log10,
        max_peak_memory_log2,
        on_budget,
    )
    cost_check = cost_check_requested(
        cost_check,
        max_flops_log10,
        max_peak_memory_log2,
    )
    (
        environment,
        cluster_tids,
        boundary_inds,
        contraction_cost,
    ) = pair._cluster_environment_tensor(
        radius,
        cluster_mode=cluster_mode,
        fillin=fillin,
        optimize=optimize,
        cost_check=cost_check,
        max_flops_log10=max_flops_log10,
        max_peak_memory_log2=max_peak_memory_log2,
        on_budget=on_budget,
    )
    environment, raw_min, clipped = _project_open_environment_if_requested(
        pair,
        environment,
        psd_project=psd_project,
        psd_floor=psd_floor,
    )
    target = _reduced_gate_target(pair, gate, which)
    metric, linear_term = _metric_views(
        pair,
        environment,
        target,
        materialize_metric=materialize_metric,
    )
    return SUClusterReducedUpdateProblem(
        pair=pair,
        gate=gate,
        radius=radius,
        full_radius=pair.full_cluster_radius(),
        cluster_tids=cluster_tids,
        boundary_inds=boundary_inds,
        environment=environment,
        metric=metric,
        linear_term=linear_term,
        target=target,
        psd_projected=bool(psd_project),
        raw_min_eigenvalue=raw_min,
        clipped_eigenvalues=clipped,
        contraction_cost=contraction_cost,
        cluster_mode=cluster_mode,
        fillin=fillin,
        which=which,
    )


def _region_sort_key(region) -> tuple[int, tuple[str, ...]]:
    """Deterministic ordering for tensor-id regions with arbitrary id types."""
    return (len(region), tuple(sorted(map(repr, region))))


def _stable_dual_index_map(tn, inner_inds):
    """Return collision-free, topology-stable names for bra indices."""
    used = set(tn.ind_map)
    # A cut virtual link can introduce a second ket name outside the TN.
    used.update(inner_inds)
    used.update(tn.outer_inds())
    dual_inds = {}
    for index in sorted(inner_inds, key=repr):
        candidate = f"{index}__bra"
        while candidate in used or candidate in dual_inds.values():
            candidate = f"{candidate}_"
        dual_inds[index] = candidate
    return dual_inds


def _stable_private_index(tn, stem: str, *parts, reserved=()):
    """Return a deterministic private index name absent from ``tn``.

    Reduced-pair environments are rebuilt for every gate or compression call.
    Stable private names let :class:`ContractionPlanCache` reuse a contraction
    tree across those fresh pair objects while the collision suffix keeps the
    helper safe for networks that already use the private prefix.
    """
    used = set(tn.ind_map)
    used.update(tn.outer_inds())
    used.update(reserved)
    suffix = "_".join(str(part) for part in parts)
    base = f"__pepsy_{stem}_{suffix}" if suffix else f"__pepsy_{stem}"
    candidate = base
    serial = 1
    while candidate in used:
        candidate = f"{base}_{serial}"
        serial += 1
    return candidate


def _loop_cluster_region_counts(
    pair: ReducedBondPair,
    *,
    max_loop_size: int,
    base_radius: int,
    include_full_system: bool | None,
    autocomplete: bool,
    max_cluster_size: int | None = None,
    tree_reduction: bool = True,
    cache: ReducedLoopClusterCache | None = None,
    cluster_mode: str = "graphdistance",
    fillin: bool | int = False,
):
    """Return active-anchored open-leg loop regions and counting numbers.

    The active bond is not an environment bond: it belongs to the variational
    tensors ``R_L`` and ``L_R`` and is therefore absent from ``N_red``. Loop
    enumeration has to use that open topology as well. The active sites are
    retained as the target support and may dangle, as in quimb's local
    observable loop construction, but every target site is included in each
    generated loop cluster.
    """
    if not isinstance(max_loop_size, (int, np.integer)) or max_loop_size < 0:
        raise ValueError("max_loop_size must be a nonnegative integer")
    max_loop_size = int(max_loop_size)
    cache = pair.loop_cache if cache is None else cache
    if not isinstance(cache, ReducedLoopClusterCache):
        raise TypeError("cache must be a ReducedLoopClusterCache or None")
    return cache.regions_for(
        pair,
        max_loop_size=max_loop_size,
        base_radius=base_radius,
        include_full_system=include_full_system,
        autocomplete=autocomplete,
        max_cluster_size=max_cluster_size,
        tree_reduction=tree_reduction,
        cluster_mode=cluster_mode,
        fillin=fillin,
    )


def _psd_project_metric(metric, psd_floor: float, *, return_spectrum=False,
                        defer_diagnostics=False):
    """Return a Hermitian PSD projection and projection diagnostics.

    With ``defer_diagnostics`` and a zero floor, keep the minimum and clipped
    count on their native backend so the caller can collect them together.
    """
    if psd_floor < 0.0:
        raise ValueError("psd_floor must be nonnegative")

    hermitian = 0.5 * (metric + _dag(metric))
    eigenvalues, eigenvectors = ar.do("linalg.eigh", hermitian)
    if defer_diagnostics:
        if psd_floor != 0.0:
            raise ValueError("deferred PSD diagnostics require a zero floor")
        raw_min = eigenvalues[0] if eigenvalues.shape[0] else 0.0
        floor = 0.0
    else:
        raw_min = _scalar_float(eigenvalues[0]) if eigenvalues.shape[0] else 0.0
        scale = (
            max(1.0, _scalar_float(ar.do("max", _backend_abs(eigenvalues))))
            if eigenvalues.shape[0]
            else 1.0
        )
        floor = float(psd_floor) * scale
    clipped = (ar.do("clip", eigenvalues, 0.0, None) if defer_diagnostics else
               ar.do("maximum", eigenvalues, _backend_array(floor, like=eigenvalues)))
    projected = (eigenvectors * clipped) @ _dag(eigenvectors)
    projected = 0.5 * (projected + _dag(projected))
    count = ar.do("sum", eigenvalues < floor)
    result = projected, raw_min, count if defer_diagnostics else _scalar_int(count)
    if return_spectrum:
        # Boundary full-update gauges need the same eigensystem: returning it
        # avoids a second decomposition of the already projected metric.
        return (*result, eigenvalues, eigenvectors, clipped)
    return result


def _psd_project_open_environment(pair, environment, psd_floor: float):
    """PSD-project the smaller open environment before physical identities."""
    data = _open_environment_data(environment)
    left_dim, _, _, right_dim = pair.theta_shape
    open_size = left_dim * right_dim
    if is_symmray_array(data):
        matrix = _reshape(
            _transpose(data, (2, 3, 0, 1)),
            (open_size, open_size),
        )
        eigenvalues, _ = ar.do("linalg.eigh", matrix)
        eigenvalues_dense = np.asarray(
            eigenvalues.to_dense()
            if hasattr(eigenvalues, "to_dense")
            else ar.to_numpy(eigenvalues)
        )
        raw_min = float(eigenvalues_dense.min()) if eigenvalues_dense.size else 0.0
        scale = max(1.0, float(np.max(np.abs(eigenvalues_dense))))
        floor = float(psd_floor) * scale
        tolerance = 128.0 * np.finfo(float).eps * scale
        if np.any(eigenvalues_dense < floor - tolerance):
            raise np.linalg.LinAlgError(
                "native Symmray reduced environment has eigenvalues below "
                "the requested PSD floor; graded spectral clipping would "
                "change charge sectors and is not implicit"
            )
        return environment, raw_min, 0
    open_metric = _reshape(
        _transpose(data, (2, 3, 0, 1)),
        (open_size, open_size),
    )
    projected, raw_min, clipped = _psd_project_metric(open_metric, psd_floor)
    projected_data = _transpose(
        _reshape(projected, (left_dim, right_dim, left_dim, right_dim)),
        (2, 3, 0, 1),
    )
    return _open_environment_tensor(pair, projected_data), raw_min, clipped


def _project_open_environment_if_requested(
    pair,
    environment,
    *,
    psd_project: bool,
    psd_floor: float,
):
    """Hermitianize and optionally PSD-project any reduced environment."""
    environment = _hermitian_open_environment(pair, environment)
    if psd_project:
        return _psd_project_open_environment(pair, environment, psd_floor)

    # Hermitian-only callers avoid the spectral cost, including diagnostics.
    return environment, None, 0


def loop_cluster_reduced_update_problem(
    pair: ReducedBondPair,
    gate,
    *,
    which: str | None = None,
    max_loop_size: int = 0,
    max_cluster_size: int | None = None,
    base_radius: int = 0,
    cluster_mode: str = "graphdistance",
    fillin: bool | int = False,
    include_full_system: bool | None = None,
    autocomplete: bool = True,
    tree_reduction: bool = True,
    psd_project: bool = True,
    psd_floor: float = 0.0,
    optimize="auto-hq",
    loop_cache: ReducedLoopClusterCache | None = None,
    plan_cache: ContractionPlanCache | None = None,
    materialize_metric: bool = False,
    cost_check: bool = False,
    max_flops_log10: float | None = None,
    max_peak_memory_log2: float | None = None,
    on_budget: str = "raise",
) -> LoopClusterReducedUpdateProblem:
    """Build an additive open-leg loop-cluster environment approximation.

    ``base_radius`` first chooses the boundary-closed cluster that represents the
    observable support. Each generalized loop up to ``max_loop_size`` is then
    augmented by that active support, disconnected augmented regions are
    dropped, and the remaining regions are combined by the region
    inclusion-exclusion sum. Every contracted term keeps the reduced bra/ket
    legs open and closes only its outer boundary with stored SU or directed
    D2BP messages.

    ``cluster_mode='loopunion', base_radius=4, fillin=True`` selects the two
    plaquettes around an interior square-lattice bond. This base-patch selection
    is independent of ``max_loop_size``, which adds environment corrections.
    ``which`` selects a dense PEPO upper/lower gate without lifting it onto a
    larger fused physical space.

    ``max_loop_size=0`` returns the base-radius environment, followed by the
    requested Hermitian/PSD projection. When ``include_full_system`` is true,
    or when ``max_loop_size`` is at least the number of PEPS site tensors, the
    system-covering region is included and the smaller nested regions cancel,
    yielding the dense exact oracle up to that same projection.
    With ``psd_project=False``, only Hermitianization runs; the environment
    spectrum is not computed and ``raw_min_eigenvalue`` is None.

    ``materialize_metric=True`` eagerly expands the retained open environment
    into the dense physical metric. The default is recommended for native
    Quimb ALS and keeps that expansion lazy.

    ``cost_check`` and the optional log-cost limits build all regional
    contraction trees before any regional tensor data is contracted. An
    over-budget contraction raises before measurement; ``on_budget="warn"``
    additionally emits a warning.

    ``loop_cache`` optionally supplies reusable Quimb loop geometry and
    inclusion-exclusion counts. If omitted, the cache attached to ``pair`` is
    used automatically.

    ``max_cluster_size`` is the paper-facing cutoff: it limits the total
    augmented region size, including the base cluster. It is mutually
    exclusive with a nonzero ``max_loop_size``. ``max_loop_size`` remains the
    compatibility cutoff for the raw generalized-loop decoration.

    ``tree_reduction`` applies the paper's BP fixed-point reduction to
    tree-like intersection regions before contraction. The compression
    combination is intentionally additive: a product formula is defined for
    scalar cluster observables, not operator-valued reduced environments.
    """
    _require_bool("materialize_metric", materialize_metric)
    _require_bool("autocomplete", autocomplete)
    _require_bool("psd_project", psd_project)
    _require_bool("tree_reduction", tree_reduction)
    if plan_cache is not None and not isinstance(plan_cache, ContractionPlanCache):
        raise TypeError("plan_cache must be a ContractionPlanCache or None")
    if max_cluster_size is not None and max_loop_size:
        raise ValueError(
            "specify either max_loop_size or max_cluster_size, not both"
        )
    if max_cluster_size is not None and (
        not isinstance(max_cluster_size, (int, np.integer))
        or max_cluster_size < 0
    ):
        raise ValueError("max_cluster_size must be a nonnegative integer")
    max_cluster_size = (
        None if max_cluster_size is None else int(max_cluster_size)
    )
    if include_full_system is not None:
        _require_bool("include_full_system", include_full_system)
    if not np.isfinite(psd_floor) or psd_floor < 0.0:
        raise ValueError("psd_floor must be finite and nonnegative")
    (
        max_flops_log10,
        max_peak_memory_log2,
        on_budget,
    ) = validate_cost_options(
        max_flops_log10,
        max_peak_memory_log2,
        on_budget,
    )
    cost_check = cost_check_requested(
        cost_check,
        max_flops_log10,
        max_peak_memory_log2,
    )
    region_counts, loop_regions = _loop_cluster_region_counts(
        pair,
        max_loop_size=max_loop_size,
        base_radius=base_radius,
        include_full_system=include_full_system,
        autocomplete=autocomplete,
        max_cluster_size=max_cluster_size,
        tree_reduction=tree_reduction,
        cache=loop_cache,
        cluster_mode=cluster_mode,
        fillin=fillin,
    )

    active_tids = {pair.left_tid, pair.right_tid}
    open_shape = (
        pair.theta_shape[0],
        pair.theta_shape[3],
        pair.theta_shape[0],
        pair.theta_shape[3],
    )
    raw_environment_data = None
    terms = []
    networks = []
    network_meta = []
    for region, count in region_counts:
        cluster_tids = tuple(
            tid
            for tid in pair.tn.tensor_map
            if tid in region and tid not in active_tids
        )
        environment, output_inds, cluster_tids, boundary_inds = (
            pair._cluster_environment_network_from_tids(cluster_tids)
        )
        networks.append(environment)
        network_meta.append((region, count, cluster_tids, boundary_inds))

    output_inds = (
        pair.reduced_left_ind,
        pair.reduced_right_ind,
        pair.reduced_left_bra_ind,
        pair.reduced_right_bra_ind,
    )
    environments, contraction_costs = contract_many_with_preflight(
        networks,
        output_inds=output_inds,
        optimize=optimize,
        cost_check=cost_check,
        max_flops_log10=max_flops_log10,
        max_peak_memory_log2=max_peak_memory_log2,
        on_budget=on_budget,
        label="loop-cluster region",
        plan_cache=plan_cache,
    )
    for (region, count, cluster_tids, boundary_inds), environment in zip(
        network_meta,
        environments,
    ):
        environment_data = _open_environment_data(environment)
        if raw_environment_data is None:
            raw_environment_data = count * environment_data
        else:
            raw_environment_data = raw_environment_data + count * environment_data
        terms.append(
            LoopClusterTerm(
                region_tids=frozenset(region),
                count=int(count),
                cluster_tids=cluster_tids,
                boundary_inds=boundary_inds,
            )
        )

    if raw_environment_data is None:
        raw_environment_data = _zeros(open_shape, like=pair.q_left.data)
    raw_environment = _hermitian_open_environment(
        pair,
        _open_environment_tensor(pair, raw_environment_data),
    )
    if psd_project:
        environment, raw_min, clipped = _psd_project_open_environment(
            pair,
            raw_environment,
            psd_floor,
        )
    else:
        environment = raw_environment
        raw_min = None
        clipped = 0

    target = _reduced_gate_target(pair, gate, which)
    metric, linear_term = _metric_views(
        pair,
        environment,
        target,
        materialize_metric=materialize_metric,
    )
    if materialize_metric:
        raw_metric = _metric_from_environment(pair, raw_environment)
    else:
        raw_metric = _LazyReducedMetric(pair, raw_environment)
    return LoopClusterReducedUpdateProblem(
        pair=pair,
        gate=gate,
        base_radius=base_radius,
        max_loop_size=int(max_loop_size),
        full_radius=pair.full_cluster_radius(),
        loop_regions=loop_regions,
        terms=tuple(terms),
        environment=environment,
        metric=metric,
        raw_metric=raw_metric,
        linear_term=linear_term,
        target=target,
        psd_projected=bool(psd_project),
        raw_min_eigenvalue=raw_min,
        clipped_eigenvalues=clipped,
        max_cluster_size=max_cluster_size,
        tree_reduction=tree_reduction,
        combination="additive",
        contraction_costs=tuple(contraction_costs),
        contraction_cost=aggregate_costs(contraction_costs),
        cluster_mode=cluster_mode,
        fillin=fillin,
        which=which,
    )


def _svd_initial_factors(target, max_bond: int):
    """Return a rank-``max_bond`` two-factor split of a joint reduced tensor."""
    left_dim, physical_left, physical_right, right_dim = target.shape
    if is_symmray_array(target):
        matrix = target.reshape(
            (left_dim * physical_left, physical_right * right_dim)
        )
        left, singular_values, right = matrix.svd(
            max_bond=max_bond,
            cutoff=0.0,
            absorb=None,
        )
        roots = singular_values.sqrt()
        left = left.multiply_diagonal(roots, axis=1).unfuse(0)
        right = right.multiply_diagonal(roots, axis=0).unfuse(1)
        left = left.copy_with(
            indices=(target.indices[0], target.indices[1], left.indices[2])
        )
        right = right.copy_with(
            indices=(right.indices[0], target.indices[2], target.indices[3])
        )
        left.fill_missing_blocks()
        right.fill_missing_blocks()
        return left, right
    matrix = _reshape(
        target,
        (left_dim * physical_left, physical_right * right_dim),
    )
    # Keep this call positional-only. Pepsy's configured Torch SVD rule can
    # be a ``torch.autograd.Function.apply`` callable, which rejects keyword
    # arguments. The default NumPy SVD may return full factors, but the rank
    # slice below makes the result thin for that backend as well.
    u, singular_values, vh = ar.do("linalg.svd", matrix)
    rank = min(max_bond, singular_values.shape[0])
    roots = ar.do("sqrt", singular_values[:rank])
    left = _reshape(
        u[:, :rank] * roots,
        (left_dim, physical_left, rank),
    )
    right = _reshape(
        roots[:, None] * vh[:rank],
        (rank, physical_right, right_dim),
    )
    return left, right


def _solve_reduced_als_symmray(
    problem,
    *,
    max_bond: int,
    solver: str,
):
    """Run the native graded SVD compression adapter.

    Quimb's dense ALS driver currently assumes NumPy-like singular-value
    vectors and cannot update Symmray block arrays without flattening charge
    sectors. The safe native fallback is the graded, charge-preserving SVD
    of the reduced target. It never densifies the PEPS, retains fermionic
    phase metadata, and reports identical initial/final objectives because no
    dense ALS refinement was applied.
    """
    if solver not in {"auto", "quimb"}:
        raise NotImplementedError(
            "native Symmray reduced compression currently supports the "
            "graded SVD adapter through solver='auto' or solver='quimb'; "
            f"solver={solver!r} would require a blockwise autodiff/ALS driver"
        )
    left, right = _svd_initial_factors(problem.target, max_bond)
    cost = problem.cost(_einsum("aps,sqb->apqb", left, right))
    return ReducedALSSolution(left=left, right=right, costs=(cost, cost))


def _metric_scale(metric) -> float:
    """Return a conservative scale for relative ALS regularization."""
    if metric.size == 0:
        return 1.0
    return max(1.0, _scalar_float(ar.do("max", _backend_abs(metric))))


def _metric_weight_factor(metric):
    """Return ``W`` such that ``metric ~= W.conj().T @ W``.

    Cholesky is preferred for positive-definite metrics.  PSD loop-cluster
    metrics can have exact null directions, in which case an eigendecomposition
    supplies the rectangular-weight equivalent.  ``None`` means that the
    metric is materially indefinite and the normal-equation fallback is needed.
    """
    hermitian = 0.5 * (metric + _dag(metric))
    scale = _metric_scale(hermitian)
    try:
        return _dag(ar.do("linalg.cholesky", hermitian))
    except (np.linalg.LinAlgError, RuntimeError):
        # NumPy and Torch report a singular PSD metric differently. Both
        # permit the spectral fallback; malformed inputs should still raise.
        eigenvalues, eigenvectors = ar.do("linalg.eigh", hermitian)
        negative_tolerance = 128.0 * np.finfo(float).eps * scale
        if eigenvalues.shape[0] and _scalar_float(eigenvalues[0]) < -negative_tolerance:
            return None
        weights = ar.do(
            "sqrt",
            ar.do("maximum", eigenvalues, _backend_array(0.0, like=eigenvalues)),
        )
        return weights[:, None] * _dag(eigenvectors)


def _solve_normal_equations(
    matrix,
    rhs,
    rcond: float,
    regularization: float = 0.0,
    scale: float | None = None,
):
    """Solve a regularized dense normal equation by least squares."""
    matrix = 0.5 * (matrix + _dag(matrix))
    if regularization:
        if scale is None:
            scale = _metric_scale(matrix)
        matrix = matrix + (regularization * scale) * _eye(
            matrix.shape[0], like=matrix
        )
    return _lstsq_solution(ar.do("linalg.lstsq", matrix, rhs, rcond=rcond))


def _solve_weighted_least_squares(
    design,
    target,
    weight,
    rcond: float,
    regularization: float,
    scale: float,
):
    """Solve one ALS block directly in the metric-weighted QR form."""
    weighted_design = weight @ design
    weighted_target = weight @ target
    if regularization:
        regularization_root = np.sqrt(regularization * scale)
        ncols = design.shape[1]
        weighted_design = ar.do(
            "vstack",
            (
                weighted_design,
                regularization_root
                * _eye(ncols, like=weighted_design),
            ),
        )
        weighted_target = ar.do(
            "concatenate",
            (
                weighted_target,
                _zeros((ncols,), like=weighted_target),
            ),
        )
    return _lstsq_solution(
        ar.do("linalg.lstsq", weighted_design, weighted_target, rcond=rcond)
    )


def _metric_to_quimb_environment(pair: ReducedBondPair, metric):
    """Turn a reduced metric back into Quimb's open environment tensor.

    Reduced environments have the physical identity factors implicit in
    ``N_red``.  Extracting one physical diagonal block recovers the smaller
    tensor with ket reduced legs followed by bra reduced legs, which can then
    be supplied to Quimb's public ``tensor_network_fit_als`` overlap API.
    """
    import quimb.tensor as qtn

    left_dim, physical_left, physical_right, right_dim = pair.theta_shape
    metric = _native(metric)
    expected_size = int(np.prod(pair.theta_shape))
    if metric.shape != (expected_size, expected_size):
        raise ValueError(
            "Quimb ALS requires a square reduced metric with shape "
            f"{(expected_size, expected_size)}, got {metric.shape}"
        )

    metric = _reshape(
        metric,
        (
        left_dim,
        physical_left,
        physical_right,
        right_dim,
        left_dim,
        physical_left,
        physical_right,
        right_dim,
        ),
    )
    # Rows are (bra-left, bra-physical-left, bra-physical-right, bra-right),
    # columns are the corresponding ket indices. The metric is known to have
    # identity physical factors when it comes from a reduced environment.
    environment = _transpose(
        metric[:, 0, 0, :, :, 0, 0, :],
        (2, 3, 0, 1),
    )
    reconstructed = _einsum(
        "abAB,pP,qQ->APQBapqb",
        environment,
        _eye(physical_left, like=metric),
        _eye(physical_right, like=metric),
    )
    scale = max(
        1.0,
        _scalar_float(ar.do("max", _backend_abs(metric))),
    )
    error = _scalar_float(
        ar.do("max", _backend_abs(reconstructed - metric))
    )
    if error / scale > 1e-10:
        raise ValueError(
            "the reduced metric does not have Quimb's identity-physical "
            "overlap structure"
        )

    return qtn.Tensor(
        environment,
        inds=(
            pair.reduced_left_ind,
            pair.reduced_right_ind,
            pair.reduced_left_bra_ind,
            pair.reduced_right_bra_ind,
        ),
    )


def _quimb_environment_for_problem(problem):
    """Select the retained open environment or validate a custom metric."""
    if problem.metric is None or isinstance(problem.metric, _LazyReducedMetric):
        if hasattr(problem.environment, 'inds'):
            return problem.environment.copy()
        return _open_environment_tensor(problem.pair, _open_environment_data(problem.environment))
    return _metric_to_quimb_environment(problem.pair, _native(problem.metric))


def _solve_reduced_als_quimb(
    problem,
    *,
    max_bond: int,
    max_iterations: int,
    tol: float,
    rcond: float,
    quimb_opts: dict[str, Any] | None = None,
    monitor_convergence: bool = False,
    initial_factors=None,
) -> ReducedALSSolution:
    """Solve the reduced ALS problem through Quimb's public TN ALS API."""
    import quimb.tensor as qtn

    quimb_opts = {} if quimb_opts is None else dict(quimb_opts)
    protected = {
        "tn",
        "tn_target",
        "steps",
        "tol",
        "tnAA",
        "tnAB",
        "xBB",
        "inplace",
    }
    forbidden = protected.intersection(quimb_opts)
    if forbidden:
        names = ", ".join(sorted(forbidden))
        raise TypeError(f"Quimb ALS options cannot override: {names}")

    pair = problem.pair
    left_dim, physical_left, physical_right, right_dim = problem.shape
    left, right = (_svd_initial_factors(problem.target, max_bond)
                   if initial_factors is None else tuple(map(_copy_array, initial_factors)))
    initial_cost = problem.cost(_einsum("aps,sqb->apqb", left, right))

    ket_bond = qtn.rand_uuid()
    bra_bond = qtn.rand_uuid()
    left_ket = qtn.Tensor(
        _copy_array(left),
        inds=(pair.reduced_left_ind, pair.physical_left_ind, ket_bond),
        tags=("__KET__", "__VAR0__"),
    )
    right_ket = qtn.Tensor(
        _copy_array(right),
        inds=(ket_bond, pair.physical_right_ind, pair.reduced_right_ind),
        tags=("__KET__", "__VAR1__"),
    )

    left_bra = left_ket.conj()
    left_bra.reindex_(
        {
            pair.reduced_left_ind: pair.reduced_left_bra_ind,
            ket_bond: bra_bond,
        }
    )
    left_bra.retag_({"__KET__": "__BRA__"})
    right_bra = right_ket.conj()
    right_bra.reindex_(
        {
            pair.reduced_right_ind: pair.reduced_right_bra_ind,
            ket_bond: bra_bond,
        }
    )
    right_bra.retag_({"__KET__": "__BRA__"})

    environment = _quimb_environment_for_problem(problem)
    # ``tnAA`` and ``tnAB`` deliberately share the bra variable tensor views.
    # Quimb updates those views during ALS, which lets us read the solved ket
    # tensors back below while keeping the public fit API in control.
    tn_aa = qtn.TensorNetwork(
        [left_ket, right_ket, left_bra, right_bra, environment],
        virtual=True,
    )
    target = qtn.Tensor(
        _copy_array(problem.target),
        inds=(
            pair.reduced_left_ind,
            pair.physical_left_ind,
            pair.physical_right_ind,
            pair.reduced_right_ind,
        ),
    )
    tn_ab = qtn.TensorNetwork(
        [target, left_bra, right_bra, environment.copy()],
        virtual=True,
    )
    tn_fit = qtn.TensorNetwork(
        [
            qtn.Tensor(
                _copy_array(left),
                inds=(pair.reduced_left_ind, pair.physical_left_ind, ket_bond),
            ),
            qtn.Tensor(
                _copy_array(right),
                inds=(ket_bond, pair.physical_right_ind, pair.reduced_right_ind),
            ),
        ]
    )
    tn_target = qtn.TensorNetwork([target.copy()])

    fit_opts = {
        # Quimb's large-system iterative route uses SciPy LinearOperator,
        # which cannot consume native accelerator dtypes. Keep dense local
        # norm solves in the array backend, as in Pepsy's boundary-MPS FU.
        "dense_solve": True if ar.infer_backend(left) in {"torch", "cupy"} else "auto",
        "solver": None,
        "solver_maxiter": 4,
        "solver_dense": "eigh",
        "enforce_pos": True,
        "pos_smudge": max(rcond, 1e-15),
        "contract_optimize": "greedy",
        "progbar": False,
    }
    fit_opts.update(quimb_opts)
    if monitor_convergence:
        # Reuse Quimb's public native solves and the same live overlap networks.
        # Owning the outer sweep loop makes stopping observable and permits
        # QR/LQ regauging between sweeps without copying tensors to NumPy.
        costs = [initial_cost]
        target_norm = _scalar_float(problem.target_norm)
        if not np.isfinite(target_norm) or target_norm <= 0:
            raise ValueError('monitored ALS requires a positive finite target norm')
        converged, reason = False, 'max_iterations'
        for iteration in range(1, max_iterations + 1):
            qtn.tensor_network_fit_als(
                tn_fit, tn_target, steps=1, tol=0., tnAA=tn_aa, tnAB=tn_ab,
                xBB=target_norm, inplace=False, **fit_opts,
            )
            left = left_ket.transpose(pair.reduced_left_ind, pair.physical_left_ind, ket_bond).data
            right = right_ket.transpose(ket_bond, pair.physical_right_ind, pair.reduced_right_ind).data
            left, right = _gauge_reduced_factors(left, right)
            # Quimb can reorder the live tensor indices during its solve.
            # Write back in that order, including the shared conjugate views.
            for ket, bra, data, inds in (
                (left_ket, left_bra, left,
                 (pair.reduced_left_ind, pair.physical_left_ind, ket_bond)),
                (right_ket, right_bra, right,
                 (ket_bond, pair.physical_right_ind, pair.reduced_right_ind)),
            ):
                ordered = qtn.Tensor(data, inds=inds).transpose(*ket.inds).data
                ket.modify(data=ordered)
                bra.modify(data=_conj(ordered))
            current = problem.cost(_einsum('aps,sqb->apqb', left, right))
            costs.append(current)
            reason = _reduced_als_stop(costs[-2], current, target_norm, tol)
            if reason is not None:
                converged = reason != 'nonfinite_cost'
                break
        return ReducedALSSolution(
            left=left, right=right, costs=tuple(costs), solver='quimb',
            iterations=iteration, converged=converged,
            termination_reason=reason or 'max_iterations',
            target_norm=target_norm,
        )

    target_norm = problem.target_norm
    qtn.tensor_network_fit_als(
        tn_fit, tn_target, steps=max_iterations, tol=tol, tnAA=tn_aa,
        tnAB=tn_ab, xBB=target_norm, inplace=False, **fit_opts,
    )

    left_tensor = tn_aa["__KET__", "__VAR0__"]
    right_tensor = tn_aa["__KET__", "__VAR1__"]
    left = left_tensor.transpose(
        pair.reduced_left_ind,
        pair.physical_left_ind,
        ket_bond,
    ).data
    right = right_tensor.transpose(
        ket_bond,
        pair.physical_right_ind,
        pair.reduced_right_ind,
    ).data
    left, right = _gauge_reduced_factors(left, right)
    final_cost = problem.cost(_einsum("aps,sqb->apqb", left, right))
    return ReducedALSSolution(
        left=left,
        right=right,
        costs=(initial_cost, final_cost),
        solver='quimb',
        target_norm=target_norm,
    )


def _native_reduced_cost(environment, left, right, target):
    """Return the weighted reduced objective without extracting a scalar."""
    theta = _einsum("aps,sqb->apqb", left, right)
    if is_symmray_array(theta):
        theta = theta.copy_with(indices=target.indices)
        theta.fill_missing_blocks()
    delta = theta - target
    return _real(
        _einsum(
            "abAB,ApqB,apqb->",
            environment,
            _conj(delta),
            delta,
        )
    )


def _solve_reduced_als_autodiff_torch(
    problem,
    *,
    max_bond: int,
    max_iterations: int,
    tol: float,
    options: dict[str, Any],
):
    """Use native Torch autograd for the reduced weighted objective."""
    import torch

    left, right = _svd_initial_factors(problem.target, max_bond)
    left = left.detach().clone().requires_grad_(True)
    right = right.detach().clone().requires_grad_(True)
    environment = _open_environment_data(problem.environment)
    target = _native(problem.target)
    initial_cost = _scalar_float(
        _native_reduced_cost(environment, left, right, target).detach()
    )
    optimizer_name = str(options.pop("optimizer", "Adam")).lower()
    learning_rate = float(options.pop("learning_rate", options.pop("lr", 0.05)))
    optimizer_kwargs = dict(options.pop("optimizer_kwargs", {}))
    optimizer_kwargs.setdefault("lr", learning_rate)
    if optimizer_name == "adam":
        optimizer = torch.optim.Adam((left, right), **optimizer_kwargs)
    elif optimizer_name == "lbfgs":
        optimizer = torch.optim.LBFGS((left, right), **optimizer_kwargs)
    else:
        raise ValueError("Torch autodiff optimizer must be 'Adam' or 'LBFGS'")

    last_cost = initial_cost
    for _ in range(max_iterations):
        def closure():
            optimizer.zero_grad()
            value = _native_reduced_cost(environment, left, right, target)
            value.backward()
            return value

        value = optimizer.step(closure)
        if torch.is_tensor(value):
            last_cost = _scalar_float(value.detach())
        else:
            last_cost = _scalar_float(
                _native_reduced_cost(environment, left, right, target).detach()
            )
        if last_cost <= tol:
            break

    left, right = _gauge_reduced_factors(left.detach(), right.detach())
    final_cost = _scalar_float(
        _native_reduced_cost(environment, left, right, target)
    )
    return ReducedALSSolution(
        left=left,
        right=right,
        costs=(initial_cost, final_cost),
    )


def _solve_reduced_als_autodiff_jax(
    problem,
    *,
    max_bond: int,
    max_iterations: int,
    tol: float,
    options: dict[str, Any],
):
    """Use native JAX value-and-grad for the reduced weighted objective."""
    import jax
    import jax.numpy as jnp

    left, right = _svd_initial_factors(problem.target, max_bond)
    environment = _open_environment_data(problem.environment)
    target = _native(problem.target)
    initial_cost = _scalar_float(
        _native_reduced_cost(environment, left, right, target)
    )
    optimizer_name = str(options.pop("optimizer", "adam")).lower()
    learning_rate = float(options.pop("learning_rate", options.pop("lr", 0.05)))
    if options:
        names = ", ".join(sorted(options))
        raise TypeError(f"unsupported JAX autodiff options: {names}")
    if optimizer_name not in {"adam", "sgd"}:
        raise ValueError("JAX autodiff optimizer must be 'adam' or 'sgd'")

    def loss(left_value, right_value):
        return _native_reduced_cost(environment, left_value, right_value, target)

    value_and_grad = jax.value_and_grad(loss, argnums=(0, 1))
    first_moments = (jnp.zeros_like(left), jnp.zeros_like(right))
    second_moments = (jnp.zeros_like(left), jnp.zeros_like(right))
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    last_cost = initial_cost
    for step in range(1, max_iterations + 1):
        value, (grad_left, grad_right) = value_and_grad(left, right)
        if optimizer_name == "sgd":
            left = left - learning_rate * grad_left
            right = right - learning_rate * grad_right
        else:
            first_moments = tuple(
                beta1 * moment + (1.0 - beta1) * grad
                for moment, grad in zip(first_moments, (grad_left, grad_right))
            )
            second_moments = tuple(
                beta2 * moment + (1.0 - beta2) * (jnp.abs(grad) ** 2)
                for moment, grad in zip(second_moments, (grad_left, grad_right))
            )
            corrected_first = tuple(
                moment / (1.0 - beta1**step) for moment in first_moments
            )
            corrected_second = tuple(
                moment / (1.0 - beta2**step) for moment in second_moments
            )
            left = left - learning_rate * corrected_first[0] / (
                jnp.sqrt(corrected_second[0]) + eps
            )
            right = right - learning_rate * corrected_first[1] / (
                jnp.sqrt(corrected_second[1]) + eps
            )
        last_cost = _scalar_float(value)
        if last_cost <= tol:
            break

    left, right = _gauge_reduced_factors(left, right)
    final_cost = _scalar_float(_native_reduced_cost(environment, left, right, target))
    return ReducedALSSolution(
        left=left,
        right=right,
        costs=(initial_cost, final_cost),
    )


def _solve_reduced_als_autodiff(
    problem,
    *,
    max_bond: int,
    max_iterations: int,
    tol: float,
    autodiff_opts: dict[str, Any] | None = None,
) -> ReducedALSSolution:
    """Solve the reduced weighted fit with Quimb's autodiff fitter.

    The open environment is factorized as ``E = W^H W`` on the reduced
    virtual legs. Attaching ``W`` to both the variational tensor and target
    turns the weighted reduced objective into an ordinary Quimb overlap,
    while keeping all tensor data in its native backend.
    """
    options = {} if autodiff_opts is None else dict(autodiff_opts)
    protected = {
        "tn",
        "tn_target",
        "steps",
        "tol",
        "contract_optimize",
        "output_inds",
        "xBB",
        "inplace",
        "constant_tags",
    }
    forbidden = protected.intersection(options)
    if forbidden:
        names = ", ".join(sorted(forbidden))
        raise TypeError(f"autodiff options cannot override: {names}")

    backend = ar.infer_backend(problem.target)
    requested_backend = str(options.get("autodiff_backend", "auto")).lower()
    if backend == "torch" and requested_backend in {"auto", "torch"}:
        options.pop("autodiff_backend", None)
        return _solve_reduced_als_autodiff_torch(
            problem,
            max_bond=max_bond,
            max_iterations=max_iterations,
            tol=tol,
            options=options,
        )
    if backend == "jax" and requested_backend in {"auto", "jax"}:
        options.pop("autodiff_backend", None)
        return _solve_reduced_als_autodiff_jax(
            problem,
            max_bond=max_bond,
            max_iterations=max_iterations,
            tol=tol,
            options=options,
        )

    import quimb.tensor as qtn

    pair = problem.pair
    left_dim, _, _, right_dim = problem.shape
    environment = _open_environment_data(problem.environment)
    open_size = left_dim * right_dim
    open_metric = _reshape(
        _transpose(environment, (2, 3, 0, 1)),
        (open_size, open_size),
    )
    weight = _metric_weight_factor(open_metric)
    if weight is None:
        raise np.linalg.LinAlgError(
            "solver='autodiff' requires a Hermitian positive-semidefinite "
            "reduced environment"
        )

    left, right = _svd_initial_factors(problem.target, max_bond)
    initial_cost = problem.cost(_einsum("aps,sqb->apqb", left, right))
    left_ind = pair.reduced_left_ind
    right_ind = pair.reduced_right_ind
    physical_left_ind = pair.physical_left_ind
    physical_right_ind = pair.physical_right_ind
    fit_bond = qtn.rand_uuid()
    weight_ind = qtn.rand_uuid()
    weight_data = _reshape(weight, (open_size, left_dim, right_dim))
    weight_tensor = qtn.Tensor(
        weight_data,
        inds=(weight_ind, left_ind, right_ind),
        tags=("__WEIGHT__",),
    )
    left_tensor = qtn.Tensor(
        _copy_array(left),
        inds=(left_ind, physical_left_ind, fit_bond),
        tags=("__VAR0__",),
    )
    right_tensor = qtn.Tensor(
        _copy_array(right),
        inds=(fit_bond, physical_right_ind, right_ind),
        tags=("__VAR1__",),
    )
    tn_fit = qtn.TensorNetwork(
        [left_tensor, right_tensor, weight_tensor],
        virtual=True,
    )
    target_tensor = qtn.Tensor(
        _copy_array(problem.target),
        inds=(left_ind, physical_left_ind, physical_right_ind, right_ind),
    )
    tn_target = qtn.TensorNetwork(
        [target_tensor, weight_tensor.copy()],
        virtual=True,
    )

    backend = ar.infer_backend(left)
    autodiff_backend = options.pop(
        "autodiff_backend",
        {"torch": "torch", "jax": "jax"}.get(backend, "autograd"),
    )
    contract_optimize = options.pop("contract_optimize", "auto-hq")
    qtn.tensor_network_fit_autodiff(
        tn_fit,
        tn_target,
        steps=max_iterations,
        tol=tol,
        autodiff_backend=autodiff_backend,
        contract_optimize=contract_optimize,
        xBB=problem.target_norm,
        inplace=True,
        constant_tags="__WEIGHT__",
        **options,
    )
    left = _copy_array(tn_fit["__VAR0__"].data)
    right = _copy_array(tn_fit["__VAR1__"].data)
    left, right = _gauge_reduced_factors(left, right)
    final_cost = problem.cost(_einsum("aps,sqb->apqb", left, right))
    return ReducedALSSolution(
        left=left,
        right=right,
        costs=(initial_cost, final_cost),
    )


def _gauge_reduced_factors(left, right):
    """QR/LQ-gauge ``left @ right`` without changing its joint tensor.

    This is the reduced-tensor gauge fixing used between ALS block updates:
    QR on the left factor absorbs its triangular factor into the right factor,
    then LQ on the right factor absorbs the left factor of that decomposition
    back into the left tensor. Both transformations preserve the represented
    joint tensor exactly while keeping the two block equations better scaled.
    """
    left_shape = left.shape
    right_shape = right.shape
    bond_dim = left_shape[2]

    left_matrix = _reshape(left, (-1, bond_dim))
    left_q, left_r = ar.do("linalg.qr", left_matrix)
    left = _reshape(left_q, left_shape)
    right = _einsum("st,tqb->sqb", left_r, right)

    right_matrix = _reshape(right, (bond_dim, -1))
    # Likewise, use positional-only QR so configured Torch autograd rules
    # remain callable.
    right_q, right_r = ar.do("linalg.qr", _dag(right_matrix))
    right_l = _dag(right_r)
    left = _einsum("aps,st->apt", left, right_l)
    right = _reshape(_dag(right_q), right_shape)
    return left, right


def _dense_problem_metric(problem):
    """Materialize a problem metric only for a dense solver or diagnostic."""
    if problem.metric is None or isinstance(problem.metric, _LazyReducedMetric):
        return _metric_from_environment(problem.pair, problem.environment)
    return _native(problem.metric)


def _dense_problem_linear_term(problem, metric):
    """Return the dense linear term, preserving explicit replacement values."""
    if problem.linear_term is None:
        return _einsum("ij,j->i", metric, _reshape(problem.target, (-1,)))
    if isinstance(problem.linear_term, _LazyReducedVector):
        return problem.linear_term.to_dense()
    return _native(problem.linear_term)


def _reduced_als_stop(previous, current, target_norm, tol):
    """Stop on a normalized residual or complete-sweep objective change."""
    if not np.isfinite(current):
        return 'nonfinite_cost'
    if tol <= 0:
        return None
    if 0 <= current <= tol * target_norm:
        return 'residual_tolerance'
    if abs(previous - current) <= tol * target_norm:
        return 'cost_tolerance'
    return None


def _validated_local_fidelity(norm, target_norm, overlap_abs, eps):
    """Validate the local metric without hiding indefinite/zero norms."""
    if not all(math.isfinite(x) for x in (norm, target_norm, overlap_abs)):
        return None, 'nonfinite_metric'
    if norm <= 0 or target_norm <= 0:
        return None, 'nonpositive_norm'
    # Avoid overflow/underflow in norm*target_norm and abs(overlap)**2.
    ratio = overlap_abs / math.sqrt(norm) / math.sqrt(target_norm)
    fidelity = ratio * ratio
    if not math.isfinite(fidelity) or fidelity > 1 + 256*eps:
        return None, 'unphysical_metric'
    return min(1., fidelity), 'valid'


def _with_local_fidelity(problem, solution, enabled):
    """Measure a phase-invariant fidelity in the same retained environment."""
    if not enabled:
        return solution
    theta = solution.theta()
    if problem.metric is None or isinstance(problem.metric, _LazyReducedMetric):
        norm = _open_environment_quadratic(problem.pair, problem.environment, theta)
        applied = _open_environment_apply(problem.pair, problem.environment, problem.target)
        overlap = _einsum('ApqB,ApqB->', _conj(theta), applied)
    else:
        vector = _reshape(theta, (-1,))
        metric = _native(problem.metric)
        norm = _scalar_float(_real(_einsum('i,ij,j->', _conj(vector), metric, vector)))
        overlap = _einsum('i,ij,j->', _conj(vector), metric, _reshape(problem.target, (-1,)))
    eps = np.finfo(np.float32 if ar.get_dtype_name(theta) in {'float32', 'complex64'} else np.float64).eps
    fidelity, status = _validated_local_fidelity(
        norm, problem.target_norm, _scalar_float(_backend_abs(overlap)), eps,
    )
    return replace(solution, local_fidelity=fidelity,
                   local_infidelity=None if fidelity is None else 1-fidelity,
                   fidelity_status=status)


def solve_reduced_als(
    problem: ReducedUpdateProblem,
    *,
    max_bond: int | None = None,
    max_iterations: int = 20,
    rcond: float = 1e-12,
    tol: float = 1e-12,
    regularization: float = 0.0,
    solver: str = "auto",
    quimb_opts: dict[str, Any] | None = None,
    autodiff_opts: dict[str, Any] | None = None,
    monitor_convergence: bool = False,
    initial_factors: tuple[Any, Any] | None = None,
    measure_fidelity: bool = False,
    torch_backend: str | None = None,
    random_restarts: int = 0,
    restart_seed: int = 0,
) -> ReducedALSSolution:
    """Solve a reduced two-site projection by alternating least squares.

    ``solver="quimb"`` routes the open-leg problem through Quimb's public
    ``tensor_network_fit_als`` API using prebuilt ``tnAA``/``tnAB`` overlap
    networks. ``solver="autodiff"`` uses Quimb's public autodiff fitter after
    factorizing the reduced environment, preserving the weighted objective.
    ``solver="auto"`` selects that native path when possible, and
    otherwise uses direct metric-weighted QR least squares. Set ``solver="qr"``
    to require the PSD weighted least-squares path or ``solver="normal"`` to retain the
    regularized normal-equation fallback. ``regularization`` is a nonnegative
    relative Tikhonov weight; native Quimb ALS does not apply it, so a positive
    value selects the QR path in automatic mode. ``quimb_opts`` is forwarded to
    Quimb's public ALS function after Pepsy's protected problem arguments.
    The native path contracts the open reduced environment directly. The
    physical-identity-expanded dense metric is only needed by the dense
    fallback or when a caller explicitly accesses the compatibility view.
    ``monitor_convergence=True`` owns the outer Quimb sweep loop, regauges
    between sweeps, and reports iterations and a stopping reason. Stopping
    uses cost/target_norm <= tol or the absolute complete-sweep cost change
    divided by target_norm <= tol; tol=0 requests the full iteration budget.
    The dense QR/normal routes use the same criterion when monitoring.
    ``initial_factors=(left, right)`` supplies a dense ALS warm start instead
    of the target SVD. Its shapes are ``(left_dim, physical_left, rank)`` and
    ``(rank, physical_right, right_dim)``. The fit retains that rank, at most
    ``max_bond``. Native symmetry and autodiff routes require the default SVD.

    ``random_restarts=1`` additionally fits one random initialization and
    retains the lower actual residual in the same frozen environment. Trial
    zero uses the normal SVD or supplied factors. ``restart_seed`` controls
    independent factor draws without changing global random streams. Details
    and total iteration work are in ``solver_report['restarts']``. This option
    requires dense ALS; native symmetry and autodiff retain their own routes.

    ``solver="torch"`` opts into dense Torch contractions with physical
    indices batched as RHS columns and guarded Cholesky local solves. An
    uncertified matrix retains the reference relative spectral floor via
    eigendecomposition. QR/LQ balancing and complete-sweep stopping remain.
    ``torch_backend="aot_eager"`` optionally compiles the contraction kernels;
    the default ``None`` is eager. Capture uses Torch's version-sensitive
    AOT interface, as does prepared simple update.
    Conditioning, rank decisions and stopping run outside the compiled graphs.
    This path requires the retained open environment without dense overrides
    and does not accept regularization or other solver-specific options.

    ``measure_fidelity=True`` records normalized squared complex overlap in
    the same local environment, plus its infidelity and validation status.
    Nonfinite, nonpositive or unphysical metrics give ``None``. This is a
    local approximation diagnostic, not global state/operator fidelity.
    """
    from ._als_restarts import random_factors, select_best, validate_restarts

    validate_restarts(random_restarts, restart_seed)
    if not isinstance(max_iterations, int) or max_iterations < 1:
        raise ValueError("max_iterations must be a positive integer")
    if not (0.0 <= rcond < 1.0):
        raise ValueError("rcond must satisfy 0 <= rcond < 1")
    if not np.isfinite(tol) or tol < 0.0:
        raise ValueError("tol must be finite and nonnegative")
    if not isinstance(monitor_convergence, bool):
        raise TypeError('monitor_convergence must be a bool')
    _require_bool('measure_fidelity', measure_fidelity)
    if torch_backend not in {None, 'aot_eager'}:
        raise ValueError('torch_backend must be None or aot_eager')
    if torch_backend is not None and solver != 'torch':
        raise ValueError("torch_backend requires solver='torch'")
    if not np.isfinite(regularization) or regularization < 0.0:
        raise ValueError("regularization must be finite and nonnegative")
    if not isinstance(solver, str) or solver not in {
        "auto",
        "autodiff",
        "normal",
        "qr",
        "quimb",
        "torch",
    }:
        raise ValueError(
            "solver must be 'auto', 'autodiff', 'normal', 'qr', 'quimb', or 'torch'"
        )

    left_dim, physical_left, physical_right, right_dim = problem.shape
    if max_bond is None:
        max_bond = problem.pair.bond_dimension
    if not isinstance(max_bond, int) or max_bond < 1:
        raise ValueError("max_bond must be a positive integer")
    max_bond = min(max_bond, left_dim * physical_left, physical_right * right_dim)

    if initial_factors is not None:
        if is_symmray_array(problem.target) or solver == 'autodiff':
            raise NotImplementedError('initial_factors requires dense ALS')
        if not isinstance(initial_factors, (tuple, list)) or len(initial_factors) != 2:
            raise ValueError('initial_factors must contain left and right arrays')
        left, right = initial_factors
        rank = left.shape[-1] if getattr(left, 'ndim', 0) == 3 else 0
        if (not 1 <= rank <= max_bond or left.shape != (left_dim, physical_left, rank)
                or getattr(right, 'shape', None) != (rank, physical_right, right_dim)):
            raise ValueError('initial_factors shapes or rank do not match the reduced problem')
        from ..backends import infer_backend_signature
        if any(infer_backend_signature(value) != infer_backend_signature(problem.target)
               for value in initial_factors):
            raise ValueError('initial_factors must match target backend, dtype and device')
        if not all(_all_finite(value) for value in initial_factors):
            raise ValueError('initial_factors must be finite')
        max_bond = rank

    if random_restarts:
        if is_symmray_array(problem.target) or solver == 'autodiff':
            raise NotImplementedError('random_restarts requires dense ALS')
        initial = (_svd_initial_factors(problem.target, max_bond)
                   if initial_factors is None else initial_factors)

        def trial(factors):
            return solve_reduced_als(
                problem, max_bond=max_bond, max_iterations=max_iterations,
                rcond=rcond, tol=tol, regularization=regularization, solver=solver,
                quimb_opts=quimb_opts, autodiff_opts=autodiff_opts,
                monitor_convergence=monitor_convergence, initial_factors=factors,
                measure_fidelity=measure_fidelity, torch_backend=torch_backend,
            )

        solutions = [trial(initial)]
        solutions.extend(trial(random_factors(initial, restart_seed+i))
                         for i in range(random_restarts))
        return select_best(solutions, lambda s: problem.cost(s.theta()),
                           restart_seed=restart_seed,
                           initial_name='svd' if initial_factors is None else 'supplied',
                           target_norm=problem.target_norm)

    if monitor_convergence and (is_symmray_array(problem.target) or solver == 'autodiff'):
        raise ValueError('monitor_convergence is supported only for dense Quimb/Torch/QR/normal ALS')

    if is_symmray_array(problem.target):
        if regularization:
            raise NotImplementedError(
                "regularization is not yet available for native Symmray "
                "reduced compression"
            )
        solution = _solve_reduced_als_symmray(
            problem,
            max_bond=max_bond,
            solver=solver,
        )
        return _with_local_fidelity(problem, solution, measure_fidelity)

    if solver == 'torch':
        if regularization or quimb_opts or autodiff_opts:
            raise ValueError("solver='torch' does not accept regularization, quimb_opts or autodiff_opts")
        if (problem.metric is not None and not isinstance(problem.metric, _LazyReducedMetric)
                or problem.linear_term is not None and not isinstance(problem.linear_term, _LazyReducedVector)):
            raise ValueError("solver='torch' requires the retained open environment without dense overrides")
        from ._reduced_torch import solve

        return solve(problem, max_bond=max_bond, max_iterations=max_iterations,
                     tol=tol, rcond=rcond, monitor_convergence=monitor_convergence,
                     initial_factors=initial_factors, torch_backend=torch_backend,
                     measure_fidelity=measure_fidelity)

    # Native Quimb ALS is the stable default because it contracts the open
    # environment directly. Regularization, explicit autodiff, and indefinite
    # diagnostic metrics are the deliberate reasons to select the alternatives
    # below; do not choose them merely because a dense metric is available.
    requested_solver = solver
    if solver == "auto":
        solver = "qr" if regularization else "quimb"
    if solver == "quimb":
        if regularization:
            raise ValueError(
                "solver='quimb' does not support regularization; use "
                "solver='qr' or solver='auto' with regularization=0"
            )
        try:
            solution = _solve_reduced_als_quimb(
                problem,
                max_bond=max_bond,
                max_iterations=max_iterations,
                tol=tol,
                rcond=rcond,
                quimb_opts=quimb_opts,
                monitor_convergence=monitor_convergence,
                initial_factors=initial_factors,
            )
            return _with_local_fidelity(problem, solution, measure_fidelity)
        except ValueError:
            if requested_solver != "auto":
                raise
            solver = "qr"

    if solver == "autodiff":
        solution = _solve_reduced_als_autodiff(
            problem,
            max_bond=max_bond,
            max_iterations=max_iterations,
            tol=tol,
            autodiff_opts=autodiff_opts,
        )
        return _with_local_fidelity(problem, solution, measure_fidelity)

    left, right = (_svd_initial_factors(problem.target, max_bond)
                   if initial_factors is None else tuple(map(_copy_array, initial_factors)))
    metric = _dense_problem_metric(problem)
    linear = _dense_problem_linear_term(problem, metric)
    metric_scale = _metric_scale(metric)
    weight = None if solver == "normal" else _metric_weight_factor(metric)
    if solver == "qr" and weight is None:
        if requested_solver == "auto":
            solver = "normal"
        else:
            raise np.linalg.LinAlgError(
                "solver='qr' requires a Hermitian positive-semidefinite metric"
            )
    use_qr = weight is not None and solver in {"auto", "qr"}
    costs = [problem.cost(_einsum("aps,sqb->apqb", left, right))]
    target_norm = _scalar_float(problem.target_norm) if monitor_convergence else None
    if monitor_convergence and (not np.isfinite(target_norm) or target_norm <= 0):
        raise ValueError('monitored ALS requires a positive finite target norm')
    converged, reason = False, 'max_iterations'
    target_flat = _reshape(problem.target, (-1,))
    eye_left = _eye(left_dim, like=metric)
    eye_physical_left = _eye(physical_left, like=metric)
    eye_physical_right = _eye(physical_right, like=metric)
    eye_right = _eye(right_dim, like=metric)

    for iteration in range(1, max_iterations + 1):
        # vec(Theta) = K_L vec(R_L), with L_R fixed.
        k_left = _einsum(
            "sqb,aA,pP->apqbAPs",
            right,
            eye_left,
            eye_physical_left,
        )
        k_left = _reshape(k_left, (metric.shape[0], -1))
        if use_qr:
            left = _solve_weighted_least_squares(
                k_left,
                target_flat,
                weight,
                rcond,
                regularization,
                metric_scale,
            )
            left = _reshape(left, (left_dim, physical_left, max_bond))
        else:
            normal_left = _dag(k_left) @ metric @ k_left
            rhs_left = _dag(k_left) @ linear
            left = _solve_normal_equations(
                normal_left,
                rhs_left,
                rcond,
                regularization,
                metric_scale,
            )
            left = _reshape(left, (left_dim, physical_left, max_bond))
        left, right = _gauge_reduced_factors(left, right)
        costs.append(problem.cost(_einsum("aps,sqb->apqb", left, right)))

        # vec(Theta) = K_R vec(L_R), with R_L fixed.
        k_right = _einsum(
            "aps,qQ,bB->apqbsQB",
            left,
            eye_physical_right,
            eye_right,
        )
        k_right = _reshape(k_right, (metric.shape[0], -1))
        if use_qr:
            right = _solve_weighted_least_squares(
                k_right,
                target_flat,
                weight,
                rcond,
                regularization,
                metric_scale,
            )
            right = _reshape(right, (max_bond, physical_right, right_dim))
        else:
            normal_right = _dag(k_right) @ metric @ k_right
            rhs_right = _dag(k_right) @ linear
            right = _solve_normal_equations(
                normal_right,
                rhs_right,
                rcond,
                regularization,
                metric_scale,
            )
            right = _reshape(right, (max_bond, physical_right, right_dim))
        left, right = _gauge_reduced_factors(left, right)
        current_cost = problem.cost(_einsum("aps,sqb->apqb", left, right))
        costs.append(current_cost)
        if monitor_convergence:
            reason = _reduced_als_stop(costs[-3], current_cost, target_norm, tol)
            if reason is not None:
                converged = reason != 'nonfinite_cost'
                break
        elif abs(costs[-2] - current_cost) <= tol * max(1.0, costs[-2]):
            break

    solution = ReducedALSSolution(left=left, right=right, costs=tuple(costs),
                              solver='qr' if use_qr else 'normal',
                              iterations=iteration if monitor_convergence else None,
                              converged=converged if monitor_convergence else None,
                              termination_reason=(reason or 'max_iterations') if monitor_convergence else None,
                              target_norm=target_norm)
    return _with_local_fidelity(problem, solution, measure_fidelity)


def _identity_bond_gauge(tn, index):
    """Build an identity SU vector in the bond's native backend/sectors."""
    tensor = tn.tensor_map[next(iter(tn.ind_map[index]))]
    if is_symmray_array(tensor.data):
        from .gauges import _symmray_block_vector, _symmray_bond_chargemap

        return _symmray_block_vector(
            tn, index,
            np.ones(sum(_symmray_bond_chargemap(tn, index).values())),
        )
    return _ones(tn.ind_size(index), like=tensor.data)


def _inverse_gauge_root(gauge):
    """Invert a nonnegative gauge on its support without dividing by zero."""
    def inverse(values):
        supported = values != 0
        safe = ar.do("where", supported, values, 1.0)
        return ar.do("where", supported, safe ** -0.5, 0.0)

    if is_symmray_array(gauge):
        result = gauge.copy()
        result.apply_to_arrays(inverse)
        return result
    return inverse(gauge)


def _validate_local_regauge_opts(options):
    """Retain legacy sweep controls without running a whole-network sweep."""
    options = {} if options is None else dict(options)
    unknown = set(options).difference({"max_iterations", "tol"})
    if unknown:
        raise TypeError(f"local SVD gauge extraction does not accept {sorted(unknown)!r}")
    if options:
        warnings.warn(
            "regauge_opts sweep controls are deprecated and ignored; reduced "
            "updates now extract only the active gauge by local SVD",
            DeprecationWarning,
            stacklevel=3,
        )


def _restore_tensor_network_data(destination, source) -> None:
    """Copy tensor data/exponent from ``source`` into a same-topology TN."""
    if set(destination.tensor_map) != set(source.tensor_map):
        raise ValueError("cannot update inplace with changed tensor ids")
    for tid, tensor in destination.tensor_map.items():
        source_tensor = source.tensor_map[tid]
        if tensor.inds != source_tensor.inds:
            raise ValueError("cannot update inplace with changed tensor indices")
        tensor.modify(data=_copy_array(source_tensor.data))
    destination.exponent = source.exponent


def _local_svd_reduced_state(
    tn,
    pair,
    solution,
    *,
    inplace,
    output_gauges=None,
    materialize_physical=True,
):
    """Extract the active SU gauge in its full exterior-weighted metric."""
    import quimb.tensor as qtn

    left = qtn.Tensor(
        solution.left,
        inds=(pair.reduced_left_ind, pair.physical_left_ind, pair.bond_ind),
    )
    right = qtn.Tensor(
        solution.right,
        inds=(pair.bond_ind, pair.physical_right_ind, pair.reduced_right_ind),
    )
    left = pair.q_left @ left
    right = right @ pair.q_right
    gauges = pair.su_gauges if pair.input_mode == "su_core" else {}
    # The physical working copy carries sqrt(lambda) on exterior legs. SU
    # spectra instead use full lambda there: include the missing half before
    # the endpoint QR/LQ. SVD of the unweighted reduced factors preserves the
    # state but supplies incorrect closures for subsequent cluster updates.
    for tensor in (left, right):
        for index in tensor.inds:
            if index != pair.bond_ind and index in gauges:
                tensor.multiply_index_diagonal_(index, gauges[index] ** 0.5)
    # Factor the rank-sized core rather than forming the full optimized pair.
    # cutoff=0 and renorm=0 retain its amplitude and introduce no new truncation.
    q_left, a = left.split(
        left_inds=tuple(ix for ix in left.inds if ix != pair.bond_ind),
        method="qr", get="tensors",
    )
    b, q_right = right.split(
        left_inds=(pair.bond_ind,), method="lq", get="tensors",
    )
    u, s, v = (a @ b).split(
        left_inds=qtn.bonds(q_left, a), method="svd", absorb=None,
        cutoff=0.0, renorm=0, get="tensors", bond_ind=pair.bond_ind,
    )
    left = _reordered(q_left @ u, left.inds)
    right = _reordered(v @ q_right, right.inds)
    singular_values = s.data
    # Independent fits may share a preparation snapshot. Merge against the
    # current output gauges so a preceding commit's unrelated bond survives.
    output_gauges = (gauges if output_gauges is None else {
        ix: _cast_like(value, gauges[ix]) if ix in gauges else value
        for ix, value in output_gauges.items()
    })
    updated_gauges = {
        index: _copy_array(output_gauges[index]) if index in output_gauges
        else _identity_bond_gauge(tn, index)
        for index in tn.inner_inds() if index != pair.bond_ind
    }
    updated_gauges[pair.bond_ind] = _copy_array(singular_values)
    core = tn.copy()
    for tid, tensor, physical_ind, original_inds, original_dims in (
        (pair.left_tid, left, pair.physical_left_ind,
         pair.physical_left_original_inds, pair.physical_left_original_dims),
        (pair.right_tid, right, pair.physical_right_ind,
         pair.physical_right_original_inds, pair.physical_right_original_dims),
    ):
        if is_symmray_array(tensor.data):
            reference = pair.tn.tensor_map[tid].transpose(*tensor.inds).data
            data = tensor.data.copy_with(indices=tuple(
                tensor.data.indices[axis] if index == pair.bond_ind else reference.indices[axis]
                for axis, index in enumerate(tensor.inds)
            ))
            data.fill_missing_blocks()
            tensor.modify(data=data)
        # Remove full exterior lambda after the weighted split. Only the two
        # endpoint cores change; the physical state and exterior gauges do not.
        for index in tensor.inds:
            if index != pair.bond_ind and index in gauges:
                tensor.multiply_index_diagonal_(
                    index, _inverse_gauge_root(gauges[index]) ** 2,
                )
        if len(original_inds) > 1:
            tensor = tensor.unfuse(
                {physical_ind: original_inds}, {physical_ind: original_dims},
            )
        tensor.transpose_(*tn.tensor_map[tid].inds)
        core.tensor_map[tid].modify(data=tensor.data)

    if inplace:
        # Do not even replace spectator arrays: their identity/version can
        # participate in downstream environment-cache invalidation.
        for tid in (pair.left_tid, pair.right_tid):
            tn.tensor_map[tid].modify(data=core.tensor_map[tid].data)
        core = tn
    # Rebuild after the SVD has aligned any absent native charge sectors on
    # the active bond. Raw native input factors can omit different zero blocks.
    # Stream callers need only the updated SU representation. Avoid a full
    # network gauge insertion when its separate physical snapshot is unused.
    physical_tn = None
    if materialize_physical:
        physical_tn = core.copy()
        physical_tn.gauge_simple_insert(updated_gauges)
    info = {
        "method": "local_svd", "bond_ind": pair.bond_ind,
        "singular_values_normalized": False,
        "physical_which": getattr(pair, 'which', None),
        "reduced_target_shape": pair.theta_shape,
    }
    reused = sum(index != pair.bond_ind for index in gauges)
    return core, updated_gauges, physical_tn, info, reused


def _finish_reduced_gate(
    tn,
    gauges,
    pair: ReducedBondPair,
    problem,
    *,
    max_bond,
    als_opts,
    regauge_opts,
    inplace,
    result_type,
    solution=None,
    materialize_physical=True,
):
    """Solve and extract the active SU gauge without a global gauge sweep."""
    _validate_local_regauge_opts(regauge_opts)
    precomputed = solution is not None
    if solution is None:
        solution = solve_reduced_als(problem, max_bond=max_bond, **als_opts)
    core, updated_gauges, physical_tn, su_info, reused = _local_svd_reduced_state(
        tn, pair, solution, inplace=inplace,
        output_gauges=gauges if precomputed and pair.input_mode == 'su_core' else None,
        materialize_physical=materialize_physical,
    )
    if inplace and hasattr(gauges, "clear"):
        gauges.clear()
        gauges.update(updated_gauges)
        updated_gauges = gauges

    return result_type(
        core=core,
        gauges=updated_gauges,
        physical_tn=physical_tn,
        pair=pair,
        problem=problem,
        solution=solution,
        su_info=su_info,
        reused_gauge_count=reused,
    )


def compress_reduced_loop_cluster(
    tn,
    *,
    where,
    gauges=None,
    boundary_messages=None,
    input_mode: str = "auto",
    run_bp: bool = True,
    bp_runner: str = "plain",
    bp_opts: dict[str, Any] | None = None,
    message_psd_project: bool = True,
    message_psd_floor: float = 0.0,
    bp_convergence: str = "ignore",
    max_bond: int | None = None,
    max_distance: int = 0,
    cluster_mode: str = "graphdistance",
    fillin: bool | int = False,
    max_loop_size: int = 0,
    max_cluster_size: int | None = None,
    include_full_system: bool | None = None,
    autocomplete: bool = True,
    tree_reduction: bool = True,
    psd_project: bool = True,
    psd_floor: float = 0.0,
    optimize="auto-hq",
    loop_cache: ReducedLoopClusterCache | None = None,
    plan_cache: ContractionPlanCache | None = None,
    cost_check: bool = False,
    max_flops_log10: float | None = None,
    max_peak_memory_log2: float | None = None,
    on_budget: str = "raise",
    smudge: float = 0.0,
    als_opts: dict[str, Any] | None = None,
    regauge_opts: dict[str, Any] | None = None,
    regauge: bool = False,
    inplace: bool = False,
) -> ReducedLoopClusterCompressionResult:
    """Compress one PEPS or PEPO bond with a finite BP/SU-closed cluster.

    The selected neighboring tensors are QR/LQ-reduced as
    ``A = Q_L R_L`` and ``B = L_R Q_R``. Spectator tensors within
    ``max_distance`` of the active pair are retained in the double-layer
    environment; every cut boundary is closed with either the supplied
    directed D2BP ``boundary_messages`` or stored SU ``diag(lambda)``
    closures. The identity gate is used internally, so the reduced ALS target
    is the current state and the only approximation is the requested bond
    truncation.

    ``max_loop_size=0`` is the inexpensive buffered-cluster pass. A positive
    ``max_loop_size`` switches to the additive open-leg loop-cluster metric,
    with ``max_distance`` as its base region. Set ``regauge=True`` to extract
    only the active SU gauge by local SVD after truncation; exterior gauges
    and spectator core tensors stay fixed. The default returns the physical
    tensor network. A changed bond dimension invalidates
    the old BP messages, so rerun D2BP before another compression step.

    Parameters
    ----------
    tn
        Dense or native Symmray PEPS/PEPO core or physical network.
        ``input_mode`` makes the representation explicit; native Symmray uses
        the graded SVD adapter in ``solve_reduced_als``.
    where
        Ordered neighboring site coordinates identifying the active bond.
    gauges
        Optional SU/simple-update bond vectors already absorbed by ``tn`` for
        the purpose of the reduced environment.
    boundary_messages
        Optional directed D2BP matrices keyed by
        ``(bond_index, destination_tid)``. These must describe the working
        tensor network after any supplied gauges are inserted.
    input_mode, run_bp, bp_runner, bp_opts
        Shared physical/SU-core and fresh-D2BP controls. With ``"auto"``,
        supplied gauges mean ``tn`` is an SU core; with no closures, fresh BP
        runs unless ``run_bp=False``.
    bp_convergence
        Policy for an unfinished fresh BP solve: ``"ignore"``, ``"warn"``,
        or ``"raise"``.
    message_psd_project
        Whether to Hermitian/PSD-project supplied D2BP boundary messages.
    message_psd_floor
        Relative eigenvalue floor used by ``message_psd_project``.
    max_bond
        Maximum active-bond dimension ``chi``. ``None`` keeps the original
        dimension.
    max_distance
        Graph radius, or maximum base-loop size with ``cluster_mode='loopunion'``.
    cluster_mode, fillin
        Shared Quimb base-patch selector. Loop-union cutoff four gives the
        centered six-site patch on an interior square-lattice bond.
    max_loop_size, max_cluster_size
        Raw generalized-loop cutoff or paper-facing total-region cutoff.
        Specify at most one nonzero cutoff. ``max_cluster_size`` includes the
        active/base support.
    tree_reduction
        Apply the fixed-point tree-like region reduction before contraction.
    loop_cache
        Optional reusable loop-geometry cache. When omitted, a cache is
        created on the prepared pair; pass a cache explicitly when repeating
        this helper for several cutoff values.
    plan_cache
        Optional topology-keyed Cotengra plan cache for repeated regional
        contractions.
    cost_check, max_flops_log10, max_peak_memory_log2, on_budget
        Optional Cotengra preflight and budget controls. All loop-region trees
        are built before any region contraction.
    regauge
        Extract the active diagonal gauge by local SVD after ALS, preserving
        exterior gauges and spectator core tensors.
    inplace
        Mutate ``tn`` with the returned representation. With ``regauge=False``
        this is only allowed when no external gauges were supplied.
    """
    if not isinstance(max_distance, (int, np.integer)) or max_distance < 0:
        raise ValueError("max_distance must be a nonnegative integer")
    max_distance = int(max_distance)
    if not isinstance(regauge, bool):
        raise TypeError("regauge must be a bool")

    gauges_work = {} if gauges is None else gauges
    als_opts = {} if als_opts is None else dict(als_opts)
    regauge_opts = {} if regauge_opts is None else dict(regauge_opts)
    forbidden_regauge = {"gauges", "info", "inplace"}
    forbidden = forbidden_regauge.intersection(regauge_opts)
    if forbidden:
        names = ", ".join(sorted(forbidden))
        raise TypeError(
            f"pass {names} via compress_reduced_loop_cluster(), "
            "not regauge_opts"
        )

    pair = prepare_reduced_bond_pair(
        tn,
        gauges_work,
        where=where,
        boundary_messages=boundary_messages,
        input_mode=input_mode,
        run_bp=run_bp,
        bp_runner=bp_runner,
        bp_opts=bp_opts,
        bp_convergence=bp_convergence,
        message_psd_project=message_psd_project,
        message_psd_floor=message_psd_floor,
        smudge=smudge,
    )
    # Route even the zero-loop buffered cluster through the open-leg cluster
    # builder. This keeps the first pass inexpensive (one counted region) but
    # applies the paper's Hermitian/PSD environment safeguard consistently.
    problem = loop_cluster_reduced_update_problem(
        pair,
        None,
        max_loop_size=max_loop_size,
        max_cluster_size=max_cluster_size,
        base_radius=max_distance,
        cluster_mode=cluster_mode,
        fillin=fillin,
        include_full_system=include_full_system,
        autocomplete=autocomplete,
        tree_reduction=tree_reduction,
        psd_project=psd_project,
        psd_floor=psd_floor,
        optimize=optimize,
        loop_cache=loop_cache,
        plan_cache=plan_cache,
        cost_check=cost_check,
        max_flops_log10=max_flops_log10,
        max_peak_memory_log2=max_peak_memory_log2,
        on_budget=on_budget,
    )

    solution = solve_reduced_als(problem, max_bond=max_bond, **als_opts)
    physical_tn = pair.reconstruct_tn(solution.left, solution.right)

    if regauge:
        _validate_local_regauge_opts(regauge_opts)
        core, updated_gauges, physical_tn, su_info, reused = _local_svd_reduced_state(
            tn, pair, solution, inplace=inplace,
        )
        if inplace:
            gauges_work.clear()
            gauges_work.update(updated_gauges)
            updated_gauges = gauges_work
    else:
        if inplace and pair.input_mode == "su_core":
            raise ValueError(
                "inplace=True with external gauges requires regauge=True; "
                "otherwise the old gauges would be applied twice"
            )
        if inplace:
            _restore_tensor_network_data(tn, physical_tn)
            core = tn
            physical_tn = tn
        else:
            core = physical_tn
        updated_gauges = {}
        su_info = {}
        reused = 0

    return ReducedLoopClusterCompressionResult(
        core=core,
        gauges=updated_gauges,
        physical_tn=physical_tn,
        pair=pair,
        problem=problem,
        solution=solution,
        su_info=su_info,
        reused_gauge_count=reused,
        regauged=regauge,
    )


def apply_reduced_loop_cluster_gate(
    tn,
    gauges=None,
    gate=None,
    *,
    where,
    which: str | None = None,
    boundary_messages=None,
    input_mode: str = "auto",
    run_bp: bool = True,
    bp_runner: str = "plain",
    bp_opts: dict[str, Any] | None = None,
    message_psd_project: bool = True,
    message_psd_floor: float = 0.0,
    bp_convergence: str = "ignore",
    max_bond: int | None = None,
    max_loop_size: int = 0,
    max_cluster_size: int | None = None,
    base_radius: int = 0,
    cluster_mode: str = "graphdistance",
    fillin: bool | int = False,
    include_full_system: bool | None = None,
    autocomplete: bool = True,
    tree_reduction: bool = True,
    psd_project: bool = True,
    psd_floor: float = 0.0,
    optimize="auto-hq",
    loop_cache: ReducedLoopClusterCache | None = None,
    plan_cache: ContractionPlanCache | None = None,
    cost_check: bool = False,
    max_flops_log10: float | None = None,
    max_peak_memory_log2: float | None = None,
    on_budget: str = "raise",
    smudge: float = 0.0,
    als_opts: dict[str, Any] | None = None,
    regauge_opts: dict[str, Any] | None = None,
    inplace: bool = False,
    materialize_physical: bool = True,
) -> ReducedLoopClusterGateResult:
    """Apply one adjacent two-site PEPS gate with the reduced loop metric.

    With ``gauges``, ``tn`` is a simple-update representation and
    ``tn.copy().gauge_simple_insert(gauges)`` is the physical PEPS. With
    ``boundary_messages``, the directed D2BP matrices close omitted cluster
    boundaries for the current working network; if gauges are also supplied,
    the messages must correspond to the gauged working network. The helper
    builds the QR/LQ reduced pair, solves the loop-cluster weighted ALS
    problem, and extracts the active diagonal SU gauge from an SVD of the
    optimized endpoint factors' small QR/LQ core, with full exterior SU
    weights included in that split. Exterior gauges and spectator core
    tensors remain fixed. The singular values retain their amplitude, and
    full exterior gauges are removed on their support. No whole-network
    gauge sweep is performed. Legacy ``regauge_opts`` sweep controls are
    deprecated and ignored with a warning.

    ``cluster_mode='loopunion', base_radius=4, fillin=True`` contracts the
    six-site base patch directly when ``max_loop_size=0``. Dense PEPO gates
    can select ``which='upper'`` or ``which='lower'``; lower gates act with
    Quimb's ``O G^T`` convention. Explicit right-applied gates require one
    transpose supplied by the caller. One-sided gates keep the untouched
    physical leg on Q. With ``which='both'``, pass ``(upper_gate, lower_gate)``
    for one joint fit retaining both physical legs.

    ``loop_cache`` optionally reuses topology-only generalized-loop geometry
    when the same active bond is updated repeatedly with different loop
    cutoffs. It does not cache tensor contractions or boundary messages.

    ``materialize_physical=False`` omits the separate physical network from
    the result (``physical_tn=None``); the updated core and gauges are retained.
    """
    _require_bool('materialize_physical', materialize_physical)
    # Preserve the historical ``(tn, gauges, gate)`` positional form while
    # allowing the natural message-only ``(tn, gate, ...)`` form.
    if gate is None:
        if gauges is None or hasattr(gauges, "items"):
            raise TypeError("apply_reduced_loop_cluster_gate() requires a gate")
        gate, gauges = gauges, None

    if gauges is None:
        gauges = {}
    als_opts = {} if als_opts is None else dict(als_opts)
    regauge_opts = {} if regauge_opts is None else dict(regauge_opts)
    forbidden_regauge = {"gauges", "info", "inplace"}
    forbidden = forbidden_regauge.intersection(regauge_opts)
    if forbidden:
        names = ", ".join(sorted(forbidden))
        raise TypeError(f"pass {names} via the reduced gate helper, not regauge_opts")

    pair = prepare_reduced_bond_pair(
        tn,
        gauges,
        where=where,
        which=which,
        boundary_messages=boundary_messages,
        input_mode=input_mode,
        run_bp=run_bp,
        bp_runner=bp_runner,
        bp_opts=bp_opts,
        bp_convergence=bp_convergence,
        message_psd_project=message_psd_project,
        message_psd_floor=message_psd_floor,
        smudge=smudge,
    )
    problem = loop_cluster_reduced_update_problem(
        pair,
        gate,
        which=which,
        max_loop_size=max_loop_size,
        max_cluster_size=max_cluster_size,
        base_radius=base_radius,
        cluster_mode=cluster_mode,
        fillin=fillin,
        include_full_system=include_full_system,
        autocomplete=autocomplete,
        tree_reduction=tree_reduction,
        psd_project=psd_project,
        psd_floor=psd_floor,
        optimize=optimize,
        loop_cache=loop_cache,
        plan_cache=plan_cache,
        cost_check=cost_check,
        max_flops_log10=max_flops_log10,
        max_peak_memory_log2=max_peak_memory_log2,
        on_budget=on_budget,
    )
    return _finish_reduced_gate(
        tn,
        gauges,
        pair,
        problem,
        max_bond=max_bond,
        als_opts=als_opts,
        regauge_opts=regauge_opts,
        inplace=inplace,
        result_type=ReducedLoopClusterGateResult,
        materialize_physical=materialize_physical,
    )
