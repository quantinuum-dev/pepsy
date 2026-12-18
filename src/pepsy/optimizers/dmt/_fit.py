"""Numerical fit steps for pure MPSs and density MPOs."""

from collections import defaultdict, OrderedDict
from collections.abc import Mapping
from contextlib import ExitStack, contextmanager, nullcontext
from functools import lru_cache, partial
from itertools import accumulate
from math import exp2, isfinite, log2, prod, sqrt
from os import environ
from pathlib import Path
from time import perf_counter

import autoray as ar
import cotengra as ctg
import numpy as np
import quimb.tensor as qtn
from quimb.utils import tree_map

from ..._internal.quimb import quimb_fit_guess_method, run_seeded_quimb
from ..._internal.validation import is_strict_integer, normalize_integer, normalize_integer_tuple
from ...backends.config import _ensure_dense_backend_dispatch
from ...backends.convert import to_float
from ...fitting._density_dmrg import _read_sweep_densities, _run_joint_sweeps
from ...fitting._density_mpo import (
    _batched_qubit_mpo_densities,
    _density_window_transfers,
    _dmt_density_guess,
    _operator_vectors,
    _rdm_coordinates,
    _real_mpo_guess,
    _restore_mpo,
)
from ...fitting._density_objective import (
    _DIAGONAL_COPY_TAG,
    _DIAGONAL_GATE_TAGS,
    _GATE_STRUCTURE_TAGS,
    _RDM_RESIDUAL_BLOCK_ELEMENTS,
    _ReplicaWindowGroups,
    _ReplicaWindows,
    _closed_scalar_network,
    _contraction_layout,
    _expectations,
    _global_fidelity_kernel,
    _loss_parts,
    _mpo_expectations,
    _network_layout,
    _norm_and_densities,
    _rdm_kernel,
    _read_target,
    _replica_purities,
    _square_norm,
    _target_readout,
    _trace_and_densities,
    _trace_replica_loss,
)
from ...fitting._density_refine import _NLOPT_REFINERS, _recover_global_fit, _refine_density_fit
from ...fitting._density_warmup import _run_one_site_warmup
from ...fitting._density_window import _WindowRDMs, _fit_window, _gate_window_seed
from ...fitting.local import FIT
from ...operators import FirstDegreeMPO
from ...solvers.gradient import GradientOptimizer, _LossWithData, _resolve_solver
from ...tensors.contractions import build_optimizer


_read_sweep_mpo_densities = partial(_read_sweep_densities, density_mpo=True)


def _nonnegative(value, name):
    value = float(value)
    if not isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative.")
    return value


def _gate_peak_limit(peak_bytes, log2_peak_bytes):
    if log2_peak_bytes is not None:
        if peak_bytes is not None:
            raise ValueError("Supply the peak limit in bytes or log2 bytes.")
        log2_peak = _nonnegative(log2_peak_bytes, "gate_batch_max_log2_peak_bytes")
        try:
            limit = exp2(log2_peak)
        except OverflowError as exc:
            raise ValueError("gate_batch_max_log2_peak_bytes is too large.") from exc
        peak_bytes = int(limit)
        # A limit copied from the log2 report should include the original byte count.
        if limit != peak_bytes and log2(peak_bytes + 1) == log2_peak:
            peak_bytes += 1
        elif log2(peak_bytes) > log2_peak:
            peak_bytes -= 1
    if peak_bytes is not None:
        peak_bytes = normalize_integer(peak_bytes, name="gate_batch_max_peak_bytes")
        if peak_bytes < 1:
            raise ValueError("gate_batch_max_peak_bytes must be positive.")
    return peak_bytes


def _validate_center_site(site, length):
    if site is not None:
        site = normalize_integer(site, name="center_site")
        if not 0 <= site < length:
            raise ValueError("center_site must be a site in the chain.")
    return site


def _reference_accuracy(target, target_norm, densities, patches, comparison, read_densities, optimize, *, density_mpo):
    """Measure how much the fit targets change at a larger replay cap."""
    panels = dict(zip(patches, densities))
    check_norm, check_panels = read_densities(comparison, tuple(panels), optimize)
    check_norm = _validate_target_normalization(check_norm, density_mpo, "larger replay reference")
    if density_mpo:
        from ...tensors.observables import tn_fidelity

        fidelity = to_float(tn_fidelity(target, comparison, contraction_opt=optimize))
    else:
        overlap = target.make_overlap(comparison, layer_tags=None).contract(all, optimize=optimize)
        amplitude = to_float(abs(overlap)) / sqrt(target_norm) / sqrt(check_norm)
        fidelity = amplitude**2
    errors = tuple(_square_norm(a - b) for a, b in zip(panels.values(), check_panels))
    report = {
        "infidelity": max(0., 1. - fidelity),
        "reference_bond": target.max_bond() or 1,
        "check_bond": comparison.max_bond() or 1,
        "density_error": None,
        "max_patch_error": None,
        "worst_patch": None,
    }
    if errors:
        errors = ar.to_numpy(ar.do("stack", errors))
        worst = int(errors.argmax())
        report.update(density_error=float(errors.mean()), max_patch_error=float(errors[worst]),
                      worst_patch=tuple(panels)[worst])
    return report


def _observable_terms(observables):
    for op, weight, *target in observables:
        if len(target) > 1:
            raise ValueError("Use (mpo, weight) or (mpo, weight, reference) for each observable.")
        weight = _nonnegative(weight, "observable weight")
        if target and target[0] is not None:
            reference = complex(target[0])
            if not (isfinite(reference.real) and isfinite(reference.imag)):
                raise ValueError("Observable references must be finite.")
            yield op, weight, reference
        else:
            yield op, weight


def _with_fit_tolerances(options, *, ftol=None, gtol=None):
    """Supply first-stage defaults while honoring each solver's option aliases."""
    options = dict(options or {})
    for key, alias, value, default in (
        ("ftol", "ftol_rel", ftol, 1e-12),
        ("gtol", "xtol_rel", gtol, 1e-9),
    ):
        if value is not None:
            options.pop(alias, None)
            options[key] = _nonnegative(value, key)
        elif alias not in options:
            options.setdefault(key, default)
    return options


def _uses_lbfgs(solver, options):
    if not isinstance(solver, str) or solver.strip().lower() == "dmrg":
        return False
    try:
        backend, shortcut = _resolve_solver(solver)
    except ValueError:
        return False
    if backend in ("torch-lbfgs", "jax-lbfgs"):
        return True
    if backend.removeprefix("fd-") in ("scipy", "nlopt"):
        if shortcut is not None and "method" not in options:
            method = options.get("algorithm", shortcut)
        else:
            method = options.get("algorithm", options.get("optimizer")) or options.get("method")
        if method is None or str(method).strip().upper().replace("-", "_") in {
            "LBFGS", "L_BFGS", "L_BFGS_B", "LD_LBFGS",
        }:
            return True
    return False


def _mps_replay_thresholds(cumulative, local_floor, cumulative_floor):
    if cumulative is not None:
        cumulative = _nonnegative(cumulative, "mps_cumulative_fidelity")
        local_floor = _nonnegative(local_floor, "mps_min_local_fidelity")
        cumulative_floor = _nonnegative(cumulative_floor, "mps_min_cumulative_fidelity")
        if not (0 < local_floor <= 1 and 0 < cumulative_floor < 1 and 0 <= cumulative <= 1):
            raise ValueError("Invalid MPS replay fidelity thresholds or cumulative fidelity.")
    return cumulative, local_floor, cumulative_floor


def _chain_support(sites, coordinate_to_site, name, *, allow_scalar=False):
    if coordinate_to_site is None or is_strict_integer(sites):
        return normalize_integer_tuple(sites, name=name, allow_scalar=allow_scalar)
    try:
        labels = tuple(sites)
    except TypeError:
        return normalize_integer_tuple(sites, name=name, allow_scalar=allow_scalar)
    support = []
    for label in labels:
        if is_strict_integer(label):
            support.append(int(label))
            continue
        coordinate = normalize_integer_tuple(label, name=f"{name} coordinate", allow_scalar=False)
        if coordinate not in coordinate_to_site:
            raise ValueError(f"{name} contains coordinate {coordinate} outside the mapper.")
        support.append(coordinate_to_site[coordinate])
    return tuple(support)


def _lattice_in_chain_order(lattice, coordinate_to_site):
    if lattice is None:
        return None
    from ...operators import ClusterLattice

    if not isinstance(lattice, ClusterLattice):
        raise TypeError("lattice must be a ClusterLattice.")
    if coordinate_to_site is None:
        return lattice
    chain_sites = tuple(range(len(coordinate_to_site)))
    if set(lattice.sites) == coordinate_to_site.keys():
        chain_sites = tuple(sorted(lattice.sites, key=coordinate_to_site.__getitem__))
    elif set(lattice.sites) != set(chain_sites):
        raise ValueError("lattice.sites must match the mapper's coordinates or chain indices.")
    return ClusterLattice.from_edges(chain_sites, lattice.edges, name=lattice.name)


@lru_cache(maxsize=16)
def _patch_supports(length, width, explicit, lattice):
    if explicit is not None:
        for patch in explicit:
            if not patch or len(set(patch)) != len(patch) or min(patch) < 0 or max(patch) >= length:
                raise ValueError(f"Invalid density patch {patch} for a chain of length {length}.")
        return explicit
    width = min(width, length)
    if lattice is None:
        return tuple(tuple(range(i, i + width)) for i in range(length - width + 1))
    order = {site: i for i, site in enumerate(lattice.sites)}
    return tuple(tuple(sorted(order[site] for site in shape.sites))
                 for shape in lattice.connected_cluster_shapes(width, min_sites=width))


@contextmanager
def _jax_precision(dtype):
    import jax

    x64 = nullcontext()
    if dtype in {"float64", "complex128"} and not jax.config.x64_enabled:
        enable_x64 = getattr(jax, "enable_x64", None)
        if enable_x64 is None:
            from jax.experimental import enable_x64
        x64 = enable_x64()
    matmul = (jax.default_matmul_precision("highest")
              if jax.config.jax_default_matmul_precision is None else nullcontext())
    with x64, matmul:
        yield


def _working_dtype(arrays, dtype, *, complex_required):
    dtype = (np.result_type(*(ar.get_dtype_name(array) for array in arrays), np.float32)
             if dtype is None else np.dtype(dtype))
    return np.result_type(dtype, np.complex64) if complex_required else dtype


def _working_arrays(state, networks, *, complex_required=False, preserve_numpy=False, dtype=None):
    sample = state.tensors[0].data
    backend = ar.infer_backend(sample)
    arrays = tuple(tensor.data for tn in networks for tensor in tn)
    if backend not in {"numpy", "jax", "torch", "cupy"} or any(
        ar.infer_backend(array) not in {"numpy", backend} for array in arrays
    ):
        raise TypeError("DMT fitting requires dense NumPy, JAX, Torch or CuPy networks on a common backend.")
    dtype = _working_dtype(arrays, dtype, complex_required=complex_required)
    if backend == "numpy" and preserve_numpy:
        return nullcontext(), lambda array: np.asarray(array, dtype=dtype)
    if backend == "cupy":
        import cupy

        def convert(array):
            if ar.infer_backend(array) == "cupy" and array.device != sample.device:
                raise ValueError("DMT fit inputs must use the same CUDA device.")
            return cupy.asarray(array, dtype=dtype)

        return sample.device, convert
    if backend == "torch":
        import torch

        torch_dtype = getattr(torch, dtype.name)

        def convert(array):
            return torch.as_tensor(array, dtype=torch_dtype, device=sample.device).detach()

        return nullcontext(), convert

    import jax.numpy as jnp

    device = sample.device if backend == "jax" else None
    return _jax_precision(dtype.name), lambda array: jnp.asarray(array, dtype=dtype, device=device)


def _replay_gate_payloads(gates, source, convert):
    from ...operators.circuit_lightcone import _convert_gate

    backend = ar.infer_backend(source.tensors[0].data)
    for array, sites in gates:
        array = _convert_gate(array, backend, convert)
        width = len(sites)
        if width <= 2:
            yield array, sites
            continue
        # MpsOptimizer's dense gate stream accepts up to two sites. Factor
        # larger gates exactly in increasing chain order.
        order = tuple(sorted(range(width), key=sites.__getitem__))
        sites = tuple(sites[i] for i in order)
        axes = order + tuple(i + width for i in order)
        # The compressor groups the MPS and sub-MPO by their shared site tags.
        submpo = qtn.MatrixProductOperator.from_dense(
            ar.do("transpose", array, axes), dims=(2,) * width, sites=sites, L=source.L,
            site_tag_id=source.site_tag_id, method="qr",
        )
        yield "submpo", submpo, sites


def _two_site_diagonal_factors(gate):
    eye = ar.do("eye", 2, dtype=ar.get_dtype_name(gate), like=gate)
    diagonal = ar.do("diagonal", gate.reshape(4, 4)).reshape(2, 2)
    return eye[:, :, None] * eye[:, None, :], diagonal[:, :, None] * eye[None, :, :]


def _insert_two_site_diagonal_gate(target, factors, sites):
    # Keep an ordinary site-tagged network for the FIT initializer and expose
    # the exact two-spin phase table when closing a scalar contraction.
    physical = tuple(target.site_ind(site) for site in sites)
    left, right, bond = (qtn.rand_uuid() for _ in range(3))
    inputs = left, right
    copy = qtn.Tensor(factors[0],
                      inds=(left, physical[0], bond), tags=(target.site_tag(sites[0]), _DIAGONAL_COPY_TAG))
    phase = qtn.Tensor(factors[1],
                       inds=(bond, right, physical[1]), tags=(target.site_tag(sites[1]), _DIAGONAL_GATE_TAGS[1, 2]))
    target.gate_inds_with_tn_(physical, qtn.TensorNetwork((copy, phase)), inputs, physical)


def _layered_gate_target(source, gates, convert, *, gate_factors=None):
    """Append exact gate factors with one chain-site tag per factor."""
    from ...operators.circuit_lightcone import _is_diagonal_gate

    target = source.copy()
    gates = tuple(gates)
    gate_factors = {} if gate_factors is None else gate_factors
    for (array, _), payload in zip(gates, _replay_gate_payloads(gates, source, convert), strict=True):
        if len(payload) == 3:
            _, gate, sites = payload
            target.gate_inds_with_tn_(
                tuple(target.site_ind(site) for site in sites), gate,
                tuple(gate.lower_ind(site) for site in sites), tuple(gate.upper_ind(site) for site in sites),
            )
            continue
        gate, sites = payload
        key = id(array)
        if key not in gate_factors:
            diagonal = _is_diagonal_gate(array)
            factors = _two_site_diagonal_factors(gate) if diagonal and len(sites) == 2 else None
            # Reuse fixed gate data across all cones in this batch. Each
            # target still receives its own indices and site tags.
            gate_factors[key] = diagonal, factors
        diagonal, factors = gate_factors[key]
        if len(sites) == 2:
            # Spatial splitting preserves site tags for the FIT initializer
            # and leaves the full layered graph available to the planner.
            if diagonal:
                _insert_two_site_diagonal_gate(target, factors, sites)
            else:
                target.gate_(gate, sites, contract="split-gate", propagate_tags="register",
                             method="svd", absorb="both", cutoff=0.)
        else:
            tags = _DIAGONAL_GATE_TAGS[0, 1] if diagonal else None
            target.gate_(gate, sites, contract=False, propagate_tags="register", tags=tags)
    return target


def _gate_replica_targets(source, target, gates, patches, convert, *, gate_factors=None):
    """Build the local targets for cross traces and target purities."""
    from ...operators.circuit_lightcone import _backward_support_cones, _is_diagonal_gate

    supports = tuple(sites for _, sites in gates)
    gate_factors = {} if gate_factors is None else gate_factors
    diagonal = tuple(gate_factors[id(gate)][0] if id(gate) in gate_factors else _is_diagonal_gate(gate)
                     for gate, _ in gates)
    cones = _backward_support_cones(supports, diagonal, patches)

    def purity_cone(patch, cone):
        sites = frozenset(patch)

        def crosses(index):
            support = supports[index]
            return not sites.isdisjoint(support) and not sites.issuperset(support)

        # A local suffix only conjugates the RDM. In the preceding diagonal
        # block, commute local gates to that suffix and keep crossing gates.
        stop = len(cone)
        while stop and not crosses(cone[stop - 1]):
            stop -= 1
        start = stop
        while start and diagonal[cone[start - 1]]:
            start -= 1
        return cone[:start] + tuple(i for i in cone[start:stop] if crosses(i))

    purity_cones = tuple(purity_cone(patch, cone) for patch, cone in zip(patches, cones, strict=True))

    density_mpo = isinstance(source, qtn.MatrixProductOperator)
    targets = {tuple(range(len(gates))): target}

    def group_targets(active_cones):
        groups = {}
        for patch, selected in zip(patches, active_cones, strict=True):
            groups.setdefault(selected, []).append(patch)
        for selected in groups:
            if selected in targets:
                continue
            local_gates = tuple(gates[i] for i in selected)
            if density_mpo:
                local_target, _, _, _ = _operator_vectors(source, None, (), (2,) * source.L, convert, gates=local_gates)
            else:
                local_target = _layered_gate_target(source, local_gates, convert, gate_factors=gate_factors)
            targets[selected] = local_target
        return tuple((tuple(patch_group), targets[selected]) for selected, patch_group in groups.items())

    groups = group_targets(cones)
    purity_groups = None if purity_cones == cones else group_targets(purity_cones)
    return groups, tuple(map(len, cones)), purity_groups, tuple(map(len, purity_cones))


def _cupy_autodiff(backend, dtype):
    """Use the producing CUDA stream and device at the DLPack boundary."""
    import cupy

    _ensure_dense_backend_dispatch(backend)
    if backend == "jax":
        import jax
        from jax.dlpack import from_dlpack

        try:
            jax.devices("gpu")
        except RuntimeError as exc:
            raise RuntimeError("CuPy fitting with autodiff_backend='jax' requires JAX CUDA support.") from exc
        context = _jax_precision(dtype)
    else:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CuPy fitting with autodiff_backend='torch' requires Torch CUDA support.")
        from_dlpack = torch.from_dlpack
        context = nullcontext()

    def convert(array):
        if ar.infer_backend(array) != "cupy":
            return array
        if not array.flags.c_contiguous:
            array = cupy.ascontiguousarray(array)
        return from_dlpack(array)

    return context, convert, cupy.from_dlpack


def _validate_network(network, kind, dimensions=None):
    if not isinstance(network, kind) or network.cyclic or network.isfermionic():
        raise TypeError(f"DMT fitting requires an open-boundary bosonic {kind.__name__}.")
    if network.num_tensors != network.L or any(
        len(network.select_tensors(tag)) != 1 for tag in network.site_tags
    ):
        raise ValueError("Each input network must have one tensor on every site.")
    if dimensions is not None:
        if isinstance(network, qtn.MatrixProductState):
            if tuple(network.phys_dim(i) for i in range(network.L)) != dimensions:
                raise ValueError("The state and global target must have matching physical dimensions.")
            return
        upper = tuple(network.phys_dim(i, which="upper") for i in range(network.L))
        lower = tuple(network.phys_dim(i, which="lower") for i in range(network.L))
        if upper != dimensions or lower != dimensions:
            raise ValueError("The state and each MPO must have matching physical dimensions.")


def _prepare(network, convert, *, normalize=True):
    network = network.copy()
    network.apply_to_arrays(convert)
    if normalize:
        # The state and propagation step only enter normalized readouts.
        network.exponent = 0.0
    elif network.exponent:
        network.distribute_exponent()
    return network


def _order_network_cores(network, order):
    """Use chain order for both packed parameter keys and array axes."""
    if any(tid != i or tensor is not network[i] for i, (tid, tensor) in enumerate(network.tensor_map.items())):
        # Replay can replace tensor IDs even when the graph and ranks are
        # identical. Packed objectives require the same parameter keys.
        ordered = qtn.TensorNetwork(tuple(network[i] for i in range(network.L))).view_like_(network)
        ordered.exponent = network.exponent
        network = ordered
    network.permute_arrays(order)
    return network


def _set_fixed_bonds(network, cap):
    """Zero-extend a working MPS or MPO within the exact open-chain rank bounds."""
    operator = isinstance(network, qtn.MatrixProductOperator)
    order = "lrud" if operator else "lrp"
    physical_axes = 2 if operator else 1
    network = _order_network_cores(network, order)

    def grow(rank, dimension):
        return min(cap, rank * dimension)

    dimensions = tuple(prod(network[i].shape[-physical_axes:]) for i in range(network.L))
    left = tuple(accumulate(dimensions, grow, initial=1))
    right = tuple(accumulate(reversed(dimensions), grow, initial=1))
    bonds = tuple(map(min, left, reversed(right)))
    current = tuple(network.bond_sizes())
    if current == bonds[1:-1]:
        return network, False
    if any(old > new for old, new in zip(current, bonds[1:-1])):
        # Exact QR sweeps remove redundant end ranks. A lower physical bond
        # cap must already have been enforced by the caller's FIT or replay.
        network.left_canonicalize_()
        network.right_canonicalize_()
        if any(old > new for old, new in zip(network.bond_sizes(), bonds[1:-1])):
            raise ValueError("The network exceeds its fixed bond cap.")
        network.permute_arrays(order)
    for i in range(network.L):
        core = network[i]
        virtual = bonds[max(1, i):min(network.L, i + 2)]
        shape = (*virtual, *core.shape[-physical_axes:])
        padding = tuple((0, size - old) for size, old in zip(shape, core.shape))
        if any(width for _, width in padding):
            core.modify(data=ar.do("pad", core.data, padding), left_inds=None)
    return network, True


def _rename_colliding_bonds(network, reserved):
    network.reindex_({ix: qtn.rand_uuid() for ix in network.inner_inds() if ix in reserved})


def _align_site_indices(network, site_ind_id):
    """Align physical outputs without merging them with reference internals."""
    desired = {site_ind_id.format(i) for i in range(network.L)}
    # A caller's MPO physical legs become internal after vectorization, and
    # arbitrary reference bonds can also use the candidate's output names.
    # Rename those contracted legs before changing the open physical format.
    _rename_colliding_bonds(network, desired)
    network.site_ind_id = site_ind_id


def _align_site_tags(network, site_tag_id):
    if network.site_tag_id == site_tag_id:
        return
    reserved = {site_tag_id.format(i) for i in range(network.L)}
    # An auxiliary tag can become a second site tag after relabeling.
    # Remove collisions on the working copy before aligning the site tags.
    for site in range(network.L):
        site_tag = network.site_tag(site)
        tensor = network[site]
        tensor.modify(tags=tuple(tag for tag in tensor.tags if tag == site_tag or tag not in reserved))
    network.site_tag_id = site_tag_id


def _validate_target_normalization(value, density_mpo, target_name="target"):
    value = to_float(value)
    if not isfinite(value) or value <= 0:
        kind, quantity = ("density MPO", "trace") if density_mpo else ("MPS", "norm")
        raise ValueError(f"The {kind} {target_name} must have a finite, positive {quantity}.")
    return value


def _prepare_rdm_targets(targets, patches, dimensions, convert, *, bases, working_backend, coordinate_to_site=None):
    if coordinate_to_site is not None and isinstance(targets, Mapping):
        mapped = {_chain_support(patch, coordinate_to_site, "RDM patch"): values for patch, values in targets.items()}
        if len(mapped) != len(targets):
            raise ValueError("rdm_targets contains multiple entries for the same mapped patch.")
        targets = mapped
    if not isinstance(targets, Mapping) or set(targets) != set(patches):
        raise ValueError("rdm_targets must map each configured patch, in its declared site order, to one RDM.")
    groups = defaultdict(list)
    for patch, values in targets.items():
        backend = ar.infer_backend(values)
        if backend not in {"numpy", "jax", "torch", "cupy"}:
            raise TypeError("rdm_targets must contain dense NumPy, JAX, Torch, or CuPy arrays.")
        if "cupy" in {backend, working_backend} and backend not in {"numpy", working_backend}:
            raise TypeError("Supply CuPy patch targets with a CuPy state and use autodiff_backend for the solve.")
        dtype = np.dtype(ar.get_dtype_name(values))
        dims = tuple(dimensions[site] for site in patch)
        if values.shape != (prod(dims),) * 2 or dtype.kind not in "fc":
            raise ValueError(f"RDM for patch {patch} must be a finite floating-point matrix of the physical dimensions.")
        groups[backend, str(getattr(values, "device", None)), dtype, dims].append((patch, values))

    prepared = {}
    for (backend, _, dtype, dims), group in groups.items():
        tol = 64 * np.finfo(dtype).eps
        # Batch same-shape checks on the input device, with bounded temporary
        # storage and one compact host read of the flags per batch.
        batch_size = max(1, (1 << 18) // prod(dims)**2)
        for start in range(0, len(group), batch_size):
            batch_patches, arrays = zip(*group[start:start + batch_size])
            panel = ar.do("stack", arrays, axis=0)
            adjoint = ar.do("transpose", panel.conj(), (0, 2, 1))
            finite = ar.do("all", ar.do("isfinite", panel).reshape(len(arrays), -1), axis=1)
            hermitian = ar.do("all", (abs(panel - adjoint) <= tol * (1 + abs(adjoint)))
                              .reshape(len(arrays), -1), axis=1)
            trace = ar.do("sum", ar.do("diagonal", panel, axis1=1, axis2=2), axis=1)
            unit_trace = abs(trace - 1) <= tol
            flags = ar.do("stack", (finite, hermitian & unit_trace), axis=1).tolist()
            for patch, (is_finite, is_normalized) in zip(batch_patches, flags):
                if not is_finite:
                    raise ValueError(f"RDM for patch {patch} must be a finite floating-point matrix of the physical dimensions.")
                if not is_normalized:
                    raise ValueError(f"RDM for patch {patch} must be Hermitian and have trace one.")
            if backend not in {"numpy", working_backend}:
                panel = ar.to_numpy(panel)
            panel = convert(panel)
            if bases:
                panel = _rdm_coordinates(panel, dims, tuple(bases[site] for site in batch_patches[0]))
            prepared.update((patch, panel[i]) for i, patch in enumerate(batch_patches))
    return tuple(prepared[patch] for patch in patches)


class _DmtFit:
    """Fit a pure MPS or a Hermitian, trace-one density MPO at bounded rank.

    An evolution MPO ``W`` gives a layered target ``W @ psi`` for an MPS or
    ``W @ rho @ W†`` for a density MPO. The corresponding global losses are
    pure-state infidelity and squared Hilbert–Schmidt error after trace
    normalization. The density MPO uses real Hermitian coordinates. Its
    compression can yield negative eigenvalues. Both objectives also use
    mean squared Frobenius error of the patch densities and squared errors of
    full-chain MPO expectations. Use ``(mpo, weight)`` in ``observables`` to
    match the post-step expectation or ``(mpo, weight, reference)`` to match
    a fixed value. MPOs may be Quimb operators or Pepsy ``FirstDegreeMPO`` objects.
    ``patches=None`` selects sliding windows of width ``patch_size``
    (up to the chain length). Explicit patches contain distinct, zero-based
    MPS site indices and may be nonconsecutive. A ``OneDMap`` supplied as
    ``mapper`` also allows lattice coordinates for patches and gate supports.
    Build the state and any MPO in that mapper's chain order.

    By default an independent global MPS reference is compressed directly to
    initialize the candidate. Other state targets use ordinary FIT. With
    local targets alone, the input state seeds the fit. ``initial_guess='fit'``
    selects ordinary FIT when a state target is available. ``fit_init_strategy``
    chooses ``'guess-zipup'`` or ``'guess-src'`` before the ``fit_sweeps``
    two-site passes. An explicit strategy selects the FIT initializer.
    For a density MPO, ``initial_guess='dmt'`` uses protected SVD compression
    on the configured patches. ``dmt_seed_options`` configures that sweep.
    Autodiff refines the tensors at fixed ranks against the cached targets. Weighted fits default
    to SciPy trust-NCG with up to 100 iterations. L-BFGS fits default to 500
    steps and ``complex128`` working precision. Use ``dtype=None`` to infer
    precision from the inputs, or set ``dtype='complex64'`` explicitly. First-stage solvers receive
    ``ftol=1e-12`` and ``gtol=1e-9`` by default. ``n_steps=0`` evaluates the
    initial candidate.
    NumPy inputs use JAX for optimization and return NumPy arrays. Native
    JAX and Torch inputs retain their backend. CuPy inputs prepare targets
    and the seed on their CUDA device, use Torch or JAX for autodiff via
    DLPack, and return CuPy tensors on the same device. Set
    ``autodiff_backend`` to select the CuPy solver backend explicitly.

    ``solver='dmrg'`` alternates one-site sweeps for the weighted RDM, global,
    and observable losses on an MPS or density MPO. ``n_steps`` counts directional sweeps.

    Set ``local_slack=0`` to fit densities first and then refine the global
    score with the fitted patch error as an upper bound. Positive slack
    permits a fractional increase. ``refine_patch_size`` or ``refine_patches``
    selects a second set of RDMs as the refinement objective. ``refine_steps=0``
    runs the RDM fit alone. ``refine_solver='auto'`` uses NLopt MMA for
    RDM-first refinement when installed, with SciPy ``trust-constr`` as
    the fallback. Select NLopt CCSAQ with ``refine_solver='ccsaq'`` or
    derivative-free NLopt COBYLA with ``refine_solver='cobyla'``. Restart
    CCSAQ from MMA's best feasible result with ``refine_solver='mma-ccsaq'``.
    Select matrix-free curvature for pure MPS global infidelity with
    ``refine_solver='gauss-newton'``. ``refine_objective='fidelity'`` uses
    normalized global infidelity in the second stage, including on a density MPO.
    ``refine_solver_options`` accepts ``maxtime`` in seconds and ``inner_gradients``
    for the NLopt solve.
    ``initial_guess='previous'`` starts from the input
    state, and ``lattice`` selects connected shapes in its site order.
    ``warmup_sweeps`` adds fixed-rank one-site RDM passes before autodiff.
    Dense full-chain MPS readouts share partial left and right contractions
    across the candidate's patch RDMs. Set ``reuse_rdm_environments=False``
    to contract those matrices independently.
    The default ``rdm_loss='auto'`` uses scalar patch contractions with
    tensor-network targets and ``warmup_sweeps=0``. The soft Frobenius loss
    uses two copies of each state. Patches with an error bound use sliced,
    normalized residuals.
    Use ``rdm_loss='dense'`` for matrix readouts or ``rdm_loss='scalar'``
    to require tensor-network patch losses.
    ``global_weight`` scales global agreement; zero omits its contractions
    and diagnostics. ``run(..., global_target=...)`` accepts a separate
    reference without changing supplied RDMs or evolution-MPO local targets.
    ``fixed_bond_layout=True`` uses the physical Hilbert-space bound at each
    cut, capped by ``max_bond``, and zero-pads smaller candidate ranks. It
    also stabilizes internally capped references at their replay cap. MPS
    fits default to the chain midpoint, or the midpoint of a gate window.
    Reusing the fitter lets compatible objectives share compiled layouts.

    ``density_tolerance`` sets an absolute mean squared patch error bound.
    Set ``density_tolerance_mode='per_patch'`` to apply the bound to each
    protected patch independently.
    Each ``expectation_constraints`` entry is ``(mpo, reference, tolerance)``.
    ``None`` uses the current post-MPO expectation as the reference. A fixed
    reference can enforce the energy of the initial state. The constrained
    search raises if it cannot produce a feasible candidate. A feasible
    candidate seeds refinement of any active global and observable terms.
    """

    # Small-system benchmarks can substitute an exact readout while sharing
    # both objectives, normalization, solver dispatch, and layout caching.
    _read_mps_densities = staticmethod(_norm_and_densities)
    _scalar_patch_targets = False
    _center_on_last_gate = True
    _center_density_mpo = False
    _normalize_input = False

    def _prepare_state(self, state, convert):
        if not self._normalize_input:
            return _prepare(state, convert)

        from ._normalization import normalize_dmt_input

        # A lower-precision fit can only represent extreme inputs after rescaling.
        prepared = normalize_dmt_input(state)
        prepared.apply_to_arrays(convert)
        return prepared

    def _prepare_evolution_mpo(self, mpo, convert):
        if not self._normalize_input:
            return _prepare(mpo, convert)

        from ._normalization import rescale_dmt_evolution

        # An evolution MPO can be nonunitary or traceless. Its positive
        # overall scale cancels when the fit reads the evolved state.
        prepared = rescale_dmt_evolution(mpo, self._fit_dtype())
        prepared.apply_to_arrays(convert)
        return prepared

    def __init__(
        self, max_bond, *, patches=None, patch_size=3, density_weight=1.0,
        observables=(), fit_sweeps=2, n_steps=None, solver="scipy",
        solver_options=None, contraction_opt=None, local_slack=None,
        density_tolerance=None, expectation_constraints=(), density_tolerance_mode="mean",
        initial_guess=None, lattice=None, refine_patch_size=None, refine_patches=None, refine_steps=None,
        refine_solver="auto", refine_objective="auto", refine_solver_options=None,
        warmup_sweeps=0, global_weight=1.0, ftol=None, gtol=None, mapper=None, autodiff_backend=None,
        fit_init_strategy=None, fit_init_seed=0, reuse_rdm_environments=True, rdm_loss="auto", dtype="auto",
        fixed_bond_layout=False, dmt_seed_options=None, layout_cache_size=4, budget_path_trials=256,
        budget_path_optlib=None, record_iteration_terms=False,
    ):
        if rdm_loss not in ("auto", "dense", "scalar"):
            raise ValueError("rdm_loss must be 'auto', 'dense', or 'scalar'.")
        self.rdm_loss = rdm_loss
        self.record_iteration_terms = bool(record_iteration_terms)
        if dtype is not None and dtype != "auto":
            dtype = np.dtype(dtype).name
            if dtype not in ("complex64", "complex128"):
                raise ValueError("dtype must be 'auto', None, 'complex64', or 'complex128'.")
        self.dtype = dtype
        self.max_bond = normalize_integer(max_bond, name="max_bond")
        self.fixed_bond_layout = bool(fixed_bond_layout)
        self._fixed_replay_layout = self.fixed_bond_layout
        self.patch_size = normalize_integer(patch_size, name="patch_size")
        self.fit_sweeps = normalize_integer(fit_sweeps, name="fit_sweeps")
        n_steps = None if n_steps is None else normalize_integer(n_steps, name="n_steps")
        self.warmup_sweeps = normalize_integer(warmup_sweeps, name="warmup_sweeps")
        if self.warmup_sweeps < 0:
            raise ValueError("warmup_sweeps must be nonnegative.")
        if min(self.max_bond, self.patch_size, self.fit_sweeps) < 1 or (n_steps is not None and n_steps < 0):
            raise ValueError("max_bond, patch_size and fit_sweeps must be positive and n_steps nonnegative.")
        self.mapper = mapper
        self._coordinate_to_site = None
        if mapper is not None:
            from ...tensors import OneDMap

            if not isinstance(mapper, OneDMap):
                raise TypeError("mapper must be a OneDMap.")
            _, self._coordinate_to_site = mapper.build()
        self.patches = None if patches is None else tuple(
            _chain_support(patch, self._coordinate_to_site, "patch") for patch in patches
        )
        self.density_weight = _nonnegative(density_weight, "density_weight")
        self.global_weight = _nonnegative(global_weight, "global_weight")
        self.reuse_rdm_environments = bool(reuse_rdm_environments)
        self.local_slack = None if local_slack is None else _nonnegative(local_slack, "local_slack")
        if self.local_slack is not None and (not self.density_weight or self.patches == ()):
            raise ValueError("local_slack requires an active patch density loss.")
        if initial_guess not in {None, "fit", "previous", "dmt"}:
            raise ValueError("initial_guess must be None, 'fit', 'previous', or 'dmt'.")
        if dmt_seed_options is not None and (initial_guess != "dmt" or not isinstance(dmt_seed_options, Mapping)):
            raise ValueError("dmt_seed_options requires a mapping and initial_guess='dmt'.")
        self.dmt_seed_options = dict(dmt_seed_options or {})
        if fit_init_strategy is not None:
            fit_init_strategy = str(fit_init_strategy).strip().lower().replace("_", "-")
            if fit_init_strategy not in {"guess-zipup", "guess-src"}:
                raise ValueError("fit_init_strategy must be 'guess-zipup' or 'guess-src'.")
            if initial_guess in {"previous", "dmt"}:
                raise ValueError("fit_init_strategy requires the FIT initializer.")
            initial_guess = "fit"
        self.fit_init_strategy = fit_init_strategy or "guess-zipup"
        self.fit_init_seed = normalize_integer(fit_init_seed, name="fit_init_seed")
        if self.fit_init_seed < 0:
            raise ValueError("fit_init_seed must be nonnegative.")
        if self.local_slack is None and any(value is not None for value in (
            refine_patch_size, refine_patches, refine_steps,
        )):
            raise ValueError("Refinement options require local_slack.")
        if refine_patch_size is not None and refine_patches is not None:
            raise ValueError("Choose either refine_patch_size or refine_patches.")
        self.initial_guess = initial_guess
        self.lattice = _lattice_in_chain_order(lattice, self._coordinate_to_site)
        self.refine_patch_size = (None if refine_patch_size is None else
                                  normalize_integer(refine_patch_size, name="refine_patch_size"))
        self.refine_patches = None if refine_patches is None else tuple(
            _chain_support(patch, self._coordinate_to_site, "refine_patch") for patch in refine_patches
        )
        self.refine_steps = None if refine_steps is None else normalize_integer(refine_steps, name="refine_steps")
        if refine_solver not in ("auto", *_NLOPT_REFINERS, "trust-constr", "gauss-newton"):
            raise ValueError(
                "refine_solver must be 'auto', 'mma', 'ccsaq', 'cobyla', 'mma-ccsaq', 'trust-constr', or 'gauss-newton'."
            )
        self.refine_solver = refine_solver
        if refine_solver_options is not None and not isinstance(refine_solver_options, Mapping):
            raise TypeError("refine_solver_options must be a mapping or None.")
        self.refine_solver_options = {} if refine_solver_options is None else dict(refine_solver_options)
        if refine_objective not in ("auto", "fidelity"):
            raise ValueError("refine_objective must be 'auto' or 'fidelity'.")
        if refine_objective == "fidelity" and (
            self.local_slack is None or refine_patch_size is not None or refine_patches is not None
            or not self.global_weight
        ):
            raise ValueError("Fidelity refinement requires local_slack, a positive global_weight, "
                             "and no refinement patches.")
        self.refine_objective = refine_objective
        if (self.refine_patch_size is not None and self.refine_patch_size < 1) or self.refine_patches == ():
            raise ValueError("Refinement requires a positive patch size or a nonempty patch list.")
        if self.refine_steps is not None and self.refine_steps < 0:
            raise ValueError("refine_steps must be nonnegative.")
        self.observables = tuple(_observable_terms(observables))
        self.density_tolerance = (None if density_tolerance is None else
                                  _nonnegative(density_tolerance, "density_tolerance"))
        if density_tolerance_mode not in ("mean", "per_patch"):
            raise ValueError("density_tolerance_mode must be 'mean' or 'per_patch'.")
        if density_tolerance_mode == "per_patch" and self.density_tolerance is None:
            raise ValueError("Per-patch constraints require density_tolerance.")
        self.density_tolerance_mode = density_tolerance_mode
        self.expectation_constraints = tuple(
            (op, None if reference is None else complex(reference), _nonnegative(tolerance, "expectation tolerance"))
            for op, reference, tolerance in expectation_constraints
        )
        if self.local_slack is not None and (self.density_tolerance is not None or self.expectation_constraints):
            raise ValueError("Choose either local_slack or explicit constraints for a fit.")
        if self.density_tolerance == 0 or (self.density_tolerance is not None and self.patches == ()):
            raise ValueError("density_tolerance requires a positive bound and active patches.")
        if any(tol <= 0 or (ref is not None and not (isfinite(ref.real) and isfinite(ref.imag)))
               for _, ref, tol in self.expectation_constraints):
            raise ValueError("Expectation constraints require positive tolerances and finite references.")
        self.solver = solver
        if autodiff_backend not in {None, "jax", "torch"}:
            raise ValueError("autodiff_backend must be None, 'jax', or 'torch'.")
        self.autodiff_backend = autodiff_backend
        self.solver_options = _with_fit_tolerances(solver_options, ftol=ftol, gtol=gtol)
        if gtol is not None and isinstance(solver, str) and solver.strip().lower() == "torch-lbfgs":
            self.solver_options.pop("tolerance_grad", None)
        # The local-first initializer determines the bound for constrained refinement.
        default_method = not any(self.solver_options.get(key) for key in ("method", "algorithm", "optimizer"))
        if self.local_slack is None and default_method and isinstance(solver, str) and solver.strip().lower() == "scipy":
            self.solver_options["method"] = "trust-ncg"
            self.solver_options.setdefault("initial_trust_radius", 0.01)
        if n_steps is None:
            n_steps = 500 if _uses_lbfgs(solver, self.solver_options) else 100
        self.n_steps = n_steps
        optlib = "optuna" if isinstance(contraction_opt, str) and contraction_opt == "optuna" else "cmaes"
        if contraction_opt is None or isinstance(contraction_opt, str) and contraction_opt in {"cmaes", "optuna"}:
            cache_root = Path(environ.get("XDG_CACHE_HOME") or Path.home() / ".cache").expanduser()
            # Keep full-budget paths in a cache separate from the earlier rate-limited search.
            cache_profile = "parallel-256" if optlib == "cmaes" else "optuna-parallel-256"
            contraction_opt = build_optimizer(
                directory=str(cache_root / "pepsy" / "cotengra" / "density-fit" / cache_profile),
                optlib=optlib,
                parallel=True,
                max_repeats=256,
                max_time=None,
            )
        elif isinstance(contraction_opt, str) and contraction_opt == "auto-hq":
            contraction_opt = ctg.AutoHQOptimizer(max_time=None)
        self.contraction_opt = contraction_opt
        self.layout_cache_size = normalize_integer(layout_cache_size, name="layout_cache_size")
        if self.layout_cache_size < 1:
            raise ValueError("layout_cache_size must be positive.")
        self.budget_path_trials = normalize_integer(budget_path_trials, name="budget_path_trials")
        if self.budget_path_trials < 0:
            raise ValueError("budget_path_trials must be nonnegative.")
        if budget_path_optlib not in {None, "cmaes", "optuna"}:
            raise ValueError("budget_path_optlib must be 'cmaes' or 'optuna'.")
        self.budget_path_optlib = optlib if budget_path_optlib is None else budget_path_optlib
        # Keep JIT functions alive for the layouts revisited during replay.
        self._target_layouts = OrderedDict()
        self._loss_layouts = OrderedDict()
        self._gate_budget_plans = OrderedDict()
        self._gate_overlap_paths = OrderedDict()
        self._gate_window_layout = None

    def _fit_dtype(self):
        if self.dtype == "auto":
            return "complex128" if _uses_lbfgs(self.solver, self.solver_options) else None
        return self.dtype

    def _expectation_inputs(self):
        observables = tuple(term for term in _observable_terms(self.observables)
                            if term[1] or self.record_iteration_terms)
        constraints = self.expectation_constraints
        operators = tuple(
            op.to_mpo() if isinstance(op, FirstDegreeMPO) else op
            for op in (*(term[0] for term in observables), *(op for op, _, _ in constraints))
        )
        references = (tuple(term[2] if len(term) == 3 else None for term in observables)
                      + tuple(reference for _, reference, _ in constraints))
        return observables, operators, references

    def _gate_fit_dtype(self, state, operators):
        arrays = (tensor.data for network in (state, *operators) for tensor in network)
        return _working_dtype(arrays, self._fit_dtype(), complex_required=True).name

    def _supports_scalar_gate_targets(self, density_mpo):
        return self._scalar_patch_targets or (density_mpo and self.rdm_loss == "scalar")

    def _use_scalar_rdms(self, tensor_target, *, supplied_rdms=False):
        # Warm-up sweeps and supplied RDMs use the dense matrix interface.
        eligible = not (self.warmup_sweeps or supplied_rdms)
        if self.rdm_loss == "scalar":
            if not eligible:
                raise ValueError("rdm_loss='scalar' requires warmup_sweeps=0 and tensor-network targets.")
            if not tensor_target:
                raise ValueError("rdm_loss='scalar' requires an evolution MPO or a shared MPS reference.")
        return self.rdm_loss != "dense" and eligible and tensor_target

    def tdvp_step(self, state, hamiltonian, dt, *, derivative="contraction",
                  cg_rtol=None, cg_maxiter=100, return_info=False):
        """Advance a normalized open MPS by one joint RDM-weighted TDVP step.

        Supply a Hermitian Hamiltonian MPO, including a compiled Pepsy
        ``FirstDegreeMPO``. The input ranks set the fixed-rank manifold and
        must fit within ``max_bond`` and have full Schmidt rank on each bond.
        The step uses explicit midpoint with rank retraction. It returns
        a normalized MPS centered at the last site, or at the midpoint with
        ``fixed_bond_layout=True``, and preserves the input networks.

        With active patches, each stage starts from ordinary TDVP and corrects
        all site velocities in one conjugate-gradient solve. ``global_weight``
        scores the ket-velocity error and ``density_weight`` scores the mean
        squared patch RDM rate error. A positive density weight requires any
        lattice-selected patch size to yield connected patches.
        The default derivative uses explicit mixed-layer contractions.
        Set ``derivative="autodiff"`` to apply the same patch Jacobian and its
        real transpose with JAX or Torch. ``cg_rtol`` and ``cg_maxiter`` control
        the joint correction. With ``return_info=True``, return the state and
        both stages' residual diagnostics.
        """
        from ...fitting._density_tdvp import _midpoint_step

        if derivative not in {"contraction", "autodiff"}:
            raise ValueError("TDVP derivative must be 'contraction' or 'autodiff'.")
        dt = float(dt)
        cg_maxiter = normalize_integer(cg_maxiter, name="cg_maxiter")
        if not isfinite(dt) or cg_maxiter < 1:
            raise ValueError("TDVP requires finite dt and positive cg_maxiter.")
        if (self.observables or self.expectation_constraints or
                self.local_slack is not None or self.density_tolerance is not None):
            raise ValueError("TDVP uses weighted ket and patch rates only; use run for fit constraints.")
        _validate_network(state, qtn.MatrixProductState)
        if any(state.bond_size(i, i + 1) > self.max_bond for i in range(state.L - 1)):
            raise ValueError("TDVP input bonds must fit within max_bond.")
        if self._coordinate_to_site is not None and state.L != len(self._coordinate_to_site):
            raise ValueError("The mapper and state must have the same number of sites.")
        if self.lattice is not None and state.L != len(self.lattice.sites):
            raise ValueError("The lattice and state must have the same number of sites.")
        if isinstance(hamiltonian, FirstDegreeMPO):
            hamiltonian = hamiltonian.to_mpo()
        _validate_network(hamiltonian, qtn.MatrixProductOperator,
                          tuple(state.phys_dim(i) for i in range(state.L)))

        patches = _patch_supports(state.L, self.patch_size, self.patches, self.lattice)
        if self.density_weight and self.lattice is not None and self.patches is None and not patches:
            raise ValueError("The lattice has no connected density patches of the requested size.")
        patches = patches if self.density_weight else ()
        if not (self.global_weight or patches):
            raise ValueError("TDVP requires a positive ket weight or an active patch loss.")
        autodiff = derivative == "autodiff" and bool(patches)
        backend = ar.infer_backend(state.tensors[0].data)
        if autodiff and backend != "cupy" and self.autodiff_backend not in {
            None, "jax" if backend == "numpy" else backend,
        }:
            raise ValueError("Use an MPS on the requested autodiff backend, or a CuPy MPS.")

        context, convert = _working_arrays(
            state, (state, hamiltonian), complex_required=True, preserve_numpy=not autodiff,
        )
        _ensure_dense_backend_dispatch(backend)
        restore = None
        with ExitStack() as stack:
            stack.enter_context(context)
            state = self._prepare_state(state, convert)
            hamiltonian = _prepare(hamiltonian, convert, normalize=False)
            _align_site_tags(hamiltonian, state.site_tag_id)
            # MPO application reuses the state's physical names for its outputs.
            _rename_colliding_bonds(hamiltonian, set(state.outer_inds()))
            dtype = ar.get_dtype_name(state.tensors[0].data)
            if autodiff and backend == "cupy":
                context, to_solver, restore = _cupy_autodiff(self.autodiff_backend or "torch", dtype)
                stack.enter_context(context)
                state.apply_to_arrays(to_solver)
                hamiltonian.apply_to_arrays(to_solver)
            if cg_rtol is None:
                cg_rtol = max(1e-8, 64 * np.finfo(dtype).eps)
            cg_rtol = _nonnegative(cg_rtol, "cg_rtol")
            if not 0 < cg_rtol < 1:
                raise ValueError("TDVP cg_rtol must be between zero and one.")
            result, info = _midpoint_step(
                state, hamiltonian, patches, dt, derivative=derivative,
                global_weight=self.global_weight, density_weight=self.density_weight,
                optimize=self.contraction_opt, convert=convert, cg_rtol=cg_rtol,
                cg_maxiter=cg_maxiter, return_info=return_info,
            )
            if self.fixed_bond_layout:
                # Padding would change the TDVP manifold by introducing null Schmidt values.
                result.canonicalize_(result.L // 2, cur_orthog=result.L - 1)
                result.permute_arrays("lrp")
            if restore is not None:
                result.apply_to_arrays(restore)
        if autodiff and backend == "numpy":
            result.apply_to_arrays(ar.to_numpy)
        return (result, info) if return_info else result

    def fit_step(self, state, mpo=None, *, gates=None, reference_max_bond=None, adjoint=False,
            return_info=False, rdm_targets=None, global_target=None, gate_window=None,
            reference_rdms=None, reference_mode=None, reference_check_max_bond=None,
            gate_mode=None, gate_batching="auto", gate_batch_size=None, min_local_fidelity=None,
            gate_batch_max_log10_flops=None, gate_batch_max_peak_bytes=None, gate_batch_max_log2_peak_bytes=None,
            gate_batch_cost_scope="fit",
            max_batch_infidelity=None, gate_order=None, center_site=None, mps_cumulative_fidelity=None,
            mps_min_local_fidelity=0.9999, mps_min_cumulative_fidelity=0.9995, overlap_contraction=None):
        """Fit a post-step state or externally computed RDMs.

        Supply an evolution MPO or a sequence of numerical unitary qubit
        gates ``(array, sites)``. The default ``gate_batching="auto"``
        selects adaptive batching for an ordinary gate list. Each accepted
        batch uses its capped replay for both overlap and patch targets.
        ``min_local_fidelity``,
        ``max_batch_infidelity``, and ``gate_order`` configure
        :meth:`run_adaptive`. Its diagnostics are in ``info["batches"]``.

        ``gate_mode="gate-exact"`` uses consecutive batches of at most
        ``gate_batch_size`` gates (eight by default). Each batch reads patch
        RDMs from backward light cones and contracts its full gate layer for
        the global overlap and automatic MPO expectations. The fitted state
        becomes the input to the next batch. ``gate_mode="gate-compressed"``
        selects the default fidelity-based replay policy.

        On a fixed-layout MPS, set ``gate_batch_max_log10_flops`` or
        ``gate_batch_max_log2_peak_bytes`` to size exact gate batches by the
        planned target contractions and one forward global evaluation.
        Use ``gate_batch_cost_scope="gates"`` to budget only the layered
        overlap and candidate norm while retaining the full fitting objective.
        An explicit ``gate_batch_size`` also caps the number of gates.

        Start optional fidelity-gated replay with ``mps_cumulative_fidelity=1.`` and
        carry the returned value across steps. A supplied evolution MPO uses
        an SRC guess and three one-site DMRG sweeps at ``max_bond``. Accept
        that state when its normalized overlap with the layered MPO target
        meets the local fidelity threshold and the accumulated product
        stays above the cumulative threshold. A rejected trial falls back
        to the DMT fit from the original input and returns ``None`` for the
        cumulative value. Batched gate lists use the same thresholds.
        Density MPO fidelity is the squared normalized Hilbert–Schmidt overlap.

        Set ``gate_batching="whole"`` to fit once after the gate list.
        For an exact whole-batch fit, pass the plan's ``overlap_contraction``
        to reuse its global overlap path when the ordered layouts match.
        ``reference_rdms=False`` uses exact circuit patch targets.
        On the compressed path, exact patch targets, external targets, fixed
        windows, and larger-cap checks select whole-block fitting by default.
        Supplying ``rdm_targets`` also selects a whole-block exact fit.
        ``reference_max_bond`` builds a compressed global state reference from
        the supplied evolution and is an alternative to ``global_target``.
        Gate reference replay defaults to one-site DMRG with ``"guess-src"``.

        A whole-block gate fit uses one shared state reference by default
        when it builds its own targets. ``reference_rdms=True`` explicitly
        selects that reference, capped at four times ``max_bond`` by default.
        ``reference_mode`` can select
        ``"dmrg"`` or ``"direct"`` for a gate reference. With
        ``return_info=True``, the shared reference path includes replay
        compression fidelities in ``info["reference_replay"]``.
        Set ``reference_check_max_bond`` above the replay cap to build a
        comparison with the same gates and report their overlap and
        patch errors in ``info["reference_accuracy"]``. The comparison
        measures sensitivity to the cap using the same incoming state.

        ``rdm_targets`` maps the configured short and refinement patches to
        normalized density matrices in each patch's declared site order.
        Targets are fixed data, independent of the input candidate. An optional
        ``global_target`` supplies the MPS or density MPO used for global
        agreement. With an evolution MPO, local targets still come from its
        uncompressed action. Without a global target or evolution MPO,
        externally supplied RDMs select a local-only fit.

        Set ``gate_window="touching"`` to optimize only the chain interval
        spanning a gate batch and use patches that intersect that interval.
        ``gate_window="all"`` uses the same frozen exterior and retains all
        configured patches. This RDM-only mode uses the gradient solver
        with fixed window ranks and cached exterior contractions.

        With a selected center, the state starts and ends each joint solve
        in mixed canonical form.
        ``center_site`` selects its zero-based chain site. ``DmtOptimizer``
        and fixed layouts default to the midpoint of the chain or active
        gate window. With variable bonds, ``DensityFit`` defaults to the
        rightmost site of the last gate in a batch or the chain midpoint
        for MPO and state-only fits. Diagnostics report ``info["center_site"]``.
        """
        if gate_batching not in ("auto", "whole", "adaptive"):
            raise ValueError("gate_batching must be 'auto', 'whole', or 'adaptive'.")
        if gates is not None and mpo is not None:
            raise ValueError("Supply either gates or mpo for the evolution step.")
        if gate_mode not in (None, "gate-exact", "gate-compressed"):
            raise ValueError("gate_mode must be 'gate-exact' or 'gate-compressed'.")
        if gate_mode is not None and gates is None:
            raise ValueError("gate_mode requires gates.")
        density_mpo = isinstance(state, qtn.MatrixProductOperator)
        protected_seed = self.initial_guess == "dmt"
        if protected_seed and (not density_mpo or gate_window is not None):
            raise ValueError("initial_guess='dmt' requires a full-chain density MPO fit.")
        exact_gates = gate_mode == "gate-exact"
        if overlap_contraction is not None and not (exact_gates and gate_batching == "whole" and gate_window is None):
            raise ValueError("overlap_contraction requires a full-chain gate-exact whole-batch fit.")
        batch_exact = exact_gates and gate_batching == "auto" and rdm_targets is None and gate_window is None
        if gate_batch_cost_scope not in {"gates", "fit"}:
            raise ValueError("gate_batch_cost_scope must be 'gates' or 'fit'.")
        limits = None
        if (gate_batch_max_log10_flops is not None or gate_batch_max_peak_bytes is not None
                or gate_batch_max_log2_peak_bytes is not None):
            if not batch_exact or not self.fixed_bond_layout:
                raise ValueError("A gate contraction budget requires a fixed-layout MPS or MPO with automatic "
                                 "gate-exact batching and automatic targets.")
            if gate_batch_max_log10_flops is not None:
                gate_batch_max_log10_flops = _nonnegative(gate_batch_max_log10_flops, "gate_batch_max_log10_flops")
            limits = gate_batch_max_log10_flops, _gate_peak_limit(gate_batch_max_peak_bytes,
                                                                gate_batch_max_log2_peak_bytes)
        if gate_batch_size is not None:
            if not batch_exact:
                raise ValueError("gate_batch_size requires gate_mode='gate-exact', gate_batching='auto', "
                                 "and automatic RDM targets.")
            gate_batch_size = normalize_integer(gate_batch_size, name="gate_batch_size")
            if gate_batch_size < 1:
                raise ValueError("gate_batch_size must be positive.")
        if exact_gates:
            if gate_batching == "adaptive":
                raise ValueError("gate-exact uses gate_batching='auto' for sized batches or 'whole' for one fit.")
            if reference_rdms or any(value is not None for value in (
                reference_max_bond, reference_mode, reference_check_max_bond, global_target,
                None if density_mpo else gate_window,
            )):
                raise ValueError("gate-exact builds its own layered target and cannot use compressed references, "
                                 "global_target, or MPS gate windows.")
            reference_rdms = False
        mps_cumulative_fidelity, mps_min_local_fidelity, mps_min_cumulative_fidelity = _mps_replay_thresholds(
            mps_cumulative_fidelity, mps_min_local_fidelity, mps_min_cumulative_fidelity,
        )
        separate_targets = any(value is not None for value in (rdm_targets, global_target, gate_window))
        exact_gate_rdms = reference_rdms is not None and not reference_rdms
        adaptive_eligible = gates is not None and not (
            separate_targets or exact_gate_rdms or reference_check_max_bond is not None
        )
        if gate_batching == "auto":
            gate_batching = "adaptive" if adaptive_eligible else "whole"
        adaptive_options = {
            name: value for name, value in (
                ("min_local_fidelity", min_local_fidelity),
                ("max_batch_infidelity", max_batch_infidelity),
                ("gate_order", gate_order),
            ) if value is not None
        }
        if gate_batching == "adaptive":
            if gates is None:
                raise ValueError("Adaptive gate batching requires gates.")
            if not adaptive_eligible:
                raise ValueError("Adaptive gate batching builds full-chain batch targets. "
                                 "Use whole-block batching with reference_rdms=False, rdm_targets, "
                                 "global_target, gate_window, or reference_check_max_bond.")
            if reference_mode is not None:
                adaptive_options["reference_mode"] = reference_mode
            return self.run_adaptive(
                state, gates, reference_max_bond=reference_max_bond, adjoint=adjoint,
                return_info=return_info, center_site=center_site, mps_cumulative_fidelity=mps_cumulative_fidelity,
                mps_min_local_fidelity=mps_min_local_fidelity,
                mps_min_cumulative_fidelity=mps_min_cumulative_fidelity, **adaptive_options,
            )
        if mps_cumulative_fidelity is not None and not batch_exact and (
            mpo is None or separate_targets
        ):
            raise ValueError("MPS replay requires batched gates or an evolution MPO with its own targets.")
        if adaptive_options:
            raise ValueError("min_local_fidelity, max_batch_infidelity, and gate_order "
                             "require gate_batching='adaptive'.")
        if batch_exact:
            return self._run_exact_gate_batches(
                state, gates, gate_batch_size if limits is not None else gate_batch_size or 8,
                adjoint=adjoint, center_site=center_site, return_info=return_info, limits=limits,
                cost_scope=gate_batch_cost_scope,
                cumulative=mps_cumulative_fidelity, local_floor=mps_min_local_fidelity,
                cumulative_floor=mps_min_cumulative_fidelity,
            )
        if gate_window not in (None, "touching", "all"):
            raise ValueError("gate_window must be None, 'touching', or 'all'.")
        if gate_window is not None and gates is None:
            raise ValueError("gate_window requires a nonempty gate batch.")
        if reference_rdms is None:
            reference_rdms = gates is not None and not separate_targets
        if reference_rdms:
            if gates is None or rdm_targets is not None or gate_window is not None:
                raise ValueError("reference_rdms requires gates and supplies the full-chain RDM targets.")
            if reference_max_bond is None:
                reference_max_bond = 4 * self.max_bond
        if reference_mode is not None and (
            reference_mode not in ("dmrg", "direct") or gates is None or reference_max_bond is None
        ):
            raise ValueError("reference_mode must be 'dmrg' or 'direct' and requires a gate reference.")
        if reference_max_bond is not None:
            reference_max_bond = normalize_integer(reference_max_bond, name="reference_max_bond")
            if reference_max_bond < 1 or global_target is not None or (gates is None and mpo is None):
                raise ValueError("reference_max_bond must be positive, requires gates or mpo, and replaces global_target.")
        if reference_check_max_bond is not None:
            reference_check_max_bond = normalize_integer(reference_check_max_bond, name="reference_check_max_bond")
            if not reference_rdms or not return_info or reference_check_max_bond <= reference_max_bond:
                raise ValueError("reference_check_max_bond must exceed the reference cap and requires "
                                 "reference_rdms=True and return_info=True.")
        _validate_network(state, qtn.MatrixProductOperator if density_mpo else qtn.MatrixProductState)
        if mps_cumulative_fidelity is not None and (self.density_tolerance is not None or self.expectation_constraints):
            raise ValueError("Fidelity-gated replay requires a fit without explicit hard bounds.")
        center_site = _validate_center_site(center_site, state.L)
        input_backend = ar.infer_backend(state.tensors[0].data)
        solver = self.solver
        if self.record_iteration_terms:
            solver_name, solver_method = _resolve_solver(solver)
            method = next((self.solver_options[key] for key in ("algorithm", "optimizer", "method")
                           if self.solver_options.get(key)), solver_method)
            if (input_backend != "jax" or solver_name != "scipy"
                    or str(method).lower().replace("_", "-") != "trust-krylov"
                    or any((self.local_slack is not None, self.density_tolerance is not None,
                            self.expectation_constraints, gate_window is not None))):
                raise ValueError("Iteration loss terms require an unconstrained JAX trust-krylov fit.")
        dmrg = isinstance(solver, str) and solver.strip().lower() == "dmrg"
        shared_reference = reference_rdms or (gates is None and global_target is not None)
        patch_plan = getattr(self, "_patch_plan", None)
        scalar_circuit = (gates is not None and gate_window is None and not reference_rdms
                          and self._supports_scalar_gate_targets(density_mpo))
        scalar_state = gates is None and (density_mpo or self._scalar_patch_targets)
        scalar_target = mpo is not None or shared_reference or scalar_circuit or scalar_state
        scalar_rdms = self._use_scalar_rdms(scalar_target, supplied_rdms=rdm_targets is not None)
        scalar_circuit = scalar_circuit and scalar_rdms
        dmrg_tolerances = None
        if dmrg:
            options = _with_fit_tolerances(self.solver_options)
            extra = options.keys() - {"ftol", "ftol_rel", "gtol", "xtol_rel"}
            if extra:
                raise ValueError("Unrecognized DMRG sweep options: " + ", ".join(sorted(extra)))
            dmrg_tolerances = (
                _nonnegative(options.get("ftol", options.get("ftol_rel")), "ftol"),
                _nonnegative(options.get("gtol", options.get("xtol_rel")), "gtol"),
            )
        autodiff_backend = self.autodiff_backend
        if input_backend != "cupy" and not dmrg and autodiff_backend not in {
            None, "jax" if input_backend == "numpy" else input_backend,
        }:
            raise ValueError("Use an input state on the requested autodiff backend, or a CuPy state.")
        if self._coordinate_to_site is not None and state.L != len(self._coordinate_to_site):
            raise ValueError("The mapper and state must have the same number of sites.")
        if density_mpo:
            dimensions = tuple(state.phys_dim(i, which="upper") for i in range(state.L))
            if dimensions != tuple(state.phys_dim(i, which="lower") for i in range(state.L)):
                raise ValueError("A density MPO requires equal ket and bra dimensions.")
        else:
            dimensions = tuple(state.phys_dim(i) for i in range(state.L))
        if gates is not None and any(d != 2 for d in dimensions):
            raise TypeError("Gate lists require a qubit MPS or density MPO input.")
        if global_target is not None:
            _validate_network(global_target, qtn.MatrixProductOperator if density_mpo else qtn.MatrixProductState,
                              dimensions)
        observables, operators, expectation_references = self._expectation_inputs()
        constraints = self.expectation_constraints
        if dmrg and (constraints or self.local_slack is not None or self.density_tolerance is not None):
            raise ValueError("solver='dmrg' supports weighted losses without hard constraints.")
        steps = () if mpo is None else (mpo.to_mpo() if isinstance(mpo, FirstDegreeMPO) else mpo,)
        operators = steps + operators
        for op in operators:
            _validate_network(op, qtn.MatrixProductOperator, dimensions)
        if self.lattice is not None and len(self.lattice.sites) != state.L:
            raise ValueError("The lattice and state must have the same number of sites.")
        patches = _patch_supports(state.L, self.patch_size, self.patches, self.lattice)
        if self.lattice is not None and self.patches is None and not patches:
            raise ValueError("The lattice has no connected density patches of the requested size.")
        refine_patches = ()
        if self.refine_patch_size is not None or self.refine_patches is not None:
            refine_patches = _patch_supports(state.L, self.refine_patch_size, self.refine_patches, self.lattice)
            if not refine_patches:
                raise ValueError("The lattice has no connected refinement patches of the requested size.")
        active_patches = patches if (self.density_weight or self.density_tolerance is not None
                                     or self.record_iteration_terms) else ()
        if gate_window is not None:
            if (dmrg or self.warmup_sweeps or self.initial_guess == "fit" or self.local_slack is not None
                    or self.density_tolerance is not None or constraints or observables
                    or reference_max_bond is not None or global_target is not None):
                raise ValueError("gate_window supports the ordinary gradient solver and a weighted RDM loss only.")
            if not active_patches:
                raise ValueError("gate_window requires an active patch density loss.")
        needs_patches = self.local_slack is not None or self.density_tolerance is not None or self.warmup_sweeps
        if needs_patches and not active_patches:
            raise ValueError("RDM-first fitting, a patch bound, and one-site warm-up require active density patches.")
        supplied_rdms = rdm_targets is not None
        has_reference = exact_gates or global_target is not None or reference_max_bond is not None
        # Leave the RDM data unset for the shared reference so _fit reads it
        # from the same state it uses for the global overlap.
        circuit_rdms = gates is not None and not reference_rdms
        explicit_local = supplied_rdms or circuit_rdms
        global_enabled = bool((self.global_weight or self.record_iteration_terms)
                              and (not explicit_local or steps or has_reference))
        if self.refine_objective == "fidelity" and not global_enabled:
            raise ValueError("Fidelity refinement requires a global target for the fit.")
        implicit_expectations = None in expectation_references
        if (explicit_local and not steps and not has_reference
                and implicit_expectations):
            raise ValueError("Post-step observable targets require an evolution MPO or global reference; "
                             "RDM-only fits may use explicit expectation references.")
        if self.local_slack is not None and self.refine_steps and not (global_enabled or refine_patches or observables):
            raise ValueError("Refinement requires a global term, refinement patches, or weighted observables.")
        target_patches = active_patches + refine_patches
        local_gate_counts = None
        purity_gate_counts = None
        if gates is not None:
            from ...operators.circuit_lightcone import CircuitLightCone, _prepare_qubit_gates

            mapped_gates = ((array, _chain_support(sites, self._coordinate_to_site, "gate sites", allow_scalar=True))
                            for array, sites in gates)
            gates = _prepare_qubit_gates(state.L, mapped_gates, adjoint=adjoint)
            if center_site is None and gates and self._center_on_last_gate and not self.fixed_bond_layout:
                center_site = max(gates[-1][1])
            if gate_window is not None:
                if not gates:
                    raise ValueError("gate_window requires a nonempty gate batch.")
                start = min(min(sites) for _, sites in gates)
                stop = max(max(sites) for _, sites in gates) + 1
                if center_site is None:
                    center_site = (start + stop) // 2
                if not start <= center_site < stop:
                    raise ValueError("center_site must lie inside the active gate window.")
                if gate_window == "touching":
                    target_patches = tuple(
                        patch for patch in target_patches if any(start <= i < stop for i in patch)
                    )
                    if not target_patches:
                        raise ValueError("No configured patches touch the gate window.")
            # For up to four sites the exact window ranks are bounded by
            # four times a boundary rank. Use light cones on wider spans.
            if not supplied_rdms and circuit_rdms and not scalar_circuit and (
                density_mpo or gate_window is None or stop - start > 4
            ):
                # Patches shared by both fit stages need only one readout.
                distinct_patches = tuple(dict.fromkeys(target_patches))
                if distinct_patches:
                    cone = CircuitLightCone._from_prepared_gates(state.L, gates, distinct_patches, self.contraction_opt)
                    local_gate_counts = cone.cone_gate_counts
                    fit_dtype = self._fit_dtype()
                    if fit_dtype is None and not self._normalize_input:
                        rdm_targets = cone(state)
                    else:
                        context, convert = _working_arrays(state, (state,), preserve_numpy=True, dtype=fit_dtype)
                        with context:
                            rdm_targets = cone(self._prepare_state(state, convert))
                else:
                    rdm_targets = {}
            if gate_window is not None:
                result, info = self._run_gate_window(
                    state, gates, (start, stop), target_patches, rdm_targets, center_site,
                )
                info.update(
                    gate_window=(start, stop), window_patch_scope=gate_window, window_patch_count=len(target_patches),
                    local_target_source=("supplied_rdms" if supplied_rdms else
                                         "canonical_gate_window" if rdm_targets is None else "circuit_lightcone"),
                    global_target_source=None,
                )
                return (result, info) if return_info else result
        if center_site is None and (not density_mpo or self._center_density_mpo):
            center_site = state.L // 2
        reference_replay, comparison = None, None
        mps_replay = None
        try_mpo_replay = mps_cumulative_fidelity is not None and mps_cumulative_fidelity > mps_min_cumulative_fidelity
        defer_mpo_reference = try_mpo_replay and reference_max_bond is not None
        needs_gate_state = global_enabled or implicit_expectations or self.initial_guess in {"fit", "dmt"}
        layered_gates = scalar_circuit or (exact_gates and needs_gate_state) or (
            circuit_rdms and implicit_expectations
        )
        if density_mpo and circuit_rdms and (global_target is None or protected_seed):
            layered_gates |= needs_gate_state
        if reference_max_bond is not None and not defer_mpo_reference:
            report_replay = reference_rdms and return_info
            replay = self._evolution_reference(
                state, gates, operators[0] if steps else None, reference_max_bond, adjoint=adjoint,
                mode=reference_mode, return_info=report_replay,
            )
            if report_replay:
                global_target, reference_replay = replay
            else:
                global_target = replay
        if reference_check_max_bond is not None:
            comparison = self._evolution_reference(
                state, gates, None, reference_check_max_bond, adjoint=adjoint, mode=reference_mode, return_info=False,
            )
        references = tuple(ref for ref in (global_target, comparison) if ref is not None)
        # Construct the protected seed on the input backend. Also retain
        # NumPy for SRC on Quimb builds that generate sketches there.
        numpy_seed = input_backend == "numpy" and (self.fit_init_strategy == "guess-src" or protected_seed)
        context, convert = _working_arrays(state, (state, *operators, *references),
                                           complex_required=density_mpo or explicit_local,
                                           preserve_numpy=numpy_seed or dmrg, dtype=self._fit_dtype())
        _ensure_dense_backend_dispatch(input_backend)
        with context:
            source = self._prepare_state(state, convert)
            prepared = tuple(self._prepare_evolution_mpo(op, convert) if i < len(steps)
                             else _prepare(op, convert, normalize=False) for i, op in enumerate(operators))
            if self.fixed_bond_layout:
                prepared = tuple(_order_network_cores(op, "lrud") for op in prepared)
            source_indices = set(source.outer_inds())
            for op in prepared:
                _align_site_tags(op, source.site_tag_id)
                # Lazy application relabels MPO outputs before layers are
                # combined. Keep those names distinct from the MPO's bonds.
                _rename_colliding_bonds(op, source_indices)
            step = prepared[0] if steps else None
            if adjoint and step is not None:
                step = step.H.partial_transpose(range(step.L))
            measured = prepared[len(steps):]
            previous = self.initial_guess == "previous"
            seed_previous = previous or (rdm_targets is not None and not steps and global_target is None
                                         and not layered_gates)
            target_source = source
            fixed_target = self.fixed_bond_layout and (step is not None or global_target is None)
            if fixed_target and (not try_mpo_replay or self._fixed_replay_layout):
                target_source = source.copy()
                target_source, _ = _set_fixed_bonds(target_source, max(self.max_bond, source.max_bond() or 1))
            gate_factors = {}
            if density_mpo:
                target, measured, bases, guess = _operator_vectors(
                    target_source, step, measured, dimensions, convert, previous=seed_previous,
                    gates=gates if layered_gates else None,
                )
            else:
                target = target_source if step is None else target_source.gate_with_op_lazy(step)
                if layered_gates:
                    target = _layered_gate_target(target_source, gates, convert, gate_factors=gate_factors)
                guess = source.copy() if seed_previous else None
                bases = ()
            if try_mpo_replay:
                if density_mpo:
                    result, mps_replay = self._try_density_mpo(
                        source, target, bases, center_site, mps_cumulative_fidelity,
                        mps_min_local_fidelity, mps_min_cumulative_fidelity,
                    )
                else:
                    result, mps_replay = self._try_mps_mpo(
                        source, step, target, center_site, mps_cumulative_fidelity,
                        mps_min_local_fidelity, mps_min_cumulative_fidelity,
                    )
                if result is not None:
                    if input_backend == "numpy":
                        result.apply_to_arrays(ar.to_numpy)
                    info = dict(mps_replay=mps_replay, mps_cumulative_fidelity=mps_replay["retained_fidelity"],
                                center_site=center_site, local_target_source=None,
                                global_target_source="evolution_mpo")
                    info["hilbert_schmidt_fidelity" if density_mpo else "fidelity"] = mps_replay["fidelity"]
                    return (result, info) if return_info else result
                if fixed_target and not self._fixed_replay_layout:
                    target_source, _ = _set_fixed_bonds(source.copy(), max(self.max_bond, source.max_bond() or 1))
                    if density_mpo:
                        target, _, _, _ = _operator_vectors(target_source, step, (), dimensions, convert)
                    else:
                        target = target_source.gate_with_op_lazy(step)
                if defer_mpo_reference:
                    # The replay trial measures the layered MPO action. The
                    # capped global reference belongs to the RDM fit only.
                    global_target = self._evolution_reference(
                        state, None, operators[0], reference_max_bond, adjoint=adjoint,
                        mode=reference_mode, return_info=False,
                    )
            seed_target = target if protected_seed and (step is not None or layered_gates) else None
            # Direct compression uses the input state as the replica target.
            replica_target = target if scalar_rdms and target_patches and (
                step is not None or scalar_state or scalar_circuit or density_mpo
            ) else None
            replica_groups = None
            purity_replica_groups = None
            replica_norm = None
            if replica_target is not None and scalar_circuit:
                local_patches = tuple(dict.fromkeys(target_patches))
                replica_groups, local_gate_counts, purity_replica_groups, purity_gate_counts = _gate_replica_targets(
                    target_source, target, gates, local_patches, convert, gate_factors=gate_factors,
                )
                if not density_mpo:
                    # All exact gate cones are unitary evolutions of this input MPS.
                    replica_norm, _ = _norm_and_densities(target_source, (), self.contraction_opt)
            replica_target_name = "evolution MPO local target" if step is not None else "scalar patch target"
            if rdm_targets is not None:
                rdm_targets = _prepare_rdm_targets(
                    rdm_targets, target_patches, dimensions, convert, bases=bases,
                    working_backend=ar.infer_backend(source.tensors[0].data), coordinate_to_site=self._coordinate_to_site,
                )
            if global_target is not None:
                read_evolution_rdms = (
                    step is not None and not scalar_rdms and rdm_targets is None and bool(target_patches)
                )
                if read_evolution_rdms or (implicit_expectations and (step is not None or layered_gates)):
                    # Keep evolution-derived expectations with the local
                    # targets when a different state supplies global agreement.
                    read = _trace_and_densities if density_mpo else self._read_mps_densities
                    read_patches = target_patches if read_evolution_rdms else ()
                    normalization, evolution_densities = read(target, read_patches, self.contraction_opt)
                    target_name = ("evolution MPO local target" if read_evolution_rdms else
                                   "evolution MPO observable target" if step is not None else "circuit observable target")
                    _validate_target_normalization(normalization, density_mpo, target_name)
                    if read_evolution_rdms:
                        rdm_targets = evolution_densities
                    if implicit_expectations:
                        measure = _mpo_expectations if density_mpo else _expectations
                        expectation_references = measure(
                            target, measured, normalization, self.contraction_opt,
                            references=expectation_references,
                        )
                reference = self._prepare_state(global_target, convert)
                _align_site_tags(reference, source.site_tag_id)
                if self.fixed_bond_layout:
                    reference, _ = _set_fixed_bonds(reference, reference_max_bond or reference.max_bond() or 1)
                if density_mpo:
                    reference_vector, _, _, _ = _operator_vectors(reference, None, (), dimensions, convert)
                    # Each vectorization avoids its own physical-index names.
                    # Independently supplied MPOs may therefore choose different
                    # coefficient names; align them before forming overlaps.
                    _align_site_indices(reference_vector, target.site_ind_id)
                    target = reference_vector
                    if scalar_rdms and target_patches and step is None and not layered_gates:
                        replica_target = reference_vector
                else:
                    _align_site_indices(reference, source.site_ind_id)
                    target = reference
                    if scalar_rdms and target_patches and step is None and not layered_gates:
                        replica_target = reference
                    if self.initial_guess is None:
                        guess = reference.copy()
            if comparison is not None:
                comparison = self._prepare_state(comparison, convert)
                _align_site_tags(comparison, source.site_tag_id)
                if density_mpo:
                    comparison, _, _, _ = _operator_vectors(comparison, None, (), dimensions, convert)
                _align_site_indices(comparison, target.site_ind_id)
            if protected_seed:
                from ...operators import complete_dmt_regions

                # Keep the original paper policy for default chain triples.
                regions = None
                if patch_plan is not None:
                    # Enlarged fitting patches are finite penalties, not extra
                    # exact SVD constraints with a potentially much larger rank.
                    regions = complete_dmt_regions(source.L, (), required=patch_plan.required + refine_patches)
                elif self.patches is not None or self.lattice is not None or self.patch_size != 3 or refine_patches:
                    regions = complete_dmt_regions(source.L, (), required=patches + refine_patches) or None
                guess, seed_report = _dmt_density_guess(
                    target if seed_target is None else seed_target,
                    self.max_bond, regions, self.contraction_opt, self.dmt_seed_options,
                )
            solver_context, to_solver, restore_arrays = nullcontext(), None, None
            first_solve = self.n_steps and (active_patches or measured or global_enabled)
            if input_backend == "cupy" and not dmrg and (first_solve or self.refine_steps):
                solver_name, _ = _resolve_solver(solver)
                autodiff_backend = autodiff_backend or ("jax" if solver_name.startswith("jax-") else "torch")
                if first_solve and solver_name.startswith(("jax-", "torch-")) and not solver_name.startswith(
                    f"{autodiff_backend}-"
                ):
                    raise ValueError(f"solver={solver!r} requires a matching autodiff_backend.")
                dtype = ar.get_dtype_name(target.tensors[0].data)
                solver_context, to_solver, restore_arrays = _cupy_autodiff(autodiff_backend, dtype)
            elif numpy_seed and not dmrg and (first_solve or self.refine_steps):
                import jax.numpy as jnp

                solver_context = _jax_precision(ar.get_dtype_name(target.tensors[0].data))
                to_solver = jnp.asarray
                if density_mpo:
                    restore_arrays = ar.to_numpy
            with solver_context:
                result, info = self._fit(target, active_patches, refine_patches, measured,
                                         tuple(term[1] for term in observables), expectation_references,
                                         guess=guess, density_mpo=density_mpo,
                                         center_site=center_site,
                                         rdm_targets=rdm_targets, global_enabled=global_enabled, to_solver=to_solver,
                                         dmrg_tolerances=dmrg_tolerances, reference_comparison=comparison,
                                         replica_target=replica_target, replica_target_name=replica_target_name,
                                         replica_groups=replica_groups, purity_replica_groups=purity_replica_groups,
                                         replica_norm=replica_norm, overlap_contraction=overlap_contraction)
                if protected_seed:
                    info["dmt_seed"] = seed_report
                if restore_arrays is not None:
                    result.apply_to_arrays(restore_arrays)
            if density_mpo:
                result = _restore_mpo(result, source, bases)
            elif global_target is not None or layered_gates:
                # The reference initializes numerical cores, not the output's
                # physical site metadata or user tags.
                for site in range(source.L):
                    result[site].modify(tags=source[site].tags)
        if input_backend == "numpy":
            result.apply_to_arrays(ar.to_numpy)
        info.update(local_target_source=("compressed_reference" if reference_rdms else
                                         "supplied_rdms" if supplied_rdms else "layered_circuit" if scalar_circuit else
                                         "circuit_lightcone" if gates is not None else
                                         "evolution_mpo" if steps else
                                         "supplied_reference" if global_target is not None else "state"),
                    global_target_source=("compressed_reference" if reference_max_bond is not None else
                                          "supplied_reference" if global_target is not None else
                                          "layered_circuit" if exact_gates or layered_gates else
                                          "evolution_mpo" if steps else "state") if global_enabled else None)
        if local_gate_counts is not None:
            info["rdm_cone_gate_counts"] = local_gate_counts
        if purity_gate_counts is not None:
            info["rdm_purity_cone_gate_counts"] = purity_gate_counts
        if reference_replay is not None:
            info["reference_replay"] = reference_replay
        if reference_check_max_bond is not None:
            info["reference_accuracy"]["check_max_bond"] = reference_check_max_bond
        if mps_cumulative_fidelity is not None:
            info.update(mps_replay=mps_replay, mps_cumulative_fidelity=None)
        if getattr(self, "_patch_plan", None) is not None:
            info["patching"] = self._patch_plan.report()
        return (result, info) if return_info else result

    def _try_mps_mpo(self, source, step, target, center, cumulative, local_floor, cumulative_floor):
        from ...tensors.observables import tn_fidelity
        from ..mps import build_mps_reference
        from ..mps.reference import _reference_overlap_fidelity

        run_options = {"n_iter": 3, "fit_rtol": None, "cutoff": 0., "fit_init_strategy": "guess-src"}
        candidate = build_mps_reference(
            source, mpo=step, max_bond=self.max_bond, mode="dmrg", contraction_opt=self.contraction_opt,
            run_options=run_options,
        )
        fidelity = float(tn_fidelity(candidate, target, contraction_opt=self.contraction_opt))
        # The layered target stays in the source precision even if DMRG promotes the guess.
        eps = float(np.finfo(ar.get_dtype_name(source.tensors[0].data)).eps)
        roundoff = 8 * eps
        if isfinite(fidelity) and eps > np.finfo(np.float64).eps and (
            1. - fidelity <= roundoff or abs(fidelity - local_floor) <= roundoff
            or abs(cumulative * fidelity - cumulative_floor) <= roundoff
        ):
            # Preserve the decision near the fidelity floors in single precision.
            fidelity = _reference_overlap_fidelity(candidate, target, self.contraction_opt, roundoff=roundoff)
        fidelity = min(fidelity, 1.) if isfinite(fidelity) else None
        retained = None if fidelity is None else cumulative * fidelity
        accepted = fidelity is not None and fidelity >= local_floor and retained > cumulative_floor
        info = dict(mode="dmrg", max_bond=self.max_bond, fit_init_strategy=run_options["fit_init_strategy"],
                    sweeps=run_options["n_iter"], fidelity=fidelity, retained_fidelity=retained, accepted=accepted)
        if accepted:
            if self._fixed_replay_layout:
                candidate, _ = _set_fixed_bonds(candidate, self.max_bond)
            candidate.canonicalize_(center, cur_orthog=None)
            if self._fixed_replay_layout:
                candidate.permute_arrays("lrp")
            return candidate, info
        return None, info

    def _density_replay_fitter(self, max_bond, mode):
        return _DmtFit(
            max_bond, solver="dmrg", n_steps=3 if mode == "dmrg" else 0, density_weight=0., fit_sweeps=1,
            fit_init_strategy="guess-src", contraction_opt=self.contraction_opt,
            solver_options={"ftol": 0., "gtol": 0.},
        )

    def _density_reference_trial(self, target, fit, *, mode, center):
        """Fit the full operator at the requested cap and measure its overlap."""
        from ...tensors.observables import tn_fidelity
        from ..mps.reference import _reference_overlap_fidelity

        guess = None
        if mode == "direct" and target.L > 1:
            guess = qtn.tensor_network_1d_compress(
                target, method="direct", max_bond=fit.max_bond, cutoff=0., optimize=self.contraction_opt,
            )
            guess.view_as_(qtn.MatrixProductState, L=target.L, cyclic=False,
                           site_tag_id=target.site_tag_id, site_ind_id=target.site_ind_id)
        candidate, _ = fit._fit(
            target, (), (), (), (), (), guess=guess, density_mpo=True, center_site=center,
            dmrg_tolerances=(0., 0.),
        )
        dtype = ar.get_dtype_name(target.tensors[0].data)
        comparable = candidate.astype(dtype)
        eps = float(np.finfo(dtype).eps)
        fidelity = (_reference_overlap_fidelity(comparable, target, self.contraction_opt, roundoff=8 * eps)
                    if eps > np.finfo(np.float64).eps else
                    float(tn_fidelity(comparable, target, contraction_opt=self.contraction_opt)))
        if not isfinite(fidelity):
            raise FloatingPointError("Density MPO replay produced an invalid Hilbert–Schmidt fidelity.")
        if 1. - fidelity <= 16 * np.finfo(np.float64).eps:
            fidelity = 1.
        return candidate, fidelity

    def _try_density_mpo(self, source, target, bases, center, cumulative, local_floor, cumulative_floor):
        fit = self._density_replay_fitter(self.max_bond, "dmrg")
        candidate, fidelity = self._density_reference_trial(target, fit, mode="dmrg", center=center)
        retained = cumulative * fidelity
        accepted = fidelity >= local_floor and retained > cumulative_floor
        info = dict(mode="dmrg", max_bond=self.max_bond, fit_init_strategy="guess-src", sweeps=3,
                    fidelity=fidelity, retained_fidelity=retained, accepted=accepted,
                    metric="hilbert_schmidt")
        if not accepted:
            return None, info
        if self._fixed_replay_layout:
            candidate, resized = _set_fixed_bonds(candidate, self.max_bond)
            if resized and center is not None:
                candidate.canonicalize_(center, cur_orthog=None)
        return _restore_mpo(candidate, source, bases), info

    def _build_density_reference_prefix(self, state, gates, convert, *, max_bond, mode,
                                        min_local_fidelity=0., max_batch_infidelity=1.,
                                        starting_fidelity=1., min_cumulative_fidelity=None, step=None):
        """Accumulate capped density-MPO replay fidelities in execution order."""
        dims = tuple(state.phys_dim(site, which="upper") for site in range(state.L))
        fit = self._density_replay_fitter(max_bond, mode)

        def trial(current, gate=None, evolution=None):
            target, _, bases, _ = _operator_vectors(
                current, evolution, (), dims, convert, gates=None if gate is None else (gate,),
            )
            candidate, fidelity = self._density_reference_trial(
                target, fit, mode=mode, center=current.L // 2,
            )
            return _restore_mpo(candidate, current, bases), fidelity

        initial = None
        if (state.max_bond() or 1) > max_bond:
            state, initial = trial(state)
            if initial < min_local_fidelity or 1. - initial > max_batch_infidelity:
                raise ValueError("Initial density MPO compression exceeds the replay fidelity limits at the reference cap.")
        loss = 0. if initial is None else 1. - initial
        local = []
        rejected = next_loss = None
        events = ((None, step),) if step is not None else ((gate, None) for gate in gates)
        for gate, evolution in events:
            candidate, fidelity = trial(state, gate, evolution)
            proposed = loss + (1. - loss) * (1. - fidelity)
            at_floor = (min_cumulative_fidelity is not None
                        and starting_fidelity * (1. - proposed) <= min_cumulative_fidelity)
            if fidelity < min_local_fidelity or proposed > max_batch_infidelity or at_floor:
                rejected, next_loss = fidelity, proposed
                break
            state, loss = candidate, proposed
            local.append(fidelity)
        return state, len(local), {
            "mode": mode, "max_bond": max_bond, "metric": "hilbert_schmidt", "initial_cap_fidelity": initial,
            "local_fidelities": tuple(local), "cumulative_fidelity": 1. - loss, "cumulative_infidelity": loss,
            "next_gate_fidelity": rejected, "next_batch_infidelity": next_loss,
        }

    def _prepare_gate_batch_stream(self, state, gates, *, adjoint):
        from ...operators.circuit_lightcone import _prepare_qubit_gates

        density_mpo = isinstance(state, qtn.MatrixProductOperator)
        kind = qtn.MatrixProductOperator if density_mpo else qtn.MatrixProductState
        _validate_network(state, kind)
        dims = (2,) * state.L
        dimensions = (tuple(state.phys_dim(i, which="upper") for i in range(state.L)),
                      tuple(state.phys_dim(i, which="lower") for i in range(state.L))) if density_mpo else (
            tuple(state.phys_dim(i) for i in range(state.L)),
        )
        if any(legs != dims for legs in dimensions):
            raise TypeError("Gate lists require a qubit MPS or density MPO input.")
        if self._coordinate_to_site is not None and state.L != len(self._coordinate_to_site):
            raise ValueError("The mapper and state must have the same number of sites.")
        mapped = ((array, _chain_support(sites, self._coordinate_to_site, "gate sites", allow_scalar=True))
                  for array, sites in gates)
        return _prepare_qubit_gates(state.L, mapped, adjoint=adjoint)

    def _try_gate_prefix(self, state, gates, indices, center_site, *, cumulative, local_floor, cumulative_floor):
        from ..mps.reference import _build_mps_reference_prefix

        if cumulative <= cumulative_floor or (state.max_bond() or 1) > self.max_bond:
            return state, 0, None, None, None
        budget = 1. - cumulative_floor / cumulative
        density_mpo = isinstance(state, qtn.MatrixProductOperator)
        complex_gates = density_mpo or any("complex" in ar.get_dtype_name(array) for array, _ in gates)
        context, convert = _working_arrays(state, (state,), complex_required=complex_gates,
                                           preserve_numpy=True, dtype=self._fit_dtype())
        result, replay_center = state, None
        with context:
            source = self._prepare_state(state, convert)
            options = dict(max_bond=self.max_bond, mode="dmrg", min_local_fidelity=local_floor,
                           max_batch_infidelity=budget, starting_fidelity=cumulative,
                           min_cumulative_fidelity=cumulative_floor)
            if density_mpo:
                reference, offset, replay = self._build_density_reference_prefix(source, gates, convert, **options)
            else:
                reference, offset, replay = _build_mps_reference_prefix(
                    source, _replay_gate_payloads(gates, source, convert), contraction_opt=self.contraction_opt,
                    **options,
                )
            if offset:
                result = reference
                replay_center = center_site
                if replay_center is None:
                    replay_center = (state.L // 2 if density_mpo or self._fixed_replay_layout
                                     else max(gates[offset - 1][1]))
                fixed_output = self._fixed_replay_layout and offset == len(gates)
                if fixed_output:
                    result, _ = _set_fixed_bonds(result, self.max_bond)
                result.canonicalize_(replay_center, cur_orthog=None)
                if fixed_output:
                    result.permute_arrays("lrud" if density_mpo else "lrp")
        rejected_loss = replay["next_batch_infidelity"]
        retained = cumulative * replay["cumulative_fidelity"]
        replay.update(gate_indices=indices[:offset], retained_fidelity=retained,
                      rejected_gate_index=indices[offset] if offset < len(gates) else None,
                      rejected_retained_fidelity=None if rejected_loss is None else cumulative * (1. - rejected_loss))
        return result, offset, retained if offset == len(gates) else None, replay, replay_center

    def _run_exact_gate_batches(self, state, gates, batch_size, *, adjoint, center_site, return_info,
                                cumulative, local_floor, cumulative_floor, limits=None, cost_scope="fit"):
        gates = tuple(gates)
        indices = tuple(range(len(gates)))
        if adjoint:
            indices = indices[::-1]
        result, batches = state, []
        offset, replay, replay_center = 0, None, None
        prepared = None
        if gates and cumulative is not None:
            if self.density_tolerance is not None or self.expectation_constraints:
                raise ValueError("Fidelity-gated replay cannot skip explicit hard bounds.")
            prepared = self._prepare_gate_batch_stream(state, gates, adjoint=adjoint)
            center_site = _validate_center_site(center_site, state.L)
            result, offset, cumulative, replay, replay_center = self._try_gate_prefix(
                state, prepared, indices, center_site, cumulative=cumulative,
                local_floor=local_floor, cumulative_floor=cumulative_floor,
            )
        reused_plan, planning_seconds = None, None
        if limits is not None and offset < len(gates):
            from ._gate_budget import plan_exact_gate_batches

            if (result.max_bond() or 1) > self.max_bond:
                raise ValueError("A fixed-layout gate contraction budget requires input bonds within chi.")
            if prepared is None:
                prepared = self._prepare_gate_batch_stream(result, gates, adjoint=adjoint)
            if ar.infer_backend(result.tensors[0].data) not in {"numpy", "torch", "jax", "cupy"}:
                raise TypeError("An exact DMT contraction budget requires a dense MPS or MPO.")
            result, _ = _set_fixed_bonds(result.copy(), self.max_bond)
            started = perf_counter()
            schedule, reused_plan = plan_exact_gate_batches(
                self, result, prepared[offset:], batch_size, limits, cost_scope=cost_scope,
                backoff=getattr(self, "_gate_plan_backoff", False),
            )
            planning_seconds = perf_counter() - started
            windows = ((offset + first, offset + last, cost) for first, last, cost in schedule)
        else:
            # Keep the identity fit for an empty gate list.
            width = batch_size or 8
            windows = ((start, start + width, None) for start in range(offset, max(1, len(gates)), width))
        for start, stop, cost in windows:
            batch_indices = indices[start:stop]
            # Execute adjoint batches from the end of the circuit. The
            # whole-block fit reverses and conjugates each original slice.
            input_indices = batch_indices[::-1] if adjoint else batch_indices
            batch = tuple(gates[i] for i in input_indices)
            fitted = self.fit_step(result, gates=batch, gate_mode="gate-exact", gate_batching="whole",
                                   adjoint=adjoint, center_site=center_site, return_info=return_info,
                                   overlap_contraction=None if cost is None else cost["overlap_contraction"])
            if return_info:
                result, fit_info = fitted
                batch_info = {"gate_indices": batch_indices, "fit": fit_info}
                if cost is not None:
                    batch_info["contraction_cost"] = cost.copy()
                batches.append(batch_info)
            else:
                result = fitted
        if not return_info:
            return result
        last_fit = batches[-1]["fit"] if batches else {"center_site": replay_center}
        info = last_fit.copy() if len(batches) == 1 else {"center_site": last_fit["center_site"]}
        info.update(batches=tuple(batches), gate_indices=indices, gate_batch_size=batch_size,
                    mps_replay=replay, mps_cumulative_fidelity=cumulative if gates else None)
        if limits is not None:
            info.update(gate_batch_plan_reused=reused_plan, gate_batch_plan_seconds=planning_seconds)
        return result, info

    def run_adaptive(self, state, gates, *, min_local_fidelity=0.999995, max_batch_infidelity=5e-6,
                     reference_max_bond=None, reference_mode="dmrg", gate_order="input", adjoint=False,
                     return_info=False, center_site=None, mps_cumulative_fidelity=None,
                     mps_min_local_fidelity=0.9999, mps_min_cumulative_fidelity=0.9995):
        """Fit gate prefixes sized by the capped replay's compression fidelity.

        The same full gate list can be supplied to
        ``fit_step(state, gates=gates, gate_batching="adaptive")``.

        Accept a gate while every compression retains at least
        ``min_local_fidelity`` and one minus the product stays at or below
        ``max_batch_infidelity``. Fit the accepted reference at ``max_bond``
        and retry the rejected gate in a fresh batch. References default to
        a cap of ``4 * max_bond`` and one-site DMRG with ``"guess-src"``
        initialization. A gate that fails at the start of a batch raises.
        Single-precision fidelities near unity or either limit are checked
        using a double-precision overlap with the applied gate target.

        Set ``gate_order="mountain"`` to use the chain-aware scheduler on
        disjoint gates and pairs of exactly diagonal gates. ``"input"``
        preserves the requested execution order. With ``return_info=True``,
        each batch reports the original gate indices, replay diagnostics,
        and its DMT fit diagnostics.
        ``center_site`` overrides the center selected from the last accepted
        gate of each batch.

        Pass ``mps_cumulative_fidelity=1.`` to start with one-site DMRG gate
        replay at ``max_bond`` for the accepted prefix.
        Require each gate to meet ``mps_min_local_fidelity`` and the product
        of retained fidelities to stay above ``mps_min_cumulative_fidelity``.
        At the first breach, retry that gate with the usual DMT
        batching. Pass the returned ``info['mps_cumulative_fidelity']``
        into the next application. It is ``None`` once the switch occurs.
        """
        from ...operators.circuit_lightcone import _is_diagonal_gate
        from ..mps.reference import _build_mps_reference_prefix

        if self.rdm_loss == "scalar" and self.warmup_sweeps:
            raise ValueError("rdm_loss='scalar' requires warmup_sweeps=0.")
        min_local_fidelity = _nonnegative(min_local_fidelity, "min_local_fidelity")
        if not 0 < min_local_fidelity <= 1:
            raise ValueError("min_local_fidelity must be in (0, 1].")
        max_batch_infidelity = _nonnegative(max_batch_infidelity, "max_batch_infidelity")
        if max_batch_infidelity > 1:
            raise ValueError("max_batch_infidelity must be in [0, 1].")
        if reference_mode not in ("dmrg", "direct"):
            raise ValueError("reference_mode must be 'dmrg' or 'direct'.")
        if gate_order not in ("input", "mountain"):
            raise ValueError("gate_order must be 'input' or 'mountain'.")
        mps_cumulative_fidelity, mps_min_local_fidelity, mps_min_cumulative_fidelity = _mps_replay_thresholds(
            mps_cumulative_fidelity, mps_min_local_fidelity, mps_min_cumulative_fidelity,
        )
        if mps_cumulative_fidelity is not None and (self.density_tolerance is not None or self.expectation_constraints):
            raise ValueError("Fidelity-gated replay cannot skip explicit hard bounds.")
        cap = (4 * self.max_bond if reference_max_bond is None else
               normalize_integer(reference_max_bond, name="reference_max_bond"))
        if cap < 1:
            raise ValueError("reference_max_bond must be positive.")
        prepared = self._prepare_gate_batch_stream(state, gates, adjoint=adjoint)
        center_site = _validate_center_site(center_site, state.L)
        order = tuple(range(len(prepared)))
        if gate_order == "mountain":
            from ..mps.layout import _gate_stream_dependency_order

            order = _gate_stream_dependency_order(
                (sites for _, sites in prepared), order=range(state.L),
                diagonal=tuple(_is_diagonal_gate(array) for array, _ in prepared),
            )
        scheduled = tuple(prepared[i] for i in order)
        indices = tuple(len(prepared) - 1 - i for i in order) if adjoint else order
        density_mpo = isinstance(state, qtn.MatrixProductOperator)
        complex_gates = density_mpo or any("complex" in ar.get_dtype_name(array) for array, _ in scheduled)
        offset = 0
        batches = []
        result = state if scheduled else state.copy()
        replay_info = None
        replay_center = None
        if scheduled and mps_cumulative_fidelity is not None:
            result, offset, mps_cumulative_fidelity, replay_info, replay_center = self._try_gate_prefix(
                result, scheduled, indices, center_site, cumulative=mps_cumulative_fidelity,
                local_floor=mps_min_local_fidelity, cumulative_floor=mps_min_cumulative_fidelity,
            )
        while offset < len(scheduled):
            context, convert = _working_arrays(result, (result,), complex_required=complex_gates,
                                               preserve_numpy=True, dtype=self._fit_dtype())
            with context:
                source = self._prepare_state(result, convert)
                remaining = (scheduled[i] for i in range(offset, len(scheduled)))
                options = dict(max_bond=cap, mode=reference_mode, min_local_fidelity=min_local_fidelity,
                               max_batch_infidelity=max_batch_infidelity)
                if density_mpo:
                    reference, accepted, replay = self._build_density_reference_prefix(
                        source, remaining, convert, **options,
                    )
                else:
                    reference, accepted, replay = _build_mps_reference_prefix(
                        source, _replay_gate_payloads(remaining, source, convert), contraction_opt=self.contraction_opt,
                        **options,
                    )
                if accepted and self.fixed_bond_layout:
                    reference, _ = _set_fixed_bonds(reference, cap)
            if not accepted:
                raise ValueError(f"Gate {indices[offset]} fails the replay fidelity limits at the start of a batch "
                                 f"(local fidelity {replay['next_gate_fidelity']:.8g}, "
                                 f"batch infidelity {replay['next_batch_infidelity']:.8g}, reference cap {cap}).")
            end = offset + accepted
            batch_center = center_site
            if batch_center is None and self._center_on_last_gate and not self.fixed_bond_layout:
                batch_center = max(scheduled[end - 1][1])
            result, fit_info = self.fit_step(result, global_target=reference, return_info=True, center_site=batch_center)
            if return_info:
                batches.append({"gate_indices": indices[offset:end], "reference_replay": replay, "fit": fit_info})
            offset = end
        if return_info:
            return result, {"batches": tuple(batches), "gate_indices": indices, "reference_max_bond": cap,
                            "center_site": batches[-1]["fit"]["center_site"] if batches else replay_center,
                            "mps_replay": replay_info, "mps_cumulative_fidelity": mps_cumulative_fidelity,
                            "min_local_fidelity": min_local_fidelity, "max_batch_infidelity": max_batch_infidelity}
        return result

    def _run_gate_window(self, state, gates, window, patches, rdm_targets, center_site):
        from ...operators.circuit_lightcone import _convert_gate

        solver = self.solver
        context, convert = _working_arrays(state, (state,), complex_required=True, dtype=self._fit_dtype())
        input_backend = ar.infer_backend(state.tensors[0].data)
        optimizer = GradientOptimizer(
            solver=solver, options=_with_fit_tolerances(self.solver_options), n_steps=self.n_steps,
        )
        with context:
            seed = self._prepare_state(state, convert)
            source = seed
            backend = ar.infer_backend(seed.tensors[0].data)
            _ensure_dense_backend_dispatch(backend)
            density_mpo = isinstance(source, qtn.MatrixProductOperator)
            dimensions = (2,) * state.L
            bases = ()
            converted_gates = tuple((_convert_gate(gate, backend, convert), sites) for gate, sites in gates)
            if density_mpo:
                seed, _, bases, _ = _operator_vectors(source, None, (), dimensions, convert)
                for tag in seed.site_tags:
                    seed.contract_tags_(tag, optimize=self.contraction_opt)
                seed.view_as_(qtn.MatrixProductState, L=source.L, cyclic=False,
                              site_tag_id=seed.site_tag_id, site_ind_id=seed.site_ind_id)
                seed = _real_mpo_guess(seed, source.max_bond() or 1, self.contraction_opt)
                if self.initial_guess != "previous":
                    converted_gates = tuple(_density_window_transfers(
                        converted_gates, source, bases[0], self.contraction_opt,
                    ))
            if self.fixed_bond_layout and (seed.max_bond() or 1) <= self.max_bond:
                seed, _ = _set_fixed_bonds(seed, self.max_bond)
            seed, exact = _gate_window_seed(
                seed, converted_gates, window, self.max_bond, self.contraction_opt,
                previous=self.initial_guess == "previous", exact_targets=rdm_targets is None,
            )
            if self.fixed_bond_layout:
                seed, resized = _set_fixed_bonds(seed, self.max_bond)
                if resized:
                    # Padding invalidates any isometries on the affected exterior.
                    seed.canonicalize_((window[0], window[1] - 1), cur_orthog=None)
            if exact is None:
                targets = _prepare_rdm_targets(
                    rdm_targets, patches, dimensions, convert, bases=bases, working_backend=backend,
                    coordinate_to_site=self._coordinate_to_site,
                )
            else:
                read = _WindowRDMs(exact, window, patches, self.contraction_opt)
                norm, targets = read({site: exact[site].data for site in read.sites})
                _validate_target_normalization(norm, False, "gate-window local target")
                targets = tuple(targets)
            solver_context, to_solver, restore_arrays = nullcontext(), None, None
            if backend == "cupy" and self.n_steps:
                solver_name, _ = _resolve_solver(solver)
                autodiff = self.autodiff_backend or ("jax" if solver_name.startswith("jax-") else "torch")
                if solver_name.startswith(("jax-", "torch-")) and not solver_name.startswith(f"{autodiff}-"):
                    raise ValueError(f"solver={solver!r} requires a matching autodiff_backend.")
                solver_context, to_solver, restore_arrays = _cupy_autodiff(
                    autodiff, ar.get_dtype_name(seed.tensors[0].data),
                )
            with solver_context:
                if to_solver is not None:
                    seed.apply_to_arrays(to_solver)
                    targets = tuple(map(to_solver, targets))
                result, info, layout = _fit_window(
                    seed, window, patches, targets, self.contraction_opt, optimizer, self.density_weight,
                    self._gate_window_layout, center_site=center_site, density_mpo=density_mpo,
                )
                if self.fixed_bond_layout:
                    result.permute_arrays("lrp")
                if restore_arrays is not None:
                    result.apply_to_arrays(restore_arrays)
                if density_mpo:
                    result = _restore_mpo(result, source, bases)
        if input_backend == "numpy":
            result.apply_to_arrays(ar.to_numpy)
        self._gate_window_layout = layout
        return result, info

    def _evolution_reference(self, state, gates, mpo, max_bond, *, adjoint, mode, return_info):
        from ..mps import build_mps_reference

        networks = (state,) if mpo is None else (state, mpo)
        complex_gates = gates is not None and any("complex" in ar.get_dtype_name(array) for array, _ in gates)
        # Replay on the input backend, before NumPy inputs are converted to
        # JAX for the fit. Compressed replay and its tensor gauge depend on
        # the backend even when the reference represents the same state.
        density_mpo = isinstance(state, qtn.MatrixProductOperator)
        context, convert = _working_arrays(state, networks, complex_required=complex_gates or density_mpo,
                                           preserve_numpy=True, dtype=self._fit_dtype())
        with context:
            source = self._prepare_state(state, convert)
            if mpo is not None:
                mpo = self._prepare_evolution_mpo(mpo, convert)
                _align_site_tags(mpo, source.site_tag_id)
                _rename_colliding_bonds(mpo, set(source.outer_inds()))
                if adjoint:
                    mpo = mpo.H.partial_transpose(range(mpo.L))
            if density_mpo:
                reference, _, report = self._build_density_reference_prefix(
                    source, gates if gates is not None else (), convert, max_bond=max_bond,
                    mode=mode or ("dmrg" if mpo is None else "direct"), step=mpo,
                )
                return (reference, report) if return_info else reference
            replay_gates = None if gates is None else list(_replay_gate_payloads(gates, source, convert))
            return build_mps_reference(
                source, replay_gates, mpo=mpo, max_bond=max_bond, mode=mode,
                contraction_opt=self.contraction_opt, return_info=return_info,
            )

    def _initial_candidate(self, target, guess, density_mpo, target_norm, patches, target_densities, read_densities,
                           center_site):
        """Build the capped seed and apply optional fixed-rank RDM warm-up."""
        optimize = self.contraction_opt
        trace_scale = target_norm
        current_center = None
        if guess is not None:
            if density_mpo:
                for tag in guess.site_tags:
                    guess.contract_tags_(tag, optimize=optimize)
                guess.exponent = 0.0
                # A previous-state seed has its own scale. Comparing its trace
                # to the evolved target makes the seed depend on the MPO scale.
                trace_scale = abs(to_float(_trace_and_densities(guess, (), optimize)[0]))
            elif guess.L > 1 and guess.max_bond() > self.max_bond:
                guess = qtn.tensor_network_1d_compress(
                    guess, method="direct", max_bond=self.max_bond, cutoff=0.0, optimize=optimize,
                )
        elif target.L == 1:
            guess = target.copy()
            guess.contract_tags_(target.site_tag(0), optimize=optimize)
        else:
            method = quimb_fit_guess_method(self.fit_init_strategy.removeprefix("guess-"), target)
            random_seed = self.fit_init_seed if method == "src" else None
            guess = run_seeded_quimb(
                random_seed, qtn.tensor_network_1d_compress, target,
                method=method, max_bond=self.max_bond, cutoff=0.0,
                canonize=method != "zipup", optimize=optimize,
            )
            if density_mpo:
                guess.view_as_(qtn.MatrixProductState, L=target.L, cyclic=False,
                               site_tag_id=target.site_tag_id, site_ind_id=target.site_ind_id)
            fit = FIT(target, p=guess, cutoffs=0.0, contraction_opt=optimize, site_tag_id=guess.site_tag_id)
            fit.run_eff(n_iter=self.fit_sweeps, block_size=2, max_bond=self.max_bond,
                        cutoff=0.0, collect_split_diagnostics=False)
            guess = fit.p
            current_center = fit.final_center_site
        guess.exponent = 0.0
        if density_mpo:
            guess = _real_mpo_guess(guess, self.max_bond, optimize)
            trace, _ = _trace_and_densities(guess, (), optimize)
            trace = to_float(trace)
            precision = np.finfo(ar.get_dtype_name(guess.tensors[0].data)).eps
            if not isfinite(trace) or trace <= precision * trace_scale:
                # Rank truncation can discard the entire trace sector, e.g.
                # when a prior fit has made the density operator indefinite.
                _, local = _trace_and_densities(target, tuple((i,) for i in range(target.L)), optimize)
                guess = qtn.MPS_product_state(local, site_tag_id=target.site_tag_id,
                                              site_ind_id=target.site_ind_id)
        if (center_site is not None or self.fixed_bond_layout or self.warmup_sweeps) and not isinstance(
            guess, qtn.MatrixProductState,
        ):
            guess.view_as_(qtn.MatrixProductState, L=target.L, cyclic=False,
                           site_tag_id=target.site_tag_id, site_ind_id=target.site_ind_id)
        if self.fixed_bond_layout:
            guess, resized = _set_fixed_bonds(guess, self.max_bond)
            if resized:
                current_center = None
        warmup_errors = []
        if self.warmup_sweeps:
            local_targets = target_densities[:len(patches)]

            def warmup_error(candidate):
                norm, densities = read_densities(candidate, patches, optimize)
                norm = to_float(norm)
                if not isfinite(norm) or norm <= 0:
                    return float("inf")
                return to_float(sum(_square_norm(a - b) for a, b in zip(densities, local_targets))) / len(patches)

            guess, warmup_errors = _run_one_site_warmup(
                guess, patches, local_targets, optimize=optimize, density_mpo=density_mpo,
                n_sweeps=self.warmup_sweeps, evaluate=warmup_error,
            )
            if len(warmup_errors) > 1:
                current_center = guess.L - 1 if len(warmup_errors) % 2 == 0 else 0
        if center_site is not None:
            guess.canonicalize_(center_site, cur_orthog=current_center)
        else:
            for tensor in guess:
                tensor.modify(left_inds=None)
        if self.fixed_bond_layout:
            guess.permute_arrays("lrp")
        return guess, warmup_errors

    def _fit(self, target, patches, refine_patches, operators, observable_weights, references, *,
             guess, density_mpo, center_site, rdm_targets=None, global_enabled=True, to_solver=None,
             dmrg_tolerances=None,
             reference_comparison=None, replica_target=None, replica_target_name="scalar patch target",
             replica_groups=None, purity_replica_groups=None, replica_norm=None, overlap_contraction=None):
        optimize = self.contraction_opt
        solver = self.solver
        read_densities = _trace_and_densities if density_mpo else self._read_mps_densities
        # An evolution target can have multiple tensors per site. Shared
        # windows operate on the candidate's single-core MPS layout.
        read_target_densities = read_densities
        backend = ar.infer_backend(target.tensors[0].data)
        if (density_mpo and rdm_targets is not None and backend == "jax"
                and all(target.ind_size(ix) == 4 for ix in target.site_inds)):
            read_densities = _batched_qubit_mpo_densities
        elif dmrg_tolerances is not None and patches:
            if density_mpo:
                read_densities = _read_sweep_mpo_densities
            elif read_densities is _norm_and_densities:
                read_densities = _read_sweep_densities
        elif (self.reuse_rdm_environments and (patches or refine_patches)
              and read_densities is _norm_and_densities):
            read_densities = _read_sweep_densities
        compiled_readout = backend == "jax" and bool(patches or operators or density_mpo or global_enabled)
        record_terms = self.record_iteration_terms
        compile_on_first_fit = self.n_steps > 0 and (record_terms or (
            isinstance(solver, str) and solver.strip().lower() == "jax-lbfgs"
        ))
        if compiled_readout:
            import jax

        read_params, read_skeleton = qtn.pack(target)
        target_params, target_skeleton = (read_params, read_skeleton) if global_enabled else (None, None)
        packed_operators = tuple(qtn.pack(op) for op in operators)
        operator_params = tuple(params for params, _ in packed_operators)
        operator_skeletons = tuple(shell for _, shell in packed_operators)
        weights = tuple(float(weight) for weight in observable_weights)
        density_weight = float(self.density_weight)
        global_weight = float(self.global_weight)
        density_constrained = self.density_tolerance is not None
        individual_density_bounds = self.density_tolerance_mode == "per_patch"
        n_density_bounds = len(patches) if individual_density_bounds else int(density_constrained)
        constraint_count = len(self.expectation_constraints)
        bounds = (self.density_tolerance,) * n_density_bounds + tuple(
            tol ** 2 for _, _, tol in self.expectation_constraints
        )
        all_patches = patches + refine_patches
        replica_layout = None if replica_target is None else _network_layout(replica_target)
        group_layout = None if replica_groups is None else tuple(
            (supports, _network_layout(network)) for supports, network in replica_groups
        )
        target_layout = (patches, refine_patches, id(optimize), backend, density_mpo, read_densities, replica_layout,
                         group_layout, _network_layout(target), global_enabled, rdm_targets is not None,
                         tuple(_network_layout(op) for op in operators))
        read_patches = all_patches if rdm_targets is None and replica_target is None else ()
        # Read local targets separately from the optional global overlap data.
        # Local-only mode omits the density-target Hilbert--Schmidt norm and
        # candidate-target global overlap, including in diagnostics.
        cached_target = self._target_layouts.get(target_layout) if compiled_readout else None
        reuse_target = cached_target is not None
        if reuse_target:
            self._target_layouts.move_to_end(target_layout)
        elif compiled_readout:
            read_target = _target_readout(read_skeleton, operator_skeletons, read_patches, optimize,
                                          density_mpo, read_target_densities, global_enabled)
            cached_target = self._target_layouts[target_layout] = jax.jit(read_target)
            if len(self._target_layouts) > self.layout_cache_size:
                self._target_layouts.popitem(last=False)

        if cached_target is not None and (reuse_target or compile_on_first_fit):
            target_norm, target_densities, target_values = cached_target(read_params, operator_params, references)
        else:
            target_norm, target_densities, target_values = _read_target(
                target, operators, read_patches, optimize, references, density_mpo, read_target_densities, global_enabled,
            )
        if rdm_targets is not None:
            target_densities = rdm_targets
        normalization = _validate_target_normalization(target_norm[0] if density_mpo else target_norm, density_mpo)
        reference_accuracy = None
        if reference_comparison is not None:
            accuracy_densities = target_densities
            if replica_target is not None:
                # A diagnostic may materialize RDMs for comparison, but must
                # not switch the fit from scalar contractions to a dense loss.
                _, accuracy_densities = read_target_densities(target, all_patches, optimize)
            reference_accuracy = _reference_accuracy(
                target, normalization, accuracy_densities, all_patches, reference_comparison,
                read_target_densities if density_mpo else read_densities, optimize,
                density_mpo=density_mpo,
            )

        guess, warmup_errors = self._initial_candidate(
            target, guess, density_mpo, normalization, patches, target_densities, read_densities, center_site,
        )
        # The initializer may propagate factor tags to compressed MPS cores.
        inherited_structure = _GATE_STRUCTURE_TAGS.intersection(guess.tag_map)
        if inherited_structure:
            guess.drop_tags(inherited_structure)
        if center_site is not None and dmrg_tolerances is None:
            # Joint gradient updates depend on the scale of the packed seed.
            # One-site DMRG normalizes its center when starting the first sweep.
            core = guess[center_site]
            norm = ar.do("linalg.norm", core.data)
            if not 0. < to_float(norm) < float("inf"):
                raise FloatingPointError("The DMT fit initial guess has invalid norm or loss.")
            core.modify(data=core.data / norm, left_inds=None)
        patch_data = target_densities
        unpack_replica_target = None
        replica_sweep_targets = None
        if replica_target is not None:
            if replica_groups is None:
                windows = _ReplicaWindows.from_state(replica_target, all_patches, optimize, density_mpo=density_mpo)
                _validate_target_normalization(windows.norm, density_mpo, replica_target_name)
            else:
                windows = _ReplicaWindowGroups.from_states(replica_groups, optimize, density_mpo=density_mpo,
                                                           normalization=replica_norm)
                for norm in windows.norm:
                    _validate_target_normalization(norm, density_mpo, replica_target_name)
            replica_arrays, unpack_replica_target = windows.pack()
            bounded = len(patches) if density_constrained or self.local_slack is not None else 0
            purity_windows = windows
            if purity_replica_groups is not None and bounded < len(all_patches):
                purity_windows = _ReplicaWindowGroups.from_states(
                    purity_replica_groups, optimize, density_mpo=density_mpo, normalization=replica_norm,
                )
                for norm in purity_windows.norm:
                    _validate_target_normalization(norm, density_mpo, replica_target_name)
            purities = (None,) * bounded + _replica_purities(purity_windows, all_patches[bounded:], optimize)
            patch_data = (replica_arrays, windows.norm, purities)
            if dmrg_tolerances is not None:
                replica_sweep_targets = tuple(windows.window(patch) for patch in patches)
        if to_solver is not None:
            # Keep target construction, compression and warm-up on the input
            # backend. Transfer their fixed data together before autodiff.
            guess.apply_to_arrays(to_solver)
            if target_params is not None:
                target_params = {key: to_solver(value) for key, value in target_params.items()}
            operator_params = tuple({key: to_solver(value) for key, value in params.items()}
                                    for params in operator_params)

            def move_scalar(value):
                return to_solver(value) if hasattr(value, "shape") else value

            target_norm = tuple(map(move_scalar, target_norm)) if density_mpo else move_scalar(target_norm)
            if unpack_replica_target is None:
                patch_data = tuple(map(to_solver, patch_data))
            else:
                patch_data = tree_map(move_scalar, patch_data)
            target_values = tuple(map(move_scalar, target_values))
            backend = ar.infer_backend(guess.tensors[0].data)
            if backend == "jax":
                import jax

        initial, skeleton = qtn.pack(guess)
        # A parameter update can invalidate any isometry of the seed.
        # Only the original candidate has authoritative gauge metadata.
        if center_site is not None:
            for tensor in skeleton:
                tensor.modify(left_inds=None)
        local_first = self.local_slack is not None
        refine_fidelity = density_mpo and self.refine_objective == "fidelity"
        approximate_curvature = self.refine_solver == "gauss-newton"
        guess_layout = _network_layout(guess)
        overlap_path = None
        if global_enabled and overlap_contraction is not None:
            network = _closed_scalar_network(target.make_overlap(guess, layer_tags=None))
            if _contraction_layout(network) == overlap_contraction["layout"]:
                overlap_path = tuple(map(tuple, overlap_contraction["path"]))
        trace_torch_loss = (
            dmrg_tolerances is None and backend == "torch"
            and (unpack_replica_target is not None
                 or (self.fixed_bond_layout and not (density_mpo or bounds or local_first)))
            and _resolve_solver(solver)[0] == "torch-lbfgs"
        )
        trace_nlopt = (backend == "torch" and not density_mpo and local_first and bool(patches)
                       and unpack_replica_target is not None
                       and self.refine_solver in ("auto", *_NLOPT_REFINERS))
        if read_densities is _read_sweep_densities and (trace_nlopt or (trace_torch_loss and unpack_replica_target is None)):
            # The eager sweep needs materialized arrays. The layered readout
            # supports tracing the normalization even for a patch-free term.
            read_densities = _norm_and_densities
        layout = (target_layout, backend, local_first, refine_fidelity, density_constrained, individual_density_bounds,
                  constraint_count, guess_layout, read_densities, approximate_curvature, overlap_path, record_terms)
        density_dtypes = {}
        if density_mpo:
            density_dtypes["target_dtype"] = ar.get_dtype_name(target.tensors[0].data)
            density_dtypes["operator_dtypes"] = tuple(ar.get_dtype_name(op.tensors[0].data) for op in operators)
            if replica_target is not None:
                density_dtypes["replica_dtype"] = ar.get_dtype_name(replica_target.tensors[0].data)

        def make_parts(shell, path=None):
            return _loss_parts(
                shell, target_skeleton, operator_skeletons, patches, refine_patches, optimize, local_first,
                density_constrained, constraint_count, density_mpo, read_densities, unpack_replica_target,
                individual_density_bounds=individual_density_bounds,
                refine_fidelity=refine_fidelity,
                overlap_path=path,
                report_observable_errors=record_terms,
                **density_dtypes,
            )

        cached = self._loss_layouts.get(layout)
        reused = cached is not None
        if reused:
            self._loss_layouts.move_to_end(layout)
            (parts, loss, local_error, refine_loss, refine_score, constraint_losses,
             compiled_parts, traces, kernel, patch_kernel, jax_evaluators) = cached
        else:
            parts, loss, local_error, refine_loss, refine_score, constraint_losses = make_parts(skeleton, overlap_path)
            compiled_parts = None
            traces = {}
            jax_evaluators = {}
            kernel = (_global_fidelity_kernel(skeleton, target_skeleton, optimize)
                      if approximate_curvature and global_enabled and not (density_mpo or refine_patches) else None)
            patch_kernel = None
            if kernel is not None and local_first and patches and all(
                prod(guess.ind_size(guess.site_ind(i)) for i in patch) ** 2 <= _RDM_RESIDUAL_BLOCK_ELEMENTS
                for patch in patches
            ):
                patch_kernel = _rdm_kernel(skeleton, patches, optimize, read_densities)
            if backend == "jax" and (compiled_readout or to_solver is not None):
                compiled_parts = jax.jit(lambda params, *args: jax.numpy.stack(parts(params, *args)))
            self._loss_layouts[layout] = (parts, loss, local_error, refine_loss, refine_score,
                                          constraint_losses, compiled_parts, traces, kernel, patch_kernel, jax_evaluators)
            if len(self._loss_layouts) > self.layout_cache_size:
                self._loss_layouts.popitem(last=False)
        data = (target_params, operator_params, target_norm, patch_data, target_values,
                density_weight, weights, bounds, global_weight)

        def total(terms):
            return global_weight * terms[0] + density_weight * terms[1] + terms[2]

        def bind_trace(function, *, params=initial, key=None):
            key = function if key is None else key
            signature = tuple((type(x), getattr(x, "shape", ()), getattr(x, "dtype", None), getattr(x, "device", None))
                              for x in ar.tree_iter((params, data)))
            cached_signature, bind = traces.get(key, (None, None))
            if signature != cached_signature:
                bind = _trace_replica_loss(function, params, data)
                traces[key] = signature, bind
            return bind(data)

        traced_parts = None
        if trace_torch_loss and self.n_steps and not (bounds or local_first):
            def packed_parts(params, *arguments):
                terms = parts(params, *arguments)
                # Pack the terms into one output and cast absent terms to the norm's dtype.
                unit = terms[3].to(ar.get_lib_fn("torch", "ones_like"))
                return ar.do("stack", tuple(term if hasattr(term, "shape") else unit * term for term in terms))

            traced_parts = bind_trace(packed_parts, key=parts)

        def evaluate(params):
            if traced_parts is not None:
                return tuple(traced_parts(params).detach().tolist())
            if compiled_parts is not None and (compile_on_first_fit or reused or rdm_targets is not None):
                return tuple(jax.device_get(compiled_parts(params, *data)).tolist())
            return tuple(map(to_float, parts(params, *data)))

        def expectation_errors(terms):
            return terms[4:4 + constraint_count]

        def per_patch_errors(terms):
            start = 4 + constraint_count
            return terms[start:start + len(patches)]

        def feasible(terms):
            errors = expectation_errors(terms)
            if individual_density_bounds:
                errors = (*per_patch_errors(terms), *errors)
            elif density_constrained:
                errors = (terms[1], *errors)
            return all(error <= bound for error, bound in zip(errors, bounds))

        start = evaluate(initial)
        if not all(map(isfinite, start)) or start[3] <= 0:
            raise FloatingPointError("The DMT fit initial guess has invalid norm or loss.")
        iteration_terms = []

        def record(step, terms):
            iteration_terms.append(dict(
                iteration=step, E_global=terms[0] if global_enabled else None,
                E_RDM=terms[1] if patches else None, E_mpo=tuple(terms[-len(weights):]) if weights else (),
                weighted_global=global_weight * terms[0], weighted_RDM=density_weight * terms[1],
                weighted_mpo=terms[2], loss=total(terms),
            ))

        if record_terms:
            record(0, start)
        result, end, history = guess, start, []
        result_center = center_site
        solver_reason = None
        local_terms, local_arrays = start, initial
        constrained = bool(bounds)
        if dmrg_tolerances is not None and self.n_steps and (patches or global_enabled or operators):
            def evaluate_sweep(candidate):
                arrays, shell = qtn.pack(candidate)
                if _network_layout(candidate) == guess_layout:
                    return evaluate(arrays)
                # Canonicalization can remove redundant virtual dimensions.
                # Evaluate that layout instead of unpacking it into the seed.
                return tuple(map(to_float, make_parts(shell)[0](arrays, *data)))

            result, end, history, solver_reason = _run_joint_sweeps(
                guess, target if global_enabled else None, normalization, patches, target_densities,
                optimize=optimize, n_sweeps=self.n_steps, density_weight=density_weight,
                global_weight=global_weight if global_enabled else 0., ftol=dmrg_tolerances[0], gtol=dmrg_tolerances[1],
                evaluate=evaluate_sweep, start=start, density_mpo=density_mpo,
                observables=tuple(zip(operators, weights, target_values)), replica_targets=replica_sweep_targets,
            )
            if history:
                result_center = result.L - 1 if len(history) % 2 else 0
        elif self.n_steps and (patches or operators or global_enabled) and (not constrained or not feasible(start)):
            # Callers can replace solver options between fits on the same layout.
            if traced_parts is not None:
                def objective(params):
                    return total(traced_parts(params))
            elif trace_torch_loss:
                objective = bind_trace(loss)
            else:
                objective = _LossWithData(loss, data, jax_evaluators,
                                          iteration_callback=record if record_terms else None)
            solve = GradientOptimizer(
                solver=solver, options=_with_fit_tolerances(self.solver_options),
                n_steps=self.n_steps,
            ).run(params_init=initial, loss_fn=objective)
            arrays, history, solver_reason = solve.params, solve.history, solve.convergence_reason
            terms = evaluate(arrays)
            valid = all(map(isfinite, terms)) and terms[3] > 0
            if constrained:
                if valid and feasible(terms):
                    local_arrays, end = _recover_global_fit(arrays, terms, initial, start, evaluate, feasible,
                                                            global_weight)
                else:
                    end = terms
            elif local_first:
                if valid and terms[1] < start[1]:
                    local_terms, local_arrays = terms, arrays
            elif valid and total(terms) <= total(start):
                result, end = qtn.unpack(arrays, skeleton), terms
                result_center = None
        if constrained and not (all(map(isfinite, end)) and end[3] > 0 and feasible(end)):
            errors = tuple(sqrt(error) if error >= 0 else float("nan") for error in expectation_errors(end))
            patch_error = max(per_patch_errors(end)) if individual_density_bounds else end[1]
            raise RuntimeError(f"The DMT solver found no feasible fit. Patch error={patch_error:.6g}, "
                               f"expectation errors={errors}.")
        if local_first or constrained:
            has_refine_objective = global_enabled or bool(refine_patches or weights)
            if local_first:
                limit = local_terms[1] * (1 + self.local_slack)
                refine_steps = self.n_steps if self.refine_steps is None else self.refine_steps
                refine_bounds = ((_LossWithData(local_error, data), limit),)
            else:
                local_terms = end
                refine_steps = self.n_steps
                refine_bounds = tuple((_LossWithData(fn, data), bound) for fn, bound in zip(constraint_losses, bounds))
            final, end = local_arrays, local_terms
            refine_history, refine_reason, refinement_solver = [], None, None
            result = guess if local_arrays is initial else qtn.unpack(local_arrays, skeleton)
            if center_site is not None and result is not guess:
                result.canonicalize_(center_site, cur_orthog=None)
                local_arrays = final = result.get_params()
            result_center = center_site
            if refine_steps and has_refine_objective and refine_score(end, global_weight) > 0.:
                method = "trust-constr" if self.refine_solver == "auto" and constrained else self.refine_solver
                curvature = patch_curvature = None
                if method == "gauss-newton":
                    if kernel is None or weights:
                        raise ValueError("Gauss-Newton refinement requires pure MPS global infidelity "
                                         "as the sole refinement objective.")
                    curvature = _LossWithData(kernel, (target_params, target_norm, global_weight))
                    if patch_kernel is not None:
                        patch_curvature = _LossWithData(patch_kernel, ())

                def prepare_nlopt():
                    objective = bind_trace(refine_loss, params=local_arrays)
                    constraint = bind_trace(local_error, params=local_arrays)
                    return objective, ((constraint, refine_bounds[0][1]),)

                arrays, refine_history, refine_reason, refinement_solver = _refine_density_fit(
                    local_arrays, _LossWithData(refine_loss, data), refine_bounds, n_steps=refine_steps, method=method,
                    gauss_newton=curvature, rdm_gauss_newton=patch_curvature,
                    prepare_nlopt=prepare_nlopt if trace_nlopt and refine_steps > 1 else None,
                    options=self.refine_solver_options,
                )
                terms = evaluate(arrays)
                if (all(map(isfinite, terms)) and terms[3] > 0
                        and (terms[1] <= limit if local_first else feasible(terms))
                        and refine_score(terms, global_weight) < refine_score(end, global_weight)):
                    final, end = arrays, terms
                    result = qtn.unpack(final, skeleton)
                    result_center = None
        if center_site is None:
            core, normalization = result[0], end[3]
        else:
            result.canonicalize_(center_site, cur_orthog=result_center)
            core = result[center_site]
            normalization = end[3] if density_mpo else ar.do("linalg.norm", core.data)
        core.modify(data=core.data / normalization, left_inds=None)
        if self.fixed_bond_layout:
            result.permute_arrays("lrp")
        info = {
            "initial_loss": total(start),
            "loss": total(end),
            "initial_density_error": start[1],
            "density_error": end[1],
            "initial_observable_error": start[2],
            "observable_error": end[2],
            "history": history,
            "solver_reason": solver_reason,
            "reused_loss_layout": reused,
            "reused_target_layout": reuse_target,
            "reused_planned_overlap_path": overlap_path is not None,
            "warmup_density_errors": warmup_errors,
        }
        if center_site is not None:
            info["center_site"] = center_site
        if record_terms:
            info["iteration_terms"] = iteration_terms
        if reference_accuracy is not None:
            info["reference_accuracy"] = reference_accuracy
        if global_enabled:
            if density_mpo:
                info.update(initial_hilbert_schmidt_error=start[0], hilbert_schmidt_error=end[0])
                if refine_fidelity:
                    info.update(initial_hilbert_schmidt_fidelity=1 - start[-1],
                                local_reference_hilbert_schmidt_fidelity=1 - local_terms[-1],
                                hilbert_schmidt_fidelity=1 - end[-1])
            else:
                info.update(initial_fidelity=1 - start[0], fidelity=1 - end[0])
        if local_first or constrained:
            info.update(refinement_accepted=final is not local_arrays,
                        refinement_history=refine_history,
                        refinement_solver=refinement_solver,
                        refinement_solver_reason=refine_reason)
            if has_refine_objective:
                info.update(local_reference_refinement_error=refine_score(local_terms, global_weight),
                            refinement_error=refine_score(end, global_weight))
        if local_first:
            if global_enabled:
                if density_mpo:
                    info["local_reference_hilbert_schmidt_error"] = local_terms[0]
                else:
                    info["local_reference_fidelity"] = 1 - local_terms[0]
            info.update(local_reference_density_error=local_terms[1], local_density_limit=limit)
        if constrained:
            info.update(constraints_met=True, expectation_errors=tuple(sqrt(error) for error in expectation_errors(end)))
        if individual_density_bounds:
            offset = 4 + constraint_count + len(patches)
            info.update(initial_patch_errors=per_patch_errors(start), patch_errors=per_patch_errors(end),
                        initial_observable_errors=tuple(sqrt(error) for error in start[offset:]),
                        observable_errors=tuple(sqrt(error) for error in end[offset:]))
        return result, info


class DensityFit(_DmtFit):
    """Compatibility entry point for stateless DMT fitting."""

    run = _DmtFit.fit_step
