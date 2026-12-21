"""Build a disposable compressed global MPS reference."""

from contextlib import nullcontext
from copy import deepcopy
from math import isfinite

import autoray as ar
import numpy as np
import quimb.tensor as qtn

from ..._internal.validation import normalize_integer
from ...backends.config import _ensure_dense_backend_dispatch
from ...operators import FirstDegreeMPO
from ...tensors.observables import tn_fidelity
from ._modes import EXACT_MODES


_ONE_SITE_DMRG_OPTIONS = {"fit_block_size": 1, "fit_init_strategy": "guess-src"}
_DOUBLE_EPS = float(np.finfo(np.float64).eps)


def _owned_reference_optimizer(state, gates, max_bond, mode, contraction_opt):
    from .optimizer import MpsOptimizer

    owned = state.copy()
    # Detach before copying because Torch tensors with grad_fn do not support
    # deepcopy. Replay owns its arrays and does not track derivatives.
    owned.apply_to_arrays(lambda array: array.detach().clone() if ar.infer_backend(array) == "torch"
                          else deepcopy(array))
    # Positive network scale cancels in a normalized reference and can
    # otherwise overflow norm diagnostics.
    owned.exponent = 0.
    _ensure_dense_backend_dispatch(ar.infer_backend(owned.tensors[0].data))
    optimizer = MpsOptimizer(owned, gates, chi=max_bond, mode=mode, ind_id=state.site_ind_id,
                             contraction_opt=contraction_opt)
    if optimizer.info_c and optimizer.backend in {"numpy", "cupy"}:
        # The isometry scan can accept a slightly rescaled core and bias the
        # starting norm. Establish the center by a full sweep for either replay path.
        optimizer.info_c["cur_orthog"] = None
        optimizer._ensure_tracked_center()
    return optimizer


def _reference_context(state):
    if ar.infer_backend(state.tensors[0].data) == "torch":
        import torch

        return torch.no_grad()
    return nullcontext()


def _normalize_reference(state, contraction_opt):
    state.exponent = 0.
    norm = abs(state.norm(optimize=contraction_opt))
    value = float(norm)
    if not isfinite(value) or value <= 0:
        raise ValueError("The global reference must have finite positive norm.")
    # Reuse the validated norm so Quimb does not contract it again with its own planner.
    last = state[-1]
    last.modify(data=last.data / norm)


def _reference_overlap_fidelity(candidate, target, optimize, *, roundoff):
    """Resolve small losses from normalized overlaps of diagnostic copies."""
    sample = candidate.tensors[0].data
    dtype = np.result_type(ar.get_dtype_name(sample), ar.get_dtype_name(target.tensors[0].data), np.float64).name
    context = nullcontext()
    if ar.infer_backend(sample) == "jax":
        import jax

        if not jax.config.x64_enabled:
            enable_x64 = getattr(jax, "enable_x64", None)
            if enable_x64 is None:
                from jax.experimental import enable_x64
            context = enable_x64()

    # Metal lacks double precision. Only the diagnostic copies move to the host.
    host_overlap = getattr(getattr(sample, "device", None), "type", None) == "mps"

    def promote(array):
        if host_overlap:
            return np.asarray(ar.to_numpy(array), dtype=dtype)
        return ar.astype(array, dtype)

    with context:
        candidate, target = candidate.copy(), target.copy()
        candidate.apply_to_arrays(promote)
        target.apply_to_arrays(promote)
        fidelity = float(tn_fidelity(candidate, target, contraction_opt=optimize))
    if not isfinite(fidelity):
        raise FloatingPointError("MPS replay overlap produced an invalid fidelity.")
    # State-vector roundoff enters the overlap loss quadratically. Keep only
    # that resolution and the rounding of the double-precision contractions.
    resolution = max(roundoff**2, 16 * _DOUBLE_EPS)
    return 1. if 1. - fidelity <= resolution else fidelity


def build_mps_reference(state, gates=None, *, mpo=None, max_bond, mode=None,
                        contraction_opt="auto-hq", run_options=None, return_info=False):
    """Replay gates or apply an MPO on an owned MPS at ``max_bond``.

    The normalized result is a fixed approximate reference for DensityFit.
    Gate streams use MpsOptimizer's payload conventions for deterministic
    gates and sub-MPOs. Replay preserves the input state and operators.

    Gate replay defaults to one-site ``"dmrg"`` with ``"guess-src"``
    initialization. An explicit ``mpo=`` defaults to ``"direct"``. Use
    ``mode`` and ``run_options`` to select another replay policy.
    With ``return_info=True``, also return the retained-norm fidelities
    from the replay and the overlap fidelity of any final cap compression.
    """
    max_bond = normalize_integer(max_bond, name="max_bond")
    if max_bond < 1 or (gates is None) == (mpo is None):
        raise ValueError("Supply exactly one of gates or mpo and a positive max_bond.")
    if not isinstance(state, qtn.MatrixProductState) or state.cyclic or state.isfermionic():
        raise TypeError("The reference requires an open-boundary bosonic MPS.")
    if mode is None:
        mode = "dmrg" if mpo is None else "direct"
    if mpo is not None:
        mpo = mpo.to_mpo() if isinstance(mpo, FirstDegreeMPO) else mpo
        gates = [("submpo", mpo, tuple(range(state.L)))]
    optimizer = _owned_reference_optimizer(state, gates, max_bond, mode, contraction_opt)
    # Control events can change the Hilbert space or sample a trajectory and
    # therefore cannot define this deterministic global reference.
    if optimizer.has_trajectory_events or any(kind not in {"gate", "submpo"} for kind in optimizer.event_types):
        raise ValueError("A global reference accepts deterministic gates and MPOs, not control events.")
    if optimizer.mode in EXACT_MODES:
        raise ValueError("A compressed MPS reference requires an MPS replay mode.")
    options = dict(_ONE_SITE_DMRG_OPTIONS) if mode == "dmrg" else {}
    options.update(run_options or {})
    if any(key in options for key in ("shots", "error_model", "layout", "use_layout_finder", "mode")):
        raise ValueError("Reference run_options cannot change mode, layout, or trajectory settings.")
    before_final_cap = None
    with _reference_context(state):
        optimizer.run(**options)
        if optimizer.mode == "perm":
            optimizer.restore_qubit_order()
        result = optimizer.p
        # Empty streams and a routing restore can leave an initial rank above
        # the requested cap. Enforce the cap on the final state too.
        if result.L > 1 and result.max_bond() > max_bond:
            if return_info:
                before_final_cap = result.copy()
                before_final_cap.exponent = 0.
            result.compress(max_bond=max_bond, cutoff=0.)
        _normalize_reference(result, contraction_opt)
        if not return_info:
            return result
        final_cap_fidelity = None
        if before_final_cap is not None:
            eps = float(np.finfo(ar.get_dtype_name(before_final_cap.tensors[0].data)).eps)
            final_cap_fidelity = _reference_overlap_fidelity(result, before_final_cap, contraction_opt, roundoff=4 * eps)
    events = optimizer.get_norm_events()
    return result, {
        "mode": mode,
        "max_bond": max_bond,
        "local_fidelities": tuple(event["local_fidelity"] for event in events),
        "cumulative_fidelity": events[-1]["cumulative_fidelity"] if events else None,
        "final_cap_fidelity": final_cap_fidelity,
    }


def _build_mps_reference_prefix(state, gates, *, max_bond, mode, contraction_opt, min_local_fidelity,
                                max_batch_infidelity, starting_fidelity=1., min_cumulative_fidelity=None):
    """Replay through the last accepted gate and return the exact gate count."""
    eps = float(np.finfo(ar.get_dtype_name(state.tensors[0].data)).eps)
    initial_cap_fidelity = None
    cumulative_infidelity = 0.
    if (state.max_bond() or 1) > max_bond:
        state, initial = build_mps_reference(
            state, (), max_bond=max_bond, mode=mode, contraction_opt=contraction_opt, return_info=True,
        )
        initial_cap_fidelity = initial["final_cap_fidelity"]
        if initial_cap_fidelity is not None:
            cumulative_infidelity = 1. - initial_cap_fidelity
            if initial_cap_fidelity < min_local_fidelity or cumulative_infidelity > max_batch_infidelity:
                raise ValueError("Initial MPS compression exceeds the replay fidelity limits at the reference cap.")

    optimizer = _owned_reference_optimizer(state, (), max_bond, mode, contraction_opt)
    options = {"cutoff": 0.}
    # Squared norm ratios near one inherit rounding from both norms. One-site
    # DMRG also computes a variational fit before measuring its retained norm.
    roundoff = 4 * eps
    if mode == "dmrg":
        options.update(_ONE_SITE_DMRG_OPTIONS)
        roundoff = 8 * eps
    elif optimizer.backend == "cupy":
        # CUDA direct replay's decompositions and reductions can introduce
        # more drift than the CPU path, even at the full available rank.
        roundoff = 16 * eps
    accepted = 0
    local_fidelities = []
    next_gate_fidelity = None
    next_batch_infidelity = None
    with _reference_context(state):
        for gate in gates:
            # A rejected trial can have changed tensors and their canonical
            # metadata. Keep an independent ket for the accepted prefix.
            before_gate = optimizer.p.copy(deep=True)
            event_start = len(optimizer.norm_events)
            optimizer.set_gates((gate,)).run(**options)
            optimizer._check_deferred_norm_errors()
            fidelities = tuple(optimizer._norm_event_to_host(event)["local_fidelity"]
                               for event in optimizer.norm_events[event_start:])
            if any(value is None or not isfinite(value) for value in fidelities):
                raise FloatingPointError("Adaptive MPS replay produced an invalid compression fidelity.")
            if eps <= _DOUBLE_EPS:
                fidelities = tuple(1. if 1. - value <= roundoff else value for value in fidelities)
            gate_fidelity = min(fidelities, default=1.)
            # Accumulate 1 - product(F) directly to retain precision when
            # the batch product is close to one.
            trial_infidelity = cumulative_infidelity
            for fidelity in fidelities:
                trial_infidelity += (1. - trial_infidelity) * (1. - fidelity)
            if eps > _DOUBLE_EPS and fidelities and (
                1. - gate_fidelity <= roundoff
                or abs(gate_fidelity - min_local_fidelity) <= roundoff
                or abs(trial_infidelity - max_batch_infidelity) <= roundoff
            ):
                # A norm ratio this close to unity or an active limit cannot
                # resolve the decision in single precision. Keep the exact gate
                # action lazy and contract the overlap in double precision.
                if len(gate) == 3:
                    _, submpo, sites = gate
                    target = optimizer._build_lazy_submpo_target(before_gate, submpo, sites)
                else:
                    array, sites = gate
                    target = before_gate.gate(array, sites, contract=False)
                gate_fidelity = _reference_overlap_fidelity(
                    optimizer.p, target, contraction_opt, roundoff=roundoff,
                )
                del target
                fidelities = (gate_fidelity,)
                trial_infidelity = cumulative_infidelity + (1. - cumulative_infidelity) * (1. - gate_fidelity)
            # The DMRG startup phase compares the trajectory product itself
            # so rounding an infidelity budget cannot accept equality.
            at_floor = (min_cumulative_fidelity is not None
                        and starting_fidelity * (1. - trial_infidelity) <= min_cumulative_fidelity)
            if gate_fidelity < min_local_fidelity or trial_infidelity > max_batch_infidelity or at_floor:
                reference = before_gate
                next_gate_fidelity = gate_fidelity
                next_batch_infidelity = trial_infidelity
                break
            local_fidelities.extend(fidelities)
            cumulative_infidelity = trial_infidelity
            accepted += 1
        else:
            reference = optimizer.p
        _normalize_reference(reference, contraction_opt)
    return reference, accepted, {
        "mode": mode,
        "max_bond": max_bond,
        "initial_cap_fidelity": initial_cap_fidelity,
        "local_fidelities": tuple(local_fidelities),
        "cumulative_fidelity": 1. - cumulative_infidelity,
        "cumulative_infidelity": cumulative_infidelity,
        "next_gate_fidelity": next_gate_fidelity,
        "next_batch_infidelity": next_batch_infidelity,
    }
