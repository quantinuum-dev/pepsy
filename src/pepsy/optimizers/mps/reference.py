"""Build a disposable compressed global MPS reference."""

from contextlib import nullcontext
from copy import deepcopy
from math import isfinite

import autoray as ar
import quimb.tensor as qtn

from ..._internal.validation import normalize_integer
from ...backends.config import _ensure_dense_backend_dispatch
from ...operators import FirstDegreeMPO


_ONE_SITE_DMRG_OPTIONS = {"fit_block_size": 1, "fit_init_strategy": "guess-src"}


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
    return MpsOptimizer(owned, gates, chi=max_bond, mode=mode, ind_id=state.site_ind_id,
                        contraction_opt=contraction_opt)


def _reference_context(state):
    if ar.infer_backend(state.tensors[0].data) == "torch":
        import torch

        return torch.no_grad()
    return nullcontext()


def _normalize_reference(state):
    state.exponent = 0.
    norm = float(abs(state.norm()))
    if not isfinite(norm) or norm <= 0:
        raise ValueError("The global reference must have finite positive norm.")
    state.normalize()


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
    if optimizer.mode in {"exact", "exact-batch"}:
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
        _normalize_reference(result)
        if not return_info:
            return result
        final_cap_fidelity = None
        if before_final_cap is not None:
            from ...tensors.observables import tn_fidelity

            fidelity = tn_fidelity(result, before_final_cap, contraction_opt=contraction_opt)
            final_cap_fidelity = min(float(fidelity), 1.)
    events = optimizer.get_norm_events()
    return result, {
        "mode": mode,
        "max_bond": max_bond,
        "local_fidelities": tuple(event["local_fidelity"] for event in events),
        "cumulative_fidelity": events[-1]["cumulative_fidelity"] if events else None,
        "final_cap_fidelity": final_cap_fidelity,
    }


def _build_mps_reference_prefix(state, gates, *, max_bond, mode, contraction_opt, min_local_fidelity,
                                max_batch_infidelity):
    """Replay through the last accepted gate and return the exact gate count."""
    initial_cap_fidelity = None
    cumulative_infidelity = 0.
    if (state.max_bond() or 1) > max_bond:
        state, initial = build_mps_reference(
            state, (), max_bond=max_bond, mode=mode, contraction_opt=contraction_opt, return_info=True,
        )
        initial_cap_fidelity = initial["final_cap_fidelity"]
        if initial_cap_fidelity is not None:
            cumulative_infidelity = 1. - initial_cap_fidelity
            if (not isfinite(initial_cap_fidelity) or initial_cap_fidelity < min_local_fidelity
                    or cumulative_infidelity > max_batch_infidelity):
                raise ValueError("Initial MPS compression exceeds the replay fidelity limits at the reference cap.")

    optimizer = _owned_reference_optimizer(state, (), max_bond, mode, contraction_opt)
    options = {"cutoff": 0.}
    if mode == "dmrg":
        options.update(_ONE_SITE_DMRG_OPTIONS)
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
            gate_fidelity = min(fidelities, default=1.)
            # Accumulate 1 - product(F) directly to retain precision when
            # the batch product is close to one.
            trial_infidelity = cumulative_infidelity
            for fidelity in fidelities:
                trial_infidelity += (1. - trial_infidelity) * (1. - fidelity)
            if gate_fidelity < min_local_fidelity or trial_infidelity > max_batch_infidelity:
                reference = before_gate
                next_gate_fidelity = gate_fidelity
                next_batch_infidelity = trial_infidelity
                break
            local_fidelities.extend(fidelities)
            cumulative_infidelity = trial_infidelity
            accepted += 1
        else:
            reference = optimizer.p
        _normalize_reference(reference)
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
