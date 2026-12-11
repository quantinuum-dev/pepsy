"""Build a disposable compressed global MPS reference."""

from contextlib import nullcontext
from copy import deepcopy
from math import isfinite

import autoray as ar
import quimb.tensor as qtn

from ..._internal.validation import normalize_integer
from ...backends.config import _ensure_dense_backend_dispatch
from ...operators import FirstDegreeMPO


def build_mps_reference(state, gates=None, *, mpo=None, max_bond, mode=None,
                        contraction_opt="auto-hq", run_options=None, return_info=False):
    """Replay gates or apply an MPO on an owned MPS at ``max_bond``.

    The normalized result is a fixed approximate reference for DensityFit.
    Gate streams use MpsOptimizer's payload conventions for deterministic
    gates and sub-MPOs. Replay preserves the input state and operators.

    Gate replay defaults to ``"dmrg"`` with MpsOptimizer's ``"guess-src"``
    initialization. An explicit ``mpo=`` defaults to ``"direct"``. Use
    ``mode`` and ``run_options`` to select another replay policy.
    With ``return_info=True``, also return the retained-norm fidelities
    from the replay and the overlap fidelity of any final cap compression.
    """
    from .optimizer import MpsOptimizer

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
    owned = state.copy()
    # References receive no derivatives. Detaching before copying also handles
    # Torch tensors with grad_fn, which do not support Python's deepcopy.
    owned.apply_to_arrays(lambda array: array.detach().clone() if ar.infer_backend(array) == "torch"
                           else deepcopy(array))
    # The network-wide positive scale cancels in a normalized reference. Drop
    # it before replay so large log10 exponents never overflow diagnostics.
    owned.exponent = 0.
    _ensure_dense_backend_dispatch(ar.infer_backend(owned.tensors[0].data))
    optimizer = MpsOptimizer(owned, gates, chi=max_bond, mode=mode,
                             ind_id=state.site_ind_id, contraction_opt=contraction_opt)
    # Control events can change the Hilbert space or sample a trajectory and
    # therefore cannot define this deterministic global reference.
    if optimizer.has_trajectory_events or any(kind not in {"gate", "submpo"} for kind in optimizer.event_types):
        raise ValueError("A global reference accepts deterministic gates and MPOs, not control events.")
    if optimizer.mode in {"exact", "exact-batch"}:
        raise ValueError("A compressed MPS reference requires an MPS replay mode.")
    options = dict(run_options or {})
    if any(key in options for key in ("shots", "error_model", "layout", "use_layout_finder", "mode")):
        raise ValueError("Reference run_options cannot change mode, layout, or trajectory settings.")
    context = nullcontext()
    if ar.infer_backend(owned.tensors[0].data) == "torch":
        import torch

        context = torch.no_grad()
    before_final_cap = None
    with context:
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
        result.exponent = 0.
        norm = float(abs(result.norm()))
        if not isfinite(norm) or norm <= 0:
            raise ValueError("The global reference must have finite positive norm.")
        result.normalize()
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
