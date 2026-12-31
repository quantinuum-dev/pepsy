"""Project each expanded Hubbard step onto a shared core and bath MPS."""

import autoray as ar
import numpy as np

from pepsy.fitting import FIT
from pepsy.optimizers.mps.native_src import copy_native_fit_state


def _restore_physical_indices(state, target):
    # A fixed-rank sweep can omit an unoccupied charge at an edge.
    # Restore its basis using the target's native index, including any
    # fused basis metadata. The missing amplitudes remain implicit zeros.
    for i in range(target.L):
        src, dst = target[i], state[i]
        index = src.data.indices[src.inds.index(target.site_ind(i))]
        axis = dst.inds.index(state.site_ind(i))
        legs = list(dst.data.indices)
        if legs[axis].chargemap != index.chargemap:
            legs[axis] = index
            dst.modify(data=dst.data.copy_with(indices=tuple(legs)))


def fit_step(target, caps, cutoff, max_sweeps, rtol, depth):
    """Compress a step target and optimize both sides against that same ket."""
    sizes = tuple(target.bond_sizes())
    if all(rank <= cap for rank, cap in zip(sizes, caps, strict=True)):
        return target, dict(
            target_bonds=sizes,
            sweeps=0,
            converged=True,
            reason="within_caps",
            initial_fidelity=1.0,
            fidelity=1.0,
            trace=(),
        )

    # Alternate the Schmidt sweep direction. The seed and target must own
    # distinct graded blocks since FIT updates its working state in place.
    guess = copy_native_fit_state(target)
    end = guess.L - 1
    forward = depth % 2 == 1
    start = 0 if forward else end
    guess.canonicalize_(start, cur_orthog=(0, end))
    norm = guess[start].norm()
    opts = dict(method="svd", cutoff=cutoff, cutoff_mode="rsum2")
    for i in range(end) if forward else reversed(range(end)):
        if forward:
            guess.left_compress_site(i, max_bond=caps[i], **opts)
        else:
            guess.right_compress_site(i + 1, max_bond=caps[i], **opts)
    initial = float(guess[end - start].norm() / norm) ** 2

    # An entire-chain one-site fit holds the Schmidt spaces at their
    # requested sizes while rebuilding overlap environments after updates.
    fit = FIT(
        target,
        p=guess,
        range_int=[0, end],
        contraction_opt="greedy",
        retag=False,
        cutoffs=cutoff,
        inplace=True,
        copy_target=False,
    )
    fit.run_gate(
        n_iter=max_sweeps,
        block_size=1,
        sweep_sequence="LR" if forward else "RL",
        rtol=rtol,
        min_iter=2,
        patience=2,
    )
    # At a terminal canonical center the fitted tensor is the projection
    # of the target onto orthonormal left/right bases. Its squared norm
    # divided by the target norm squared is the normalized fidelity.
    target_norm = float(norm)
    trace = tuple((value / target_norm) ** 2 for value in fit.sweep_norm_trace)
    sample = target[0].data.get_any_array()
    tolerance = max(1e-10, 256 * np.finfo(ar.get_dtype_name(sample)).eps)
    if not (0 < initial <= 1 + tolerance and initial - tolerance <= trace[-1] <= 1 + tolerance):
        raise FloatingPointError("Invalid or decreasing core-bath projection fidelity.")
    center = fit.p[fit.final_center_site]
    center.modify(data=center.data * (norm / fit.final_norm))
    _restore_physical_indices(fit.p, target)
    return fit.p, dict(
        target_bonds=sizes,
        sweeps=fit.iterations_run,
        converged=fit.converged,
        reason=fit.convergence_reason,
        initial_fidelity=initial,
        fidelity=min(1.0, trace[-1]),
        trace=trace,
    )
