"""Weighted complex sample-space TDVP with a shared root solve."""

from time import perf_counter

import numpy as np

from ._analytic_regularization import gauge_scale, select_shift, spectral_solver, validation_scores


def parallel(comm, operation, *, root=False):
    """Finish local work before entering the next collective, even on error."""
    if comm is None:
        return operation()
    result = error = None
    try:
        if not root or comm.rank == 0:
            result = operation()
    except Exception as exc:
        error = f"rank {comm.rank}: {type(exc).__name__}: {exc}"
    for message in comm.allgather(error):
        if message:
            raise RuntimeError(message)
    return comm.bcast(result, root=0) if root else result


def _loss(prediction, energy, indices):
    if not len(indices):
        return None
    p = prediction[indices]
    target = -1j * energy[indices]
    target -= target.mean()
    norm = np.linalg.norm(target)
    error = np.linalg.norm(p - p.mean() - target)
    return float(error / norm if norm else error)


def solve(
    model,
    strings,
    occupied,
    energies,
    counts,
    validation,
    heldout,
    shifts,
    prior,
    tolerance,
    *,
    parameters,
    policy,
    validation_chains,
    step_size,
):
    """Expand the occupied slices once, and share the Gram across shifts."""
    start = perf_counter()
    if not np.isfinite(energies).all():
        raise FloatingPointError("Nonfinite local energy in TDVP fit")
    train = np.flatnonzero(counts)
    weights = counts[train] / counts.sum()
    e = energies[train]
    rhs = -1j * np.sqrt(weights) * (e - weights @ e)
    comm = model.comm if model.device == "cpu" and model.size > 1 else None
    sigma = policy.validation_sigma if policy else 0.0
    radius = policy.max_relative_update if policy else None
    scale = None
    metadata = {}
    if policy and policy.gauge_sweeps:
        scale = parallel(
            comm, lambda: gauge_scale(model, parameters, policy.gauge_sweeps), root=True
        )
        metadata.update(gauge_scale_min=float(scale.min()), gauge_scale_max=float(scale.max()))
        if prior is not None:
            prior = scale * prior
    if radius is not None:
        parameter_norm = np.linalg.norm(parameters if scale is None else scale * parameters)
        if not np.isfinite(parameter_norm) or not parameter_norm:
            raise FloatingPointError("Invalid parameter norm for the update constraint")
    if model.device == "cpu":
        factorization_error = np.linalg.LinAlgError
        array = np.asarray
        host = np.asarray

        def synchronize():
            pass

        try:
            from scipy.linalg import cho_factor, cho_solve
            from scipy.linalg.blas import zherk
        except ImportError:
            cholesky = np.linalg.solve

            def kernel(a):
                return a @ a.conj().T
        else:

            def kernel(a):
                # Only the upper triangle is read by cho_factor.
                if not a.shape[1]:
                    return np.zeros((len(a), len(a)), complex)
                return zherk(1.0, a)

            def cholesky(gram, rhs):
                return cho_solve(cho_factor(gram), rhs)
    else:
        import torch

        factorization_error = torch.linalg.LinAlgError

        def array(a):
            return torch.as_tensor(a, device=model.device)

        def host(a):
            return a.detach().cpu().numpy()

        def synchronize():
            torch.cuda.synchronize(model.device)

        def cholesky(gram, rhs):
            return torch.cholesky_solve(rhs[:, None], torch.linalg.cholesky(gram))[:, 0]

        def kernel(a):
            return a @ a.conj().T

    # Physical index is fastest. Work in complex coordinates, equivalent to
    # the doubled real linear system for the frozen-environment derivative.
    site = np.repeat(np.arange(model.n_sites), list(model.sizes.values()))
    local_scale = scale
    if comm is not None:
        # Each rank has all columns for its local strings. Redistribute once
        # so it forms the Gram contribution for a disjoint parameter block.
        site = np.array_split(site, comm.size)[comm.rank]
        parts = [np.ascontiguousarray(a) for a in np.array_split(occupied, comm.size, axis=1)]
        occupied = np.concatenate(comm.alltoall(parts))
        del parts
        if prior is not None:
            prior = np.array_split(prior.reshape(-1, 2), comm.size)[comm.rank].ravel()
        if scale is not None:
            local_scale = np.array_split(scale.reshape(-1, 2), comm.size)[comm.rank].ravel()
    slices = array(occupied)
    mask = array(strings < 0)[:, array(site)]
    if model.device == "cpu":
        design = np.zeros((len(strings), occupied.shape[1], 2), complex)
    else:
        design = slices.new_zeros((len(strings), occupied.shape[1], 2))
    design[:, :, 0] = slices * ~mask
    design[:, :, 1] = slices * mask
    del slices, mask
    design = design.reshape(len(strings), -1)
    if local_scale is not None:
        # Transform columns only. Sampling, compression and reported updates
        # all remain in the original PEPS coordinates.
        design /= array(local_scale)
    w = array(weights.astype(complex))
    centered = design[array(train)]
    centered -= w @ centered
    centered *= array(np.sqrt(weights))[:, None]
    y = array(rhs)
    if prior is not None:
        # Ridge about a reference velocity amounts to fitting its residual.
        # The evaluation and the solve audit still use the original target.
        prior = array(prior)
        prediction = centered @ prior
        if comm is not None:
            total = np.empty_like(prediction)
            comm.Allreduce(prediction, total)
            prediction = total
        y = y - prediction
    gram = parallel(comm, lambda: kernel(centered))
    if comm is not None:
        total = np.empty(gram.shape, complex) if comm.rank == 0 else None
        comm.Reduce(np.ascontiguousarray(gram), total, root=0)
        gram = total
    synchronize()
    gram_seconds = perf_counter() - start
    start = perf_counter()
    losses = []
    velocities = []
    rejected = []
    scores = []
    spectral = None
    audit_rhs = rhs
    if policy and policy.svd_rcond is not None:

        def prepare_spectrum():
            nonlocal spectral
            spectral, discarded, stats = spectral_solver(gram, y, policy.svd_rcond, host)
            return discarded, stats

        # Keep eigenvectors on rank zero. Broadcast only the residual target
        # and diagnostics, then the dual vector for each candidate shift.
        discarded, stats = parallel(comm, prepare_spectrum, root=True)
        audit_rhs = rhs - discarded
        metadata["spectrum"] = stats

    def shifted_solve(shift):
        if spectral is not None:
            return spectral(shift)
        regularized = gram.clone() if model.device != "cpu" else gram.copy()
        if model.device == "cpu":
            regularized.flat[:: len(train) + 1] += shift
        else:
            regularized.diagonal().add_(shift)
        try:
            return cholesky(regularized, y)
        except factorization_error:
            # A shift below roundoff can leave a singular Gram. Broadcast
            # failure before any rank starts the next velocity reduction.
            return None

    for shift in shifts:
        dual = parallel(comm, lambda: shifted_solve(shift), root=True)
        if dual is None:
            rejected.append(dict(shift=shift, reason="factorization"))
            continue
        v = centered.conj().T @ dual
        if prior is not None:
            v += prior
        pred = host(design @ v)
        if comm is not None:
            v = np.concatenate(comm.allgather(v))
            total = np.empty_like(pred)
            comm.Allreduce(pred, total)
            pred = total
        # Check the adjoint and centering as well as the linear solve.
        fitted = (pred[train] - weights @ pred[train]) * np.sqrt(weights)
        residual = np.linalg.norm(fitted + shift * host(dual) - audit_rhs)
        denom = np.linalg.norm(rhs)
        relative = float(residual / denom if denom else residual)
        balanced = host(v)
        velocity = balanced if scale is None else balanced / scale
        if (
            not np.isfinite(velocity).all()
            or not np.isfinite(pred).all()
            or not np.isfinite(relative)
        ):
            rejected.append(dict(shift=shift, reason="nonfinite solution"))
            continue
        if tolerance is not None and relative > tolerance:
            rejected.append(dict(shift=shift, reason="solve residual", solve_residual=relative))
            continue
        update = {}
        if radius is not None:
            size = float(step_size * np.linalg.norm(balanced) / parameter_norm)
            if not np.isfinite(size):
                rejected.append(dict(shift=shift, reason="nonfinite relative update"))
                continue
            if size > radius:
                rejected.append(dict(shift=shift, reason="update radius", relative_update=size))
                continue
            update["relative_update"] = size
        if sigma:
            scores.append(validation_scores(pred, energies, validation, validation_chains))
        diagnostics = dict(
            **update,
            shift=shift,
            solve_residual=relative,
            train_error=float(
                np.linalg.norm(fitted - rhs) / denom if denom else np.linalg.norm(fitted)
            ),
            validation_error=_loss(pred, energies, validation),
            heldout_error=_loss(pred, energies, heldout),
            unseen_error=_loss(pred, energies, heldout[counts[heldout] == 0]),
            velocity_norm=float(np.linalg.norm(velocity)),
        )
        # A nonfinite report cannot be logged or used for validation. Abort
        # the stage instead of allowing test-chain values to select a shift.
        if not all(np.isfinite(v) for v in diagnostics.values() if v is not None):
            raise FloatingPointError("Nonfinite TDVP diagnostics")
        velocities.append(velocity)
        losses.append(diagnostics)
    if not losses:
        raise FloatingPointError(f"No usable TDVP shift: {rejected}")
    # Never tune on the independent test chains.
    best = select_shift(losses, scores, sigma)
    synchronize()
    return velocities[best], dict(
        **losses[best],
        **metadata,
        candidates=losses,
        rejected_shifts=rejected,
        gram_seconds=gram_seconds,
        solve_seconds=perf_counter() - start,
        device=model.device,
        unique_train=len(train),
        unseen_samples=int((counts[heldout] == 0).sum()),
    )
