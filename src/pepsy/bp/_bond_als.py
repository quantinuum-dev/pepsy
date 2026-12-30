"""Batched ALS for inserting low-rank maps on distinct virtual bonds."""

from collections import defaultdict

import autoray as ar

from . import _backend as be
from .compression import _bp_message_initial_maps


def _transpose(x):
    return be.transpose(x, (0, 2, 1))


def _solve_left(env, weighted, right, rcond):
    """Solve for L with R fixed. Rows of the Gram matrix are bra indices."""
    n, rank, d = right.shape
    partial = be.einsum("nabAB,nkb->naABk", env, right)
    gram = be.einsum("naABk,nKB->nAKak", partial, be.conj(right))
    gram = be.reshape(gram, (n, d * rank, d * rank))
    rhs = be.reshape(weighted @ _transpose(be.conj(right)), (n, d * rank, 1))
    if be.backend(gram) == "torch":
        from ._reduced_torch_batch import _solve

        result, _ = _solve(gram, rhs, rcond)
    else:
        values, vectors = ar.do("linalg.eigh", (gram + _transpose(be.conj(gram))) * .5)
        floor = values[:, -1:] * rcond
        if not be.scalar_bool(ar.do("all", floor > 0)):
            raise ValueError("Patch ALS matrix has no positive support")
        values = ar.do("maximum", values, floor)
        result = vectors @ ((_transpose(be.conj(vectors)) @ rhs) / values[:, :, None])
    return be.reshape(result, (n, d, rank))


def _fit(env, left, right, steps):
    d = env.shape[1]
    eye = be.eye(d, like=env)
    weighted = be.einsum("naaAB->nAB", env)
    rcond = 1e-6 if be.dtype_name(env) in ("float32", "complex64") else 1e-12

    def cost(product):
        delta = product - eye
        residual = be.einsum("nabAB,nab->nAB", env, delta)
        return be.real(be.einsum("nAB,nAB->n", be.conj(delta), residual))

    best_left, best_right = left, right
    initial = lowest = cost(left @ right)
    # Swapping both endpoint pairs gives the right equation with the same
    # conjugation convention. QR only changes the free internal map gauge.
    reverse = be.transpose(env, (0, 2, 1, 4, 3))
    for step in range(steps):
        left = _solve_left(env, weighted, right, rcond)
        left, _ = ar.do("linalg.qr", left)
        rt = _solve_left(reverse, _transpose(weighted), _transpose(left), rcond)
        right = _transpose(rt)
        error = cost(left @ right)
        better = error < lowest
        best_left = ar.do("where", better[:, None, None], left, best_left)
        best_right = ar.do("where", better[:, None, None], right, best_right)
        lowest = ar.do("where", better, error, lowest)
        if step + 1 < steps:
            rt, _ = ar.do("linalg.qr", rt)
            right = _transpose(rt)

    if not be.all_finite(lowest):
        raise ValueError("Nonfinite patch ALS solution")
    # Balance on the retained subspace. Forming the full D x D product
    # would introduce a degenerate null space in the SVD backward pass.
    q, r = ar.do("linalg.qr", best_left)
    u, s, vh = ar.do("linalg.svd", r @ best_right)
    root = ar.do("sqrt", s)
    return (q @ u) * root[:, None, :], vh * root[:, :, None], initial, lowest


def fit_bond_maps(tn, environments, messages, chi, steps, batch_size, *, site_sizes=None,
                  initial_maps=None):
    """Return local maps only. No fit may observe a neighboring projection."""
    groups = defaultdict(list)
    seeds = {}
    for ix, env in environments.items():
        rank = chi
        if initial_maps is not None:
            seeds[ix] = initial_maps[ix]
            rank = seeds[ix][0].shape[1]
        elif messages is not None:
            a, b = (t for t in tn.tensor_map if t in tn.ind_map[ix])
            pair = {(ix, t): messages[ix, t] for t in (a, b)}
            seeds[ix] = _bp_message_initial_maps(
                tn, ix, a, b, pair, None, chi, site_sizes=site_sizes,
            )
            # A leaf's physical dimension can limit the oblique projector
            # even when all uncompressed bonds have the same dimension.
            rank = seeds[ix][0].shape[1]
        groups[env.shape, env.dtype, rank].append(ix)
    maps, costs, sizes = {}, {}, []
    for group in groups.values():
        for start in range(0, len(group), batch_size):
            bonds = group[start:start + batch_size]
            env = ar.do("stack", [environments[ix].data for ix in bonds])
            n, d = env.shape[:2]
            sizes.append(n)
            if not seeds:
                # Batched SU orders the gauge channels by singular value.
                left = ar.do("stack", [be.eye(d, like=env)[:, :chi]] * n)
                right = _transpose(left)
            else:
                pairs = [seeds[ix] for ix in bonds]
                left, right = (ar.do("stack", column) for column in zip(*pairs, strict=True))
            left, right, before, after = _fit(env, left, right, steps)
            maps.update(zip(bonds, zip(left, right, strict=True), strict=True))
            diagnostics = ar.to_numpy(ar.do("stack", (before, after), axis=1)).tolist()
            costs.update(zip(bonds, diagnostics, strict=True))
    return maps, costs, tuple(sizes)
