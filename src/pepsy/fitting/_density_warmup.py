"""Cached, matrix-free one-site RDM steps for DensityFit."""

from functools import cache
from math import isfinite, sqrt

import autoray as ar
import numpy as np
import quimb.tensor as qtn


def _inner(left, right):
    return ar.do("sum", (left.conj() * right).real)


def _right_canonicalize_for_sweep(state, *, density_mpo):
    state.right_canonicalize_()
    if not density_mpo:
        # Updating the core data directly preserves tensor order for packed losses.
        center = state[0]
        center.modify(data=center.data / ar.do("linalg.norm", center.data), left_inds=None)


def _patches_by_site(length, patches, targets):
    by_site = [[] for _ in range(length)]
    for patch, target in zip(patches, targets):
        for site in patch:
            by_site[site].append((patch, target))
    return by_site


class _PatchEnvironments:
    """Frozen window halves with moving and fixed exterior contractions."""

    def __init__(self, state, patches_by_site, optimize, density_mpo, rightward, previous):
        self.state = state
        self.patches_by_site = patches_by_site
        self.optimize = optimize
        self.density_mpo = density_mpo
        self.rightward = rightward
        self.left = [None] * (state.L + 1)
        self.right = [None] * (state.L + 1)
        if previous is not None:
            self.bra_inds = previous.bra_inds
            if rightward:
                self.right = previous.right
            else:
                self.left = previous.left
            return
        self.bra_inds = {} if density_mpo else {ix: qtn.rand_uuid() for ix in state.ind_map}
        if rightward:
            for site in range(state.L - 1, 0, -1):
                self.right[site] = self._contract(*self._layer(site, False), self.right[site + 1])
        else:
            for site in range(state.L - 1):
                self.left[site + 1] = self._contract(self.left[site], *self._layer(site, False))

    def _contract(self, *terms, output_inds=None):
        tensors = tuple(tensor for tensor in terms if tensor is not None)
        if not tensors:
            return None
        return qtn.tensor_contract(*tensors, output_inds=output_inds, optimize=self.optimize,
                                   preserve_tensor=True, drop_tags=True)

    def _bra(self, ket, physical, keep):
        inds = tuple(ix if ix == physical and not keep else self.bra_inds[ix] for ix in ket.inds)
        return qtn.Tensor(ket.data.conj(), inds=inds)

    def _layer(self, site, keep):
        ket = self.state[site]
        physical = self.state.site_ind(site)
        if self.density_mpo:
            if keep:
                return (ket,)
            return (ket.isel({physical: 0}) * sqrt(sqrt(ket.ind_size(physical))),)
        return ket, self._bra(ket, physical, keep)

    def advance(self, site):
        layer = self._layer(site, False)
        if self.rightward:
            self.left[site + 1] = self._contract(self.left[site], *layer)
        else:
            self.right[site] = self._contract(*layer, self.right[site + 1])

    def _half_window(self, boundary, keep, from_left, layer):
        if from_left:
            start = min(keep, default=boundary)
            return self._contract(self.left[start], *(t for i in range(start, boundary) for t in layer(i, i in keep)))
        stop = max(keep, default=boundary - 1) + 1
        return self._contract(*(t for i in range(boundary, stop) for t in layer(i, i in keep)), self.right[stop])

    def _windows(self, site, targets):
        halves = {}
        # A site can occur in many overlapping patch halves. Its cores stay
        # fixed until this update and its line search finish.
        layer = cache(self._layer)
        for patch, target in targets:
            left_open = tuple(sorted(i for i in patch if i < site))
            right_open = tuple(sorted(i for i in patch if i > site))
            left_key, right_key = (True, left_open), (False, right_open)
            if left_key not in halves:
                halves[left_key] = self._half_window(site, left_open, True, layer)
            if right_key not in halves:
                halves[right_key] = self._half_window(site + 1, right_open, False, layer)
            outer = tuple(self.state.site_ind(i) for i in patch)
            if not self.density_mpo:
                outer += tuple(self.bra_inds[ix] for ix in outer)
            if target is not None:
                shape = tuple(self.state.phys_dim(i) for i in patch)
                target = target.reshape(shape if self.density_mpo else shape + shape)
            yield halves[left_key], halves[right_key], outer, target

    def _residuals(self, data, inds, physical, windows):
        ket = qtn.Tensor(data, inds=inds)
        bra = None if self.density_mpo else self._bra(ket, physical, True)
        return tuple(self._contract(left, ket, bra, right, output_inds=outer).data - target
                     for left, right, outer, target in windows)

    def _gradient(self, data, inds, windows, residuals):
        if self.density_mpo:
            ket, output = None, inds
        else:
            ket = qtn.Tensor(data, inds=inds)
            output = tuple(self.bra_inds[ix] for ix in inds)
        # Opening only the varying bra gives the complex gradient direction
        # for a pure state. The other term is its Hermitian conjugate.
        return sum(self._contract(left, ket, qtn.Tensor(residual.conj(), inds=outer), right,
                                  output_inds=output).data
                   for (left, right, outer, _), residual in zip(windows, residuals))

    def _trace_map(self, site, center, physical):
        size = center.ind_size(physical)
        flat = center.data.reshape(-1)
        identity = ar.do("concatenate", (ar.do("ones_like", flat[:1]), ar.do("zeros_like", flat[1:size])))
        identity = qtn.Tensor(identity * sqrt(sqrt(size)), inds=(physical,))
        return self._contract(self.left[site], identity, self.right[site + 1], output_inds=center.inds).data

    def update(self, site):
        targets = self.patches_by_site[site]
        if not targets:
            return
        center = self.state[site]
        physical = self.state.site_ind(site)
        windows = tuple(self._windows(site, targets))
        original = center.data

        if self.density_mpo:
            trace_map = self._trace_map(site, center, physical)
            normal = float(_inner(trace_map, original))
            normal_square = float(_inner(trace_map, trace_map))
            if not isfinite(normal) or normal <= 0 or not isfinite(normal_square) or normal_square <= 0:
                return
            unit = original / normal
        else:
            normal = sqrt(float(_inner(original, original)))
            if not isfinite(normal) or normal <= 0:
                return
            unit = original / normal

        residuals = self._residuals(unit, center.inds, physical, windows)
        error = float(sum(_inner(r, r) for r in residuals))
        if not isfinite(error) or error <= np.finfo(ar.get_dtype_name(unit)).eps**2:
            return
        gradient = self._gradient(unit, center.inds, windows, residuals)
        if self.density_mpo:
            direction = gradient - trace_map * (_inner(trace_map, gradient) / normal_square)
            self._update_mpo(center, physical, windows, residuals, unit, direction, trace_map, error)
        else:
            direction = gradient - unit * _inner(unit, gradient)
            self._update_mps(center, physical, windows, unit, direction, error)

    def _update_mpo(self, center, physical, windows, residuals, unit, direction, trace_map, error):
        # One projected least-squares step. Each map acts through its two
        # cached halves, so the center Jacobian never needs to be formed.
        linear_windows = tuple((left, right, inds, 0) for left, right, inds, _ in windows)
        images = self._residuals(direction, center.inds, physical, linear_windows)
        denominator = float(sum(_inner(image, image) for image in images))
        if not isfinite(denominator) or denominator <= 0:
            return
        numerator = float(sum(_inner(r, image) for r, image in zip(residuals, images)))
        trial = unit - (numerator / denominator) * direction
        trace = float(_inner(trace_map, trial))
        if isfinite(trace) and trace > 0:
            self._accept(center, physical, windows, trial / trace, error)

    def _update_mps(self, center, physical, windows, unit, direction, error):
        magnitude = sqrt(float(_inner(direction, direction)))
        if not isfinite(magnitude) or magnitude <= 0:
            return
        step = min(0.5, 0.25 / magnitude)
        for _ in range(4):
            trial = unit - step * direction
            trial = trial / ar.do("sqrt", _inner(trial, trial))
            if self._accept(center, physical, windows, trial, error):
                return
            step *= 0.5

    def _accept(self, center, physical, windows, trial, error):
        residuals = self._residuals(trial, center.inds, physical, windows)
        if float(sum(_inner(r, r) for r in residuals)) < error:
            center.modify(data=trial, left_inds=None)
            return True
        return False


def _run_one_site_warmup(state, patches, targets, *, optimize, density_mpo, n_sweeps, evaluate):
    """Move a canonical center through an owned candidate with a patch objective."""
    by_site = _patches_by_site(state.L, patches, targets)

    environments = None
    history = [evaluate(state)]
    checkpoint = state.copy()
    _right_canonicalize_for_sweep(state, density_mpo=density_mpo)
    for sweep in range(n_sweeps):
        if sweep:
            checkpoint = state.copy()
        rightward = sweep % 2 == 0
        sites = range(state.L) if rightward else range(state.L - 1, -1, -1)
        move = state.left_canonize_site if rightward else state.right_canonize_site
        environments = _PatchEnvironments(state, by_site, optimize, density_mpo, rightward, environments)
        for site in sites:
            environments.update(site)
            if site != sites[-1]:
                # Pass the full QR remainder into the next center so every
                # descent step starts from the current represented state.
                move(site)
                environments.advance(site)
        error = evaluate(state)
        if not isfinite(error) or error > history[-1]:
            return checkpoint, history
        history.append(error)
    return state, history
