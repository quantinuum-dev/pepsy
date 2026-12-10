"""One-site joint RDM and global-overlap sweeps for pure MPS DensityFit."""

from math import isfinite, sqrt

import autoray as ar
import quimb.tensor as qtn

from ._density_warmup import _inner, _PatchEnvironments, _patches_by_site


class _OverlapEnvironments:
    """Contract the fixed bra target and the moving ket outside the center."""

    def __init__(self, state, layers, optimize, rightward, previous):
        self.state = state
        self.layers = layers
        self.optimize = optimize
        self.rightward = rightward
        self.left = [None] * (state.L + 1)
        self.right = [None] * (state.L + 1)
        if previous is not None:
            if rightward:
                self.right = previous.right
            else:
                self.left = previous.left
        elif rightward:
            for site in range(state.L - 1, 0, -1):
                self.right[site] = self._cross(site, self.right[site + 1])
        else:
            for site in range(state.L - 1):
                self.left[site + 1] = self._cross(site, self.left[site])

    def _cross(self, site, exterior):
        layers = (self.state[site], *self.layers[site])
        if exterior is not None:
            layers += (exterior,)
        return qtn.tensor_contract(*layers, optimize=self.optimize, preserve_tensor=True, drop_tags=True)

    def advance(self, site):
        if self.rightward:
            self.left[site + 1] = self._cross(site, self.left[site])
        else:
            self.right[site] = self._cross(site, self.right[site + 1])

    def effective(self, site):
        boundary = (t for t in (self.left[site], self.right[site + 1]) if t is not None)
        return qtn.tensor_contract(
            *self.layers[site], *boundary, output_inds=self.state[site].inds,
            optimize=self.optimize, preserve_tensor=True, drop_tags=True,
        ).data


def _overlap_layers(state, target, target_norm):
    # Keep W @ psi layered. Only the moving boundary contracts the target
    # cores with the candidate, so the uncompressed MPS is never built.
    bra = target.as_network().conj(mangle_inner=True, output_inds=state.outer_inds())
    first = bra.tensors[0]
    first.modify(data=first.data / sqrt(target_norm))
    return tuple(tuple(bra.select_tensors(tag)) for tag in state.site_tags)


def _step_center(state, site, patch_env, overlap_env, patch_weight, global_weight, gtol, damping):
    center = state[site]
    physical = state.site_ind(site)
    normal = sqrt(float(_inner(center.data, center.data)))
    if not isfinite(normal) or normal <= 0.:
        return False, float("inf")
    unit = center.data / normal
    windows = tuple(patch_env._windows(site, patch_env.patches_by_site[site])) if patch_env else ()
    overlap = overlap_env.effective(site) if overlap_env else None

    def local_terms(data):
        residuals = patch_env._residuals(data, center.inds, physical, windows) if windows else ()
        amplitude = ar.do("sum", overlap * data) if overlap is not None else 0.
        value = patch_weight * sum(_inner(r, r) for r in residuals) - global_weight * abs(amplitude)**2
        return value, residuals, amplitude

    value, residuals, amplitude = local_terms(unit)
    error = float(value)
    if not isfinite(error):
        return False, float("inf")
    # The RDM term depends on the center and its conjugate. Its Wirtinger
    # gradient has twice the contribution of the opened bra contraction.
    gradient = 2 * patch_weight * patch_env._gradient(unit, center.inds, windows, residuals) if windows else 0.
    if overlap is not None:
        gradient = gradient - global_weight * amplitude * overlap.conj()
    if not windows and overlap is None:
        return False, 0.
    direction = gradient - unit * _inner(unit, gradient)
    magnitude = sqrt(float(_inner(direction, direction)))
    if not isfinite(magnitude) or magnitude <= gtol:
        return False, magnitude

    step = damping * min(1., .25 / magnitude)
    for _ in range(5):
        trial = unit - step * direction
        trial = trial / ar.do("sqrt", _inner(trial, trial))
        if float(local_terms(trial)[0]) < error:
            center.modify(data=trial, left_inds=None)
            return True, magnitude
        step *= .5
    return False, magnitude


def _run_joint_sweeps(state, target, target_norm, patches, targets, *, optimize, n_sweeps,
                      density_weight, global_weight, ftol, gtol, evaluate, start):
    """Keep only sweeps that improve the full weighted objective."""
    layers = None if target is None else _overlap_layers(state, target, target_norm)
    by_site = _patches_by_site(state.L, patches, targets)
    patch_weight = density_weight / max(1, len(patches))

    def total(terms):
        return density_weight * terms[1] + global_weight * terms[0]

    best, terms, history = state, start, []
    state = state.copy()
    state.right_canonicalize_()
    previous_patch = previous_overlap = None
    for sweep in range(n_sweeps):
        rightward = sweep % 2 == 0
        sites = range(state.L) if rightward else range(state.L - 1, -1, -1)
        loss = total(terms)
        # Reuse the accepted fixed side across both direction changes and
        # retries. Only moving boundaries are written during each attempt.
        for damping in (1., .25, .0625):
            trial = state.copy()
            patch_env = (_PatchEnvironments(trial, by_site, optimize, False, rightward, previous_patch)
                         if patches else None)
            overlap_env = (_OverlapEnvironments(trial, layers, optimize, rightward, previous_overlap)
                           if layers is not None else None)
            move = trial.left_canonize_site if rightward else trial.right_canonize_site
            updated = False
            peak_gradient = 0.
            for site in sites:
                changed, grad = _step_center(
                    trial, site, patch_env, overlap_env, patch_weight, global_weight, gtol, damping,
                )
                updated |= changed
                peak_gradient = max(peak_gradient, grad if isfinite(grad) else float("inf"))
                if site != sites[-1]:
                    move(site)
                    if patch_env is not None:
                        patch_env.advance(site)
                    if overlap_env is not None:
                        overlap_env.advance(site)
            if not updated:
                reason = "gtol" if peak_gradient <= gtol else "no_local_step"
                return best, terms, history, reason
            candidate_terms = evaluate(trial)
            candidate_loss = total(candidate_terms)
            if all(map(isfinite, candidate_terms)) and candidate_terms[3] > 0 and candidate_loss <= loss:
                break
        else:
            return best, terms, history, "sweep_rejected"
        state = best = trial
        terms = candidate_terms
        previous_patch, previous_overlap = patch_env, overlap_env
        history.append(candidate_loss)
        if ftol > 0. and loss - candidate_loss <= ftol * max(1., abs(loss), abs(candidate_loss)):
            return best, terms, history, "ftol"
    return best, terms, history, "max_sweeps"
