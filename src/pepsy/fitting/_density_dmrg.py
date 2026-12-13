"""One-site joint RDM, global, and observable sweeps for DensityFit."""

from collections import OrderedDict
from functools import cache
from math import isfinite, prod, sqrt

import autoray as ar
import quimb.tensor as qtn

from ._density_objective import _swap_replica_windows
from ._density_patch_batch import _PatchContractions
from ._density_warmup import _inner, _PatchEnvironments, _patches_by_site, _right_canonicalize_for_sweep


_HALF_CACHE_BYTES = 64 << 20


class _SweepPatchEnvironments(_PatchEnvironments):
    """Reuse partially traced windows while moving along a sweep."""

    def __init__(self, state, by_site, optimize, density_mpo, rightward, previous):
        super().__init__(state, by_site, optimize, density_mpo, rightward, previous)
        self._half_cache = OrderedDict()
        self._half_bytes = 0

    def _half_window(self, boundary, keep, from_left, layer):
        traced = self.left if from_left else self.right
        trail = []
        while keep:
            key = (from_left, boundary, keep)
            if key in self._half_cache:
                self._half_cache.move_to_end(key)
                half = self._half_cache[key]
                break
            site = boundary - 1 if from_left else boundary
            keep_site = site == (keep[-1] if from_left else keep[0])
            trail.append((key, site, keep_site))
            boundary += -1 if from_left else 1
            if keep_site:
                keep = keep[:-1] if from_left else keep[1:]
        else:
            half = traced[boundary]

        # An exterior core is fixed for as long as a window containing it
        # can be queried. The cache is cleared when the sweep reverses.
        for key, site, keep_site in reversed(trail):
            factors = layer(site, keep_site)
            half = self._contract(half, *factors) if from_left else self._contract(*factors, half)
            size = half.data.nbytes
            if size <= _HALF_CACHE_BYTES:
                while len(self._half_cache) >= 512 or self._half_bytes + size > _HALF_CACHE_BYTES:
                    _, discarded = self._half_cache.popitem(last=False)
                    self._half_bytes -= discarded.data.nbytes
                self._half_cache[key] = half
                self._half_bytes += size
        return half


class _SweepReplicaEnvironments(_PatchEnvironments):
    """Use traced exterior boundaries and keep patch legs inside replicas."""

    def at_center(self, site):
        targets = self.patches_by_site[site]
        if not targets:
            return None
        bra_tag, ket_center, bra_center = (qtn.rand_uuid() for _ in range(3))

        @cache
        def layer(i):
            ket, bra = self._layer(i, False)
            bra.add_tag(bra_tag)
            if i == site:
                ket = ket.copy()
                ket.add_tag(ket_center)
                bra.add_tag(bra_center)
            return ket, bra

        contractions = []
        for patch, target in targets:
            start, stop = min(patch), max(patch)
            boundary = (tensor for tensor in (self.left[start], self.right[stop + 1]) if tensor is not None)
            tensors = (tensor for i in range(start, stop + 1) for tensor in layer(i))
            window = qtn.TensorNetwork((*tensors, *boundary))
            # The canonical center is normalized at every trial, so the
            # candidate needs no additional norm factor in these windows.
            candidate = window, tuple(self.state.site_ind(i) for i in patch), bra_tag
            purity = _center_replica(candidate, candidate, ket_center, bra_center, copies=2)
            cross = _center_replica(candidate, target, ket_center, bra_center, copies=1)
            contractions.append((purity, cross))

        def evaluate(data, derivative):
            # The target purity is constant over the local line search.
            value = gradient = 0.
            for purity, cross in contractions:
                p = _contract_center_replica(purity, data, self.optimize, derivative)
                c = _contract_center_replica(cross, data, self.optimize, derivative)
                if derivative:
                    # Either bra in the purity gives the same contribution.
                    # Closing the open bra also recovers the scalar value.
                    value += _inner(data, p - 2 * c)
                    gradient += 2 * (p - c)
                else:
                    value += (p - 2 * c).real
            return value, gradient

        return evaluate


class _SweepDensityReplicaEnvironments(_SweepPatchEnvironments):
    """Contract the quadratic patch terms directly on the unit-trace plane."""

    def at_center(self, site):
        targets = self.patches_by_site[site]
        if not targets:
            return None
        center_tag = qtn.rand_uuid()
        center = self.state[site].copy()
        center.add_tag(center_tag)
        purities, crosses = [], []
        boundaries = self._windows(site, ((patch, None) for patch, _ in targets))
        for (left, right, physical, _), (_, target) in zip(boundaries, targets):
            window = qtn.TensorNetwork(tuple(t for t in (left, center, right) if t is not None))
            candidate = window, physical, None
            a, b = _swap_replica_windows(candidate, candidate)
            b_center = b[center_tag]
            purities.append((
                tuple(t for t in (*a.tensors, *b.tensors) if center_tag not in t.tags),
                b_center.inds,
            ))
            a, b = _swap_replica_windows(candidate, target)
            dtype = ar.get_dtype_name(b.tensors[0].data)
            fixed = tuple(t.astype(dtype) for t in a if center_tag not in t.tags) + b.tensors
            crosses.append(self._contract(*fixed, output_inds=center.inds).data.real)

        def apply(data):
            return sum(self._contract(*fixed, qtn.Tensor(data, inds=inds), output_inds=center.inds).data
                       for fixed, inds in purities)

        return apply, sum(crosses)


def _center_replica(first, second, ket_tag, bra_tag, *, copies):
    """Separate varying center cores from the fixed tensors of a replica."""
    a, b = _swap_replica_windows(first, second)
    varying = (a[ket_tag], a[bra_tag])
    if copies == 2:
        varying += (b[ket_tag], b[bra_tag])
    ids = {id(tensor) for tensor in varying}
    fixed = tuple(tensor for tensor in (*a.tensors, *b.tensors) if id(tensor) not in ids)
    return fixed, tuple(tensor.inds for tensor in varying)


def _contract_center_replica(replica, data, optimize, derivative):
    fixed, inds = replica
    conjugate = data.conj()
    cores = tuple(qtn.Tensor(data if i % 2 == 0 else conjugate, inds=indices)
                  for i, indices in enumerate(inds) if not (derivative and i == 1))
    return qtn.tensor_contract(*fixed, *cores, optimize=optimize, output_inds=inds[1] if derivative else (),
                               preserve_tensor=True, drop_tags=True).data


def _read_sweep_densities(state, patches, optimize, *, density_mpo=False):
    """Evaluate every patch using one pass with shared prefix and suffix windows."""
    by_site = [[] for _ in range(state.L)]
    for index, patch in enumerate(patches):
        by_site[sorted(patch)[len(patch) // 2]].append((index, patch))
    env = _SweepPatchEnvironments(state, None, optimize, density_mpo, True, None)
    densities = [None] * len(patches)
    for site, group in enumerate(by_site):
        if group:
            ket = state[site]
            bra = None if density_mpo else env._bra(ket, state.site_ind(site), True)
            for (index, patch), (left, right, outer, _) in zip(
                group, env._windows(site, ((patch, None) for _, patch in group)),
            ):
                panel = env._contract(left, ket, bra, right, output_inds=outer).data
                if density_mpo:
                    densities[index] = panel.real
                else:
                    dim = prod(state.phys_dim(i) for i in patch)
                    densities[index] = panel.reshape(dim, dim)
        env.advance(site)
    norm = env.left[-1].data.real
    return norm, tuple(panel / norm for panel in densities)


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
        ket = self.state[site]
        dtype = ar.get_dtype_name(self.layers[site][0].data)
        if ar.get_dtype_name(ket.data) != dtype:
            ket = ket.astype(dtype)
        layers = (ket, *self.layers[site])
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


def _overlap_layers(state, target, target_norm, *, density_mpo=False):
    # Keep W @ psi layered. Only the moving boundary contracts the target
    # cores with the candidate, so the uncompressed MPS is never built.
    bra = target.as_network().conj(mangle_inner=True, output_inds=state.outer_inds())
    first = bra.tensors[0]
    first.modify(data=first.data / (target_norm if density_mpo else sqrt(target_norm)))
    return tuple(tuple(bra.select_tensors(tag)) for tag in state.site_tags)


class _MPSObservableEnvironments(_OverlapEnvironments):
    """Cache the exteriors of the three-layer expectation network."""

    def __init__(self, state, operator, optimize, rightward, previous):
        if previous is None:
            self.bra_inds = {ix: qtn.rand_uuid() for ix in state.ind_map}
            inds = {ix: qtn.rand_uuid() for ix in operator.inner_inds()}
            for site in range(state.L):
                physical = state.site_ind(site)
                inds[operator.lower_ind(site)] = physical
                inds[operator.upper_ind(site)] = self.bra_inds[physical]
            operator = operator.reindex(inds)
            layers = tuple((operator[site],) for site in range(state.L))
        else:
            self.bra_inds = previous.bra_inds
            layers = previous.layers
        super().__init__(state, layers, optimize, rightward, previous)

    def _cross(self, site, exterior):
        ket = self.state[site]
        bra = qtn.Tensor(ket.data.conj(), inds=tuple(self.bra_inds[ix] for ix in ket.inds))
        layers = (ket, bra, *self.layers[site])
        if exterior is not None:
            layers += (exterior,)
        return qtn.tensor_contract(*layers, optimize=self.optimize, preserve_tensor=True, drop_tags=True)

    def effective(self, site):
        ket_inds = self.state[site].inds
        bra_inds = tuple(self.bra_inds[ix] for ix in ket_inds)
        fixed = self.layers[site] + tuple(t for t in (self.left[site], self.right[site + 1]) if t is not None)
        adjoint_layers = tuple(t.conj() for t in fixed)

        def action(data, *, adjoint=False):
            tensors, input_inds, output_inds = (adjoint_layers, bra_inds, ket_inds) if adjoint else (
                fixed, ket_inds, bra_inds,
            )
            return qtn.tensor_contract(
                *tensors, qtn.Tensor(data, inds=input_inds), output_inds=output_inds,
                optimize=self.optimize, preserve_tensor=True, drop_tags=True,
            ).data

        return action


def _step_mps(state, site, patch_env, overlap_env, observables, patch_weight, global_weight, gtol, damping):
    center = state[site]
    normal = sqrt(float(_inner(center.data, center.data)))
    if not isfinite(normal) or normal <= 0.:
        return False, float("inf")
    unit = center.data / normal
    scalar_env = isinstance(patch_env, _SweepReplicaEnvironments)
    scalar_patch = patch_env.at_center(site) if scalar_env else None
    windows = (tuple(patch_env._windows(site, patch_env.patches_by_site[site]))
               if patch_env is not None and not scalar_env else ())
    if scalar_patch is None and not windows and overlap_env is None and not observables:
        return False, 0.
    patches = (_PatchContractions(windows, center, tuple(patch_env.bra_inds[ix] for ix in center.inds),
                                  patch_env.optimize) if windows else None)
    overlap = overlap_env.effective(site) if overlap_env else None
    actions = tuple((env.effective(site), weight, reference) for env, weight, reference in observables)

    def local_terms(data, *, derivative=False):
        if scalar_patch is not None:
            patch_value, patch_gradient = scalar_patch(data, derivative)
        elif patches:
            residuals = patches.residuals(data, data.conj())
            patch_value = sum(_inner(r, r) for r in residuals)
            # Opening one bra gives half the Wirtinger gradient of the squared residual.
            patch_gradient = 2 * patches.gradient(data, residuals) if derivative else 0.
        else:
            patch_value = patch_gradient = 0.
        amplitude = ar.do("sum", overlap * data) if overlap is not None else 0.
        value = patch_weight * patch_value - global_weight * abs(amplitude)**2
        applied = tuple(action(data) for action, _, _ in actions)
        deltas = tuple(ar.do("sum", data.conj() * projected) - reference
                       for projected, (_, _, reference) in zip(applied, actions))
        value += sum(weight * abs(delta)**2 for delta, (_, weight, _) in zip(deltas, actions))
        return value, patch_gradient, amplitude, applied, deltas

    value, patch_gradient, amplitude, applied, deltas = local_terms(unit, derivative=True)
    error = float(value)
    if not isfinite(error):
        return False, float("inf")
    gradient = patch_weight * patch_gradient
    if overlap is not None:
        gradient = gradient - global_weight * amplitude * overlap.conj()
    # A general MPO contributes through both the operator and its adjoint.
    for projected, delta, (action, weight, _) in zip(applied, deltas, actions):
        gradient = gradient + weight * (delta.conj() * projected + delta * action(unit, adjoint=True))
    if observables and not ar.get_dtype_name(unit).startswith("complex"):
        gradient = gradient.real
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


def _step_mpo(state, site, patch_env, overlap_env, observables, patch_weight, global_weight, gtol, damping):
    center = state[site]
    trace_map = patch_env._trace_map(site, center, state.site_ind(site))
    trace = float(_inner(trace_map, center.data))
    trace_square = float(_inner(trace_map, trace_map))
    if not isfinite(trace) or trace <= 0. or not isfinite(trace_square) or trace_square <= 0.:
        return False, float("inf")
    unit = center.data / trace
    replica = patch_env.at_center(site) if isinstance(patch_env, _SweepDensityReplicaEnvironments) else None
    windows = () if replica else tuple(patch_env._windows(site, patch_env.patches_by_site[site]))
    if not (windows or replica or overlap_env is not None or observables):
        return False, 0.
    patches = _PatchContractions(windows, center, (), patch_env.optimize) if windows else None
    gradient = patch_weight * patches.gradient(unit, patches.residuals(unit)) if patches else 0.
    if replica:
        apply, cross = replica
        gradient = patch_weight * (apply(unit) - cross)
    if overlap_env is not None:
        gradient = gradient + global_weight * (unit - overlap_env.effective(site).real)
    # Measurement is Tr(O rho), whose linear coefficients are the conjugate
    # of the overlap environment in the real Hermitian basis.
    coefficients = tuple((env.effective(site).conj(), weight, reference) for env, weight, reference in observables)
    for coefficient, weight, reference in coefficients:
        delta = ar.do("sum", coefficient * unit) - reference
        gradient = gradient + weight * (delta.conj() * coefficient).real
    direction = gradient - trace_map * (_inner(trace_map, gradient) / trace_square)
    norm_squared = float(_inner(direction, direction))
    magnitude = sqrt(norm_squared)
    if not isfinite(magnitude) or magnitude <= gtol:
        return False, magnitude

    # In the real Hermitian basis the losses are quadratic on the affine
    # unit-trace plane. Minimize along the projected gradient in one step.
    curvature = global_weight * norm_squared
    if patches:
        curvature += patch_weight * float(sum(_inner(x, x) for x in patches.panels(direction)))
    if replica:
        curvature += patch_weight * float(_inner(direction, apply(direction)))
    for coefficient, weight, _ in coefficients:
        curvature += weight * float(abs(ar.do("sum", coefficient * direction))**2)
    if not isfinite(curvature) or curvature <= 0.:
        return False, magnitude
    trial = unit - (damping * norm_squared / curvature) * direction
    new_trace = float(_inner(trace_map, trial))
    if not isfinite(new_trace) or new_trace <= 0.:
        return False, magnitude
    center.modify(data=trial / new_trace, left_inds=None)
    return True, magnitude


def _run_joint_sweeps(state, target, target_norm, patches, targets, *, optimize, n_sweeps,
                      density_weight, global_weight, ftol, gtol, evaluate, start, density_mpo=False, observables=(),
                      replica_targets=None):
    """Keep only sweeps that improve the full weighted objective."""
    layers = None if target is None else _overlap_layers(state, target, target_norm, density_mpo=density_mpo)
    update = _step_mpo if density_mpo else _step_mps
    if replica_targets is None:
        patch_environments = _SweepPatchEnvironments
    else:
        patch_environments = _SweepDensityReplicaEnvironments if density_mpo else _SweepReplicaEnvironments
    by_site = _patches_by_site(state.L, patches, targets if replica_targets is None else replica_targets)
    patch_weight = density_weight / max(1, len(patches))
    if density_mpo:
        observable_layers = tuple(_overlap_layers(state, op, 1., density_mpo=True) for op, _, _ in observables)

    def total(terms):
        return density_weight * terms[1] + global_weight * terms[0] + terms[2]

    best, terms, history = state, start, []
    state = state.copy()
    _right_canonicalize_for_sweep(state, density_mpo=density_mpo)
    previous_patch = previous_overlap = None
    previous_observables = (None,) * len(observables)
    for sweep in range(n_sweeps):
        rightward = sweep % 2 == 0
        sites = range(state.L) if rightward else range(state.L - 1, -1, -1)
        loss = total(terms)
        # Reuse the accepted fixed side across both direction changes and
        # retries. Only moving boundaries are written during each attempt.
        for damping in (1., .25, .0625):
            trial = state.copy()
            patch_env = (patch_environments(trial, by_site, optimize, density_mpo, rightward, previous_patch)
                         if patches or density_mpo else None)
            overlap_env = (_OverlapEnvironments(trial, layers, optimize, rightward, previous_overlap)
                           if layers is not None else None)
            if density_mpo:
                environments = tuple(_OverlapEnvironments(trial, layers, optimize, rightward, prev)
                                     for layers, prev in zip(observable_layers, previous_observables))
            else:
                environments = tuple(_MPSObservableEnvironments(trial, op, optimize, rightward, prev)
                                     for (op, _, _), prev in zip(observables, previous_observables))
            measurements = tuple((env, weight, ref) for env, (_, weight, ref) in zip(environments, observables))
            move = trial.left_canonize_site if rightward else trial.right_canonize_site
            updated = False
            peak_gradient = 0.
            for site in sites:
                changed, grad = update(
                    trial, site, patch_env, overlap_env, measurements, patch_weight, global_weight, gtol, damping,
                )
                updated |= changed
                peak_gradient = max(peak_gradient, grad if isfinite(grad) else float("inf"))
                if site != sites[-1]:
                    move(site)
                    if patch_env is not None:
                        patch_env.advance(site)
                    if overlap_env is not None:
                        overlap_env.advance(site)
                    for env in environments:
                        env.advance(site)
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
        previous_observables = environments
        history.append(candidate_loss)
        if ftol > 0. and loss - candidate_loss <= ftol * max(1., abs(loss), abs(candidate_loss)):
            return best, terms, history, "ftol"
    return best, terms, history, "max_sweeps"
