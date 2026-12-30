"""Ising boundary terms and their evolution for one coherent region."""

from collections import defaultdict
from math import pi

import autoray as ar

from ._arrays import indices, tracks_grad


def conditional_energy(gamma, field):
    """Bath splitting with the zero subgradient at the norm's cusp."""
    if not (tracks_grad(gamma) or tracks_grad(field)):
        return ar.do("hypot", gamma, field)
    # Mask the arguments before evaluating hypot. Masking its result alone
    # still propagates 0/0 from inactive entries in the backward pass.
    origin = (gamma == 0) & (field == 0)
    norm = ar.do("hypot", gamma + origin, field)
    return ar.do("where", origin, ar.do("zeros_like", field), norm)


def conditional_angle(gamma, field):
    """Angle from +X, with unit overlap for a missing longitudinal field."""
    g = abs(gamma)
    if tracks_grad(gamma) or tracks_grad(field):
        # atan2(0, 0) has an undefined derivative. Only regularize those
        # entries so gamma * overlap keeps its correct slope at gamma=0.
        g = g + ((gamma == 0) & (field == 0))
    return ar.do("arctan2", field, g)


class IsingEnvironment:
    """Bind a bath to the bonds and state of one independent Ising solve."""

    def __init__(self, bath, region, neighbors, initial, like, *, spin_flip=False):
        self.n = len(region)
        self.spin_flip = spin_flip
        self.internal_energy, self.singles, self.shared = _local_model(
            region, neighbors, bath.conditional, like, spin_flip
        )
        self.commuting_flips = all(len(sites) == 2 for sites, _, _ in self.shared)
        self.field = None
        # With named preparations, each cluster retains spin-flip symmetry.
        # Even entangled bath clusters then produce zero longitudinal field.
        if not bath.symmetric_schedule(initial):
            self.field = bath.environment(region, len(neighbors), initial)
        if self.field is not None:
            self.terms = self.field.interactions(neighbors)

    def apply_diagonal(self, state, diagonal, gamma, scale, dt, *, mixed=False):
        """Advance the exterior in lockstep with the internal ZZ phase.

        The first exterior X half-step commutes with the first core half-step.
        The second one can likewise be applied before the final core rotations.
        """
        if self.field is not None:
            half = pi * dt * gamma
            self.field.transverse(half)
            state = self.field.interact(state, self.terms, 2 * pi * dt * scale)
        phase = (-2 * pi * dt) * diagonal
        if mixed:
            phase = ar.astype(phase, "float32")
            if self.field is not None:
                state = ar.astype(state, "complex64")
        state = state * ar.do("exp", 1j * phase)
        if self.field is not None:
            self.field.transverse(half)
        return state

    def project(self, gamma, scale):
        """Return the diagonal and the positive overlap factors in B7–B9."""
        diagonal = scale * self.internal_energy
        overlap = [1.0] * self.n
        trainable = tracks_grad(gamma)
        if self.singles and (trainable or gamma):
            for i, coupling in self.singles:
                # The omitted energy is a configuration-independent phase.
                field = scale * coupling
                if trainable:
                    overlap[i] = overlap[i] * ar.do("cos", conditional_angle(gamma, field))
                else:
                    overlap[i] = overlap[i] * abs(gamma) / ar.do("hypot", gamma, field)
        for sites, pattern, field in self.shared:
            f = scale * field
            diagonal = diagonal - conditional_energy(gamma, f)[pattern]
            if not trainable and not gamma:
                continue
            theta = conditional_angle(gamma, f)
            for k, i in enumerate(sites):
                # With two neighbors, reversal of all spins and of the flip
                # direction relate all pairs, even for unequal bond strengths.
                if len(sites) == 2:
                    factor = ar.do("cos", (theta[0] - theta[1 << k]) / 2)
                else:
                    delta = theta - theta[indices(f, len(f)) ^ (1 << k)]
                    # All representatives have the omitted spin at zero.
                    # Its complementary partner has the same overlap.
                    lower = (
                        pattern
                        if self.spin_flip and i == self.n - 1
                        else pattern.reshape(-1, 2, 1 << i)[:, 0]
                    )
                    factor = ar.do("cos", delta / 2)[lower]
                overlap[i] = overlap[i] * factor
        return diagonal, overlap


def _local_model(region, neighbors, conditional, like, spin_flip=False):
    """Compile the internal diagonal and each distinct exterior spin once."""
    positions = {site: i for i, site in enumerate(region)}
    basis = indices(like, 1 << (len(region) - int(spin_flip)))
    energy = ar.do("zeros", (len(basis),), like=like)
    exterior = defaultdict(list)
    for site, i in positions.items():
        for other, j_ij in neighbors[site]:
            if other in positions:
                j = positions[other]
                if i < j:
                    energy = energy + j_ij * ar.astype(
                        1 - 2 * (((basis >> i) ^ (basis >> j)) & 1), ar.get_dtype_name(like)
                    )
            elif conditional:
                exterior[other].append((i, j_ij))

    singles, shared = [], []
    for terms in exterior.values():
        if len(terms) == 1:
            singles.extend(terms)
            continue
        # Index a small field table by the bits touching this bath spin.
        pattern = ar.do("zeros_like", basis)
        local = indices(like, 1 << len(terms))
        field = ar.do("zeros", (len(local),), like=like)
        for k, (i, coupling) in enumerate(terms):
            pattern |= ((basis >> i) & 1) << k
            field = field + coupling * ar.astype(
                1 - 2 * ((local >> k) & 1), ar.get_dtype_name(like)
            )
        shared.append((tuple(i for i, _ in terms), pattern, field))
    return energy, singles, shared
