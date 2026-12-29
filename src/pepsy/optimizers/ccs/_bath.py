"""Boundary prescriptions for the overlapping-core simulator.

Each solve has its own exterior. Only immutable configuration is shared
between overlapping regions. No reconstructed observable is fed back.
"""

from dataclasses import dataclass

import autoray as ar

from ._arrays import snapshot


def _magnetizations(kets):
    probabilities = abs(kets) ** 2
    return (probabilities[:, 0] - probabilities[:, 1]) / probabilities.sum(axis=1)


@dataclass(frozen=True)
class Bath:
    """Validated configuration and factory for per-region environments."""

    name: str
    fixed_z: object | None = None

    @classmethod
    def build(cls, name, initial, size, magnetization, arrays):
        if not isinstance(name, str) or name not in (
            "isolated",
            "conditional",
            "mean-field",
            "self-consistent",
        ):
            raise ValueError(
                "bath must be 'isolated', 'conditional', 'mean-field' or 'self-consistent'."
            )
        if name != "mean-field":
            if magnetization is not None:
                raise ValueError("bath_magnetization only applies to bath='mean-field'.")
            return cls(name)
        if magnetization is None:
            magnetization = 0.0 if isinstance(initial, str) else _magnetizations(initial)
        m = snapshot(arrays.real(magnetization, "bath_magnetization"))
        if m.ndim == 0:
            m = ar.do("ones", (size,), like=m) * m
        if m.shape != (size,) or not ar.do("all", abs(m) <= 1):
            raise ValueError("bath_magnetization needs one value in [-1, 1] or one per site.")
        return cls(name, m)

    @property
    def mean_field(self):
        return self.name in ("mean-field", "self-consistent")

    @property
    def dynamic(self):
        return self.name == "self-consistent"

    @property
    def conditional(self):
        return self.name == "conditional"

    def symmetric_schedule(self, initial):
        """Both named Ising preparations have even spin-flip parity."""
        return isinstance(initial, str) and (
            self.fixed_z is None
            or (
                not getattr(self.fixed_z, "requires_grad", False)
                and not ar.do("any", self.fixed_z != 0)
            )
        )

    def environment(self, region, size, initial, previous=None):
        """Create independent field state, copying any prior replay kets."""
        if not self.mean_field or len(region) == size:
            return None
        return MeanField(self, region, size, initial, previous)

    def requires_projection(self, i, j, regions):
        """Check whether any solve approximates this two-site interaction."""
        if self.dynamic:
            return any(i not in region or j not in region for region in regions)
        return self.mean_field and any((i in region) != (j in region) for region in regions)


class MeanField:
    """A coherent cluster coupled to frozen fields or evolving single spins."""

    def __init__(self, bath, region, size, initial, previous):
        self.core = {site: i for i, site in enumerate(region)}
        exterior = (i for i in range(size) if i not in self.core)
        self.outside = {site: i for i, site in enumerate(exterior)}
        self.fixed_z = bath.fixed_z
        self.kets = None
        if bath.dynamic:
            self.kets = snapshot(previous) if previous is not None else initial[list(self.outside)]

    def interactions(self, neighbors):
        """Visit each cut bond and each dynamical exterior bond once."""
        return tuple(
            (i, j, coupling)
            for i in self.outside
            for j, coupling in neighbors[i]
            if j in self.core or (self.kets is not None and i < j)
        )

    def transverse(self, angle):
        """Apply exp(+i angle X) to every exterior ket."""
        if self.kets is not None:
            self.kets = ar.do("cos", angle) * self.kets + 1j * ar.do("sin", angle) * ar.do(
                "flip", self.kets, axis=1
            )

    def single(self, site, gate):
        if self.kets is not None:
            j = self.outside[site]
            updated = snapshot(self.kets)
            updated[j] = gate @ self.kets[j]
            self.kets = updated

    def interact(self, state, terms, scale=1.0):
        """Apply reciprocal Z fields from one pre-layer snapshot.

        Z moments are conserved by all ZZ terms. The scalar subtraction
        in the field Hamiltonian would give an unobservable global phase.
        """
        if not terms:
            return state
        core_angles = {}
        if self.kets is not None:
            exterior_z = _magnetizations(self.kets)
            exterior_angles = [exterior_z[0] * 0] * len(self.outside)
            core_z = {}
            prob = None
        for i, j, coupling in terms:
            if i in self.core:
                i, j = j, i
            a = self.outside[i]
            theta = scale * coupling
            if j in self.core:
                bit = self.core[j]
                field = exterior_z[a] if self.kets is not None else self.fixed_z[i]
                core_angles[bit] = core_angles.get(bit, 0.0) + theta * field
                if self.kets is not None:
                    if bit not in core_z:
                        if prob is None:
                            prob = abs(state) ** 2
                            prob = prob / prob.sum()
                        blocks = prob.reshape(-1, 2, 1 << bit)
                        core_z[bit] = blocks[:, 0].sum() - blocks[:, 1].sum()
                    exterior_angles[a] = exterior_angles[a] + theta * core_z[bit]
            elif self.kets is not None:
                b = self.outside[j]
                exterior_angles[a] = exterior_angles[a] + theta * exterior_z[b]
                exterior_angles[b] = exterior_angles[b] + theta * exterior_z[a]

        for bit, angle in core_angles.items():
            phase = ar.do("exp", -1j * angle)
            blocks = state.reshape(-1, 2, 1 << bit)
            state = ar.do(
                "stack", (blocks[:, 0] * phase, blocks[:, 1] * phase.conj()), axis=1
            ).reshape(-1)
        if self.kets is not None:
            angles = ar.do("stack", exterior_angles)
            phases = ar.do("exp", -1j * angles)
            self.kets = self.kets * ar.do("stack", (phases, phases.conj()), axis=1)
        return state
