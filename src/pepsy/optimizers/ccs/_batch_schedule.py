"""Parallel split evolution for equally sized coherent Ising regions."""

from collections import Counter, defaultdict
from math import pi, sqrt

import autoray as ar

from ..mps._exact_structured import _cpu_kernels
from ._arrays import indices
from ._batch_field import BatchField
from ._evolution import _ground, _rotate, _walsh, moments
from ._ising import conditional_angle


def _geometry(regions, neighbors, conditional, like):
    """Expand internal ZZ coefficients by Walsh transform in one batch."""
    n = len(regions[0])
    coeff = ar.do("zeros", (len(regions), 1 << n), like=like)
    rows, masks, couplings, boundary = [], [], [], []
    for row, region in enumerate(regions):
        position = {site: i for i, site in enumerate(region)}
        exterior = defaultdict(list)
        for i, site in enumerate(region):
            for other, coupling in neighbors[site]:
                if other in position:
                    j = position[other]
                    if i < j:
                        rows.append(row)
                        masks.append((1 << i) | (1 << j))
                        couplings.append(coupling)
                elif conditional:
                    exterior[other].append((i, coupling))
        boundary.append(tuple(exterior.values()))
    if rows:
        coeff[indices(like, rows), indices(like, masks)] = ar.do("stack", couplings)
    return _walsh(coeff, n), boundary


class _Conditional:
    """Projection for exteriors with at most two attached sites per spin."""

    def __init__(self, energy, boundary, n):
        # Store a contribution at each endpoint, ordering the couplings
        # with that endpoint first. A single neighbor uses a zero partner.
        degree = max(
            max(Counter(i for pair in exterior for i, _ in pair).values(), default=0)
            for exterior in boundary
        )
        shape = (len(boundary), n, degree)
        self.plus = ar.do("zeros", shape, like=energy)
        self.minus = ar.do("zeros_like", self.plus)
        src, dst, first, second, pairs = [], [], [], [], []
        for row, exterior in enumerate(boundary):
            slots = [0] * n
            shared = []
            for terms in exterior:
                if len(terms) > 2:
                    raise ValueError("A multispin bath requires ordered single-core evolution.")
                for k, (i, x) in enumerate(terms):
                    if len(terms) == 2:
                        j, y = terms[1 - k]
                        if k == 0:
                            shared.append((i, j, slots[i]))
                    else:
                        y = 0
                    src.append(row)
                    dst.append(i * shape[2] + slots[i])
                    first.append(x + y)
                    second.append(x - y)
                    slots[i] += 1
            pairs.append(shared)
        ix = (indices(energy, src), indices(energy, dst))
        self.plus.reshape(len(boundary), -1)[ix] = ar.do("stack", first)
        self.minus.reshape(len(boundary), -1)[ix] = ar.do("stack", second)
        # Each shared spin contributes one of two energies according to
        # the parity of the two attached bits. Ignore constant single shifts.
        self.shared = []
        basis = indices(energy, energy.shape[1])
        for k in range(max(map(len, pairs))):
            sites = [p[k] if k < len(p) else (0, 0, 0) for p in pairs]
            i, j, slot = (indices(energy, x) for x in zip(*sites))
            parity = ((basis >> i[:, None]) ^ (basis >> j[:, None])) & 1
            self.shared.append((i, slot, parity != 0, (i != j)[:, None]))
        self.rows = indices(energy, len(boundary))

    def project(self, gamma, scale, diagonal):
        plus, minus = scale * self.plus, scale * self.minus
        factors = ar.do(
            "cos", (conditional_angle(gamma, plus) + conditional_angle(gamma, minus)) / 2
        )
        for i, slot, odd, present in self.shared:
            key = self.rows, i, slot
            # Padded rows have no energy. Avoid the undefined derivative
            # of hypot(0, 0) before multiplying those rows by zero.
            g = ar.do("where", present[:, 0], gamma, ar.do("ones_like", gamma))
            even_energy = ar.do("hypot", g, plus[key])
            odd_energy = ar.do("hypot", g, minus[key])
            diagonal = diagonal - present * ar.do(
                "where", odd, odd_energy[:, None], even_energy[:, None]
            )
        return diagonal, ar.do("prod", factors, axis=2)


def _transverse(state, angles, phase, kernel, use_cuda, stats, uniform):
    if use_cuda:
        from ._cuda import fused_transverse

        result = fused_transverse(state, angles, phase)
        if result is not None:
            stats["fused_layers"] += 1
            return result
    batch, n = angles.shape
    if kernel is not None:
        if uniform:
            for i in range(n):
                _rotate(state.reshape(-1), i, angles[0, i], kernel)
        else:
            for row in range(batch):
                for i in range(n):
                    _rotate(state[row], i, angles[row, i], kernel)
    else:
        cosine = ar.do("cos", angles)
        sine = 1j * ar.do("sin", angles)
        for i in range(n):
            c, s = cosine[:, i, None, None], sine[:, i, None, None]
            view = state.reshape(batch, -1, 2, 1 << i)
            a, b = view[:, :, 0], view[:, :, 1]
            state = ar.do("stack", (c * a + s * b, s * a + c * b), axis=2).reshape(batch, -1)
    if phase is not None:
        state = state * ar.do("exp", 1j * phase)
    return state


def evolve_batch(sim, regions, start, fields, dt, reads, last, stats):
    """Yield one batched moment block at each requested time."""
    n, batch = len(regions[0]), len(regions)
    bath, arrays, initial = sim._bath, sim._arrays, sim._initial
    energy, boundary = _geometry(regions, sim._neighbors, bath.conditional, arrays.sample.real)
    projection = _Conditional(energy, boundary, n) if any(boundary) else None
    field = None
    if bath.mean_field and not bath.symmetric_schedule(initial) and n < len(sim._neighbors):
        field = BatchField(bath, regions, sim._neighbors, initial)

    if isinstance(initial, str):
        if initial == "ground":
            state = arrays.complex(_ground(energy, n, *start))
        else:
            state = ar.do("ones", energy.shape, like=arrays.sample) / sqrt(1 << n)
    else:
        kets = initial[indices(initial, regions)]
        state = ar.do("ones", (batch, 1), like=initial)
        for i in reversed(range(n)):
            state = (state[:, :, None] * kets[:, None, i, :]).reshape(batch, -1)
    if 0 in reads:
        yield moments(state, n)
    use_cuda = sim.cuda_fusion and sim.backend_device.startswith("cuda")
    kernels = (
        _cpu_kernels() if sim.backend == "numpy" and n >= 9 and arrays.itemsize == 16 else None
    )
    single = kernels[-1] if kernels is not None else None
    uniform = ar.do("ones", (batch, n), like=energy)
    pending = 0
    for step, (gamma, scale) in enumerate(fields, 1):
        if step <= last:
            diagonal = scale * energy
            factors = uniform
            if projection is not None:
                diagonal, factors = projection.project(gamma, scale, diagonal)
            half = pi * dt * gamma
            angles = half * factors
            # All Z moments commute with the internal phase. The exterior
            # therefore reads the same fields on either side of that phase.
            phase = (-2 * pi * dt) * diagonal
            state = _transverse(
                state, angles + pending, phase, single, use_cuda, stats, projection is None
            )
            if field is not None:
                state = field.advance(state, half, 2 * pi * dt * scale)
            if step < last and step not in reads:
                pending = angles
            else:
                state = _transverse(
                    state, angles, None, single, use_cuda, stats, projection is None
                )
                pending = 0
        if step in reads:
            yield moments(state, n)
