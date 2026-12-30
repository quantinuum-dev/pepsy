"""Independent statevector dynamics for one overlapping coherent core."""

from math import pi, sqrt

import autoray as ar
import numpy as np

from ..mps._exact_structured import _cpu_kernels
from ._arrays import indices, tracks_grad
from ._ising import IsingEnvironment


def _walsh(values, n):
    """Unnormalized Walsh transform, with site i at bit i."""
    out = values
    for i in range(n):
        blocks = out.reshape(-1, 2, 1 << i)
        a, b = blocks[:, 0], blocks[:, 1]
        out = ar.do("stack", (a + b, a - b), axis=1).reshape(-1)
    return out.reshape(values.shape)


def _ground(energy, n, gamma, scale, *, spin_flip=False):
    """Internal ground state for n physical spins, optionally in the even sector."""
    if gamma <= 0:
        raise ValueError("Ground preparation requires a positive initial Gamma.")
    width = n - int(spin_flip)
    size = energy.shape[-1]
    if size != 1 << width:
        raise ValueError("Energy table length does not match the spin sector.")
    plus = ar.do("ones_like", energy) / sqrt(size)
    diagonal = scale * energy
    tol = max(1e-13, 8 * np.finfo(ar.get_dtype_name(energy)).eps)
    if width == 0 or (not tracks_grad(diagonal) and not ar.do("any", diagonal != 0)):
        # The single-spin even sector contains only +X. Keep its zero derivatives.
        return plus + 0 * diagonal + 0 * gamma
    if ar.do("max", abs(diagonal)) < 2 * gamma:
        # In the X basis the vacuum row sets the energy shift at each step.
        basis = indices(energy, size)
        counts = sum((basis >> i) & 1 for i in range(width))
        if spin_flip:
            # The omitted X eigenvalue is the product of those still stored.
            counts = counts + (counts & 1)
        gap = 2 * gamma * ar.astype(counts, ar.get_dtype_name(energy))
        state = plus
        for _ in range(50):
            v = _walsh(diagonal * state, width) / sqrt(size)
            vacuum = v[..., :1]
            v = ar.do(
                "concatenate",
                (ar.do("ones_like", vacuum), v[..., 1:] / (vacuum - gap[1:])),
                axis=-1,
            )
            update = _walsh(v, width) / sqrt(size)
            if ar.do("max", ar.do("sum", (update - state) ** 2, axis=-1)) < tol**2:
                norm = ar.do("sqrt", ar.do("sum", update**2, axis=-1, keepdims=True))
                return update / norm
            state = update

    if energy.ndim == 2:
        # Strongly interacting regions can require different eigensolvers.
        return ar.do(
            "stack", [_ground(row, n, gamma, scale, spin_flip=spin_flip) for row in energy]
        )

    if not spin_flip:
        # The internal ZZ model at Gamma > 0 has an even ground state.
        # The odd level can be closer than machine precision. Resolve the
        # symmetry before diagonalizing, even for subsequent full evolution.
        even = _ground(energy[: size // 2], n, gamma, scale, spin_flip=True)
        return ar.do("concatenate", (even, ar.do("flip", even, axis=0))) / sqrt(2)

    def matvec(vector):
        result = diagonal * vector
        for i in range(width):
            blocks = vector.reshape(-1, 2, 1 << i)
            result = result - gamma * ar.do("flip", blocks, axis=1).reshape(-1)
        # Flipping the high spin exchanges each representative with its complement.
        return result - gamma * ar.do("flip", vector, axis=0)

    if ar.infer_backend(energy) == "numpy":
        from scipy.sparse.linalg import LinearOperator, eigsh

        matrix = LinearOperator((size, size), matvec=matvec, dtype=energy.dtype)
        _, states = eigsh(matrix, k=1, which="SA", v0=plus, tol=tol)
        return states[:, 0]

    if size <= 512:
        matrix = ar.do("diag", diagonal)
        basis = indices(energy, size)
        for i in range(width):
            matrix[basis, basis ^ (1 << i)] = -gamma
        # For n=2 both physical flips contribute to the same matrix element.
        matrix[basis, size - 1 - basis] -= gamma
        if not tracks_grad(matrix):
            return ar.do("linalg.eigh", matrix)[1][:, 0]

        import torch

        class GroundVector(torch.autograd.Function):
            @staticmethod
            def forward(source, values, vectors):
                # The JVP is an independent vector, not a view of the eigensystem.
                return vectors[:, 0].clone()

            @staticmethod
            def setup_context(ctx, inputs, output):
                _, values, vectors = inputs
                ctx.save_for_backward(values, vectors)
                ctx.save_for_forward(values, vectors)

            @staticmethod
            def response(ctx, grad):
                # Excited levels can coincide even with a unique ground state.
                # Only gaps from the ground enter its first-order response.
                values, vectors = ctx.saved_tensors
                if values[0] == values[1]:
                    raise RuntimeError("The ground-state derivative requires a nonzero gap.")
                excited = vectors[:, 1:]
                return excited @ ((excited.T @ grad) / (values[0] - values[1:]))

            @staticmethod
            def jvp(ctx, tangent, _values, _vectors):
                ground = ctx.saved_tensors[1][:, 0]
                return GroundVector.response(ctx, tangent @ ground)

            @staticmethod
            @torch.autograd.function.once_differentiable
            def backward(ctx, grad):
                ground = ctx.saved_tensors[1][:, 0]
                response = GroundVector.response(ctx, grad)
                outer = response[:, None] * ground[None, :]
                return (outer + outer.T) / 2, None, None

        return GroundVector.apply(matrix, *ar.do("linalg.eigh", matrix.detach()))

    # Keep large Torch solves matrix free, in the even spin-flip sector.
    # The shift puts the whole spectrum of shift*I - H above zero.
    shift = ar.do("max", abs(diagonal)) + n * gamma
    state = plus
    for _ in range(4096):
        action = matvec(state)
        residual = action - (state @ action) * state
        if ar.do("linalg.norm", residual) <= tol * shift:
            return state
        update = shift * state - action
        state = update / ar.do("linalg.norm", update)
    raise RuntimeError("The matrix-free Torch ground-state iteration did not converge.")


def product_vector(initial, region):
    """Return a fresh ket with the first region site at bit zero."""
    state = ar.do("ones", (1,), like=initial)
    for i in reversed(region):
        state = ar.do("kron", state, initial[i])
    return state


def moments(state, n, *, spin_flip=False):
    """Read Z and ZZ for n spins from full or normalized even-sector vectors."""
    width = n - int(spin_flip)
    if state.shape[-1] != 1 << width:
        raise ValueError("Statevector length does not match the spin sector.")
    coefficients = _walsh(abs(state) ** 2, width)
    norm = coefficients[..., 0]
    if not ar.do("all", ar.do("isfinite", norm) & (norm > 0)):
        raise FloatingPointError("A core's squared norm is nonfinite or zero.")
    bits = 1 << indices(state, n)
    if spin_flip:
        # Representatives have Z_high = +1. Each pair with the high spin
        # therefore uses a one-bit Walsh mask. Single-site Z cancels exactly.
        bits[-1] = 0
        z = coefficients[..., bits] * 0
    else:
        z = coefficients[..., bits] / norm[..., None]
    return (
        coefficients[..., bits[:, None] ^ bits] / norm[..., None, None],
        z,
        abs(norm - 1),
    )


def _rotate(state, i, angle, kernel, *, complement=False):
    """Apply exp(+i angle X_i) on disjoint pairs of amplitudes."""
    c, s = ar.do("cos", angle), 1j * ar.do("sin", angle)
    if complement:
        return c * state + s * ar.do("flip", state, axis=-1)
    if kernel is not None and np.ndim(c) == 0:
        kernel(state, 1 << i, np.array([[c, s], [s, c]]), 0, state.size // 2)
        return state
    view = state.reshape(-1, 2, 1 << i)
    a, b = view[:, 0], view[:, 1]
    return ar.do("stack", (c * a + s * b, s * a + c * b), axis=1).reshape(-1)


def last_active(fields):
    """One compact control decision for every schedule, shared across regions."""
    if not len(fields) or tracks_grad(fields):
        return len(fields)
    steps = indices(fields, len(fields)) + 1
    return int(ar.do("max", steps * (fields[:, 0] != 0)))


def evolve(
    region,
    neighbors,
    bath,
    initial,
    start,
    fields,
    schedule,
    read_steps,
    arrays,
    last,
    *,
    spin_flip=False,
):
    """Stream moments at selected steps, retaining only one core at a time."""
    n = len(region)
    mixed = arrays.mixed(n)
    environment = IsingEnvironment(
        bath, region, neighbors, initial, arrays.sample.real, spin_flip=spin_flip
    )
    if isinstance(initial, str) and initial == "ground":
        state = arrays.complex(_ground(environment.internal_energy, n, *start, spin_flip=spin_flip))
    elif isinstance(initial, str):
        size = 1 << (n - int(spin_flip))
        state = ar.do("ones", (size,), like=arrays.sample) / sqrt(size)
    else:
        state = product_vector(initial, region)
    if 0 in read_steps:
        yield moments(state, n, spin_flip=spin_flip)
    if not len(fields):
        return
    if mixed and last:
        state = ar.astype(state, "complex64")
    # Reuse the exact-batch CPU pair update for ordinary single-site gates.
    kernels = (
        _cpu_kernels()
        if n >= 9 and arrays.info["backend"] == "numpy" and arrays.itemsize == 16 and not mixed
        else None
    )
    single = None
    if kernels is not None:
        _, _, _, single = kernels

    def rotate(ket, bit, angle):
        return _rotate(ket, bit, angle, single, complement=spin_flip and bit == n - 1)

    pending = [0.0] * n
    # Trailing purely diagonal steps leave all measured moments unchanged.
    for step, (gamma, scale) in enumerate(fields, 1):
        if step <= last:
            dt = schedule.width(step)
            diagonal, overlap = environment.project(gamma, scale)
            angles = [pi * dt * gamma * x for x in overlap]
            if mixed:
                angles = [ar.astype(x, "float32") for x in angles]
            for i in range(n):
                state = rotate(state, i, angles[i] + pending[i])
            state = environment.apply_diagonal(state, diagonal, gamma, scale, dt, mixed=mixed)
            if environment.commuting_flips and step < last and step not in read_steps:
                # Fuse adjacent half steps only when all X terms commute.
                pending[:] = angles
            else:
                for i in reversed(range(n)):
                    state = rotate(state, i, angles[i])
                pending = [0.0] * n
        if step in read_steps:
            yield moments(arrays.complex(state) if mixed else state, n, spin_flip=spin_flip)
