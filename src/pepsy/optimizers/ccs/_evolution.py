"""Independent statevector dynamics for one overlapping coherent core."""

from math import pi, sqrt

import autoray as ar
import numpy as np

from ..mps._exact_structured import _cpu_kernels
from ._arrays import indices
from ._ising import IsingEnvironment


def _walsh(values, n):
    """Unnormalized Walsh transform, with site i at bit i."""
    out = values
    for i in range(n):
        blocks = out.reshape(-1, 2, 1 << i)
        a, b = blocks[:, 0], blocks[:, 1]
        out = ar.do("stack", (a + b, a - b), axis=1).reshape(-1)
    return out.reshape(values.shape)


def _ground(energy, n, gamma, scale):
    """Internal ground state. Use the excitation gaps to precondition near +X."""
    if gamma <= 0:
        raise ValueError("Ground preparation requires a positive initial Gamma.")
    size = energy.shape[-1]
    plus = ar.do("ones_like", energy) / sqrt(size)
    diagonal = scale * energy
    tol = max(1e-13, 8 * np.finfo(ar.get_dtype_name(energy)).eps)
    if not getattr(diagonal, "requires_grad", False) and not ar.do("any", diagonal != 0):
        return plus
    if ar.do("max", abs(diagonal)) < 2 * gamma:
        # In the X basis the vacuum row sets the energy shift at each step.
        basis = indices(energy, size)
        counts = sum((basis >> i) & 1 for i in range(n))
        gap = 2 * gamma * ar.astype(counts, ar.get_dtype_name(energy))
        state = plus
        for _ in range(50):
            v = _walsh(diagonal * state, n) / sqrt(size)
            vacuum = v[..., :1]
            v = ar.do(
                "concatenate",
                (ar.do("ones_like", vacuum), v[..., 1:] / (vacuum - gap[1:])),
                axis=-1,
            )
            update = _walsh(v, n) / sqrt(size)
            if ar.do("max", ar.do("sum", (update - state) ** 2, axis=-1)) < tol**2:
                norm = ar.do("sqrt", ar.do("sum", update**2, axis=-1, keepdims=True))
                return update / norm
            state = update

    if energy.ndim == 2:
        # Strongly interacting regions can require different eigensolvers.
        return ar.do("stack", [_ground(row, n, gamma, scale) for row in energy])

    def matvec(vector):
        result = diagonal * vector
        for i in range(n):
            blocks = vector.reshape(-1, 2, 1 << i)
            result = result - gamma * ar.do("flip", blocks, axis=1).reshape(-1)
        return result

    if ar.infer_backend(energy) == "numpy":
        from scipy.sparse.linalg import LinearOperator, eigsh

        matrix = LinearOperator((size, size), matvec=matvec, dtype=energy.dtype)
        _, states = eigsh(matrix, k=1, which="SA", v0=plus, tol=tol)
        return states[:, 0]

    if size <= 512:
        matrix = ar.do("diag", diagonal)
        basis = indices(energy, size)
        for i in range(n):
            matrix[basis, basis ^ (1 << i)] = -gamma
        return ar.do("linalg.eigh", matrix)[1][:, 0]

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


def moments(state, n):
    # Walsh coefficients at masks of weight two are exactly the ZZ moments.
    coefficients = _walsh(abs(state) ** 2, n)
    norm = coefficients[..., 0]
    if not ar.do("all", ar.do("isfinite", norm) & (norm > 0)):
        raise FloatingPointError("A core's squared norm is nonfinite or zero.")
    bits = 1 << indices(state, n)
    return (
        coefficients[..., bits[:, None] ^ bits] / norm[..., None, None],
        coefficients[..., bits] / norm[..., None],
        abs(norm - 1),
    )


def _rotate(state, i, angle, kernel):
    """Apply exp(+i angle X_i) on disjoint pairs of amplitudes."""
    c, s = ar.do("cos", angle), 1j * ar.do("sin", angle)
    if kernel is not None and np.ndim(c) == 0:
        kernel(state, 1 << i, np.array([[c, s], [s, c]]), 0, state.size // 2)
        return state
    view = state.reshape(-1, 2, 1 << i)
    a, b = view[:, 0], view[:, 1]
    return ar.do("stack", (c * a + s * b, s * a + c * b), axis=1).reshape(-1)


def last_active(fields):
    """One compact control decision for every schedule, shared across regions."""
    if not len(fields) or getattr(fields, "requires_grad", False):
        return len(fields)
    steps = indices(fields, len(fields)) + 1
    return int(ar.do("max", steps * (fields[:, 0] != 0)))


def evolve(region, neighbors, bath, initial, start, fields, dt, read_steps, arrays, last):
    """Stream moments at selected steps, retaining only one core at a time."""
    n = len(region)
    environment = IsingEnvironment(bath, region, neighbors, initial, arrays.sample.real)
    if isinstance(initial, str) and initial == "ground":
        state = arrays.complex(_ground(environment.internal_energy, n, *start))
    elif isinstance(initial, str):
        state = ar.do("ones", (1 << n,), like=arrays.sample) / sqrt(1 << n)
    else:
        state = product_vector(initial, region)
    if 0 in read_steps:
        yield moments(state, n)
    if not len(fields):
        return
    # Reuse the exact-batch CPU pair update for ordinary single-site gates.
    kernels = (
        _cpu_kernels()
        if n >= 9 and arrays.info["backend"] == "numpy" and arrays.itemsize == 16
        else None
    )
    single = None
    if kernels is not None:
        _, _, _, single = kernels
    pending = [0.0] * n
    # Trailing purely diagonal steps leave all measured moments unchanged.
    for step, (gamma, scale) in enumerate(fields, 1):
        if step <= last:
            diagonal, overlap = environment.project(gamma, scale)
            angles = [pi * dt * gamma * x for x in overlap]
            for i in range(n):
                state = _rotate(state, i, angles[i] + pending[i], single)
            state = environment.apply_diagonal(state, diagonal, gamma, scale, dt)
            if environment.commuting_flips and step < last and step not in read_steps:
                # Fuse adjacent half steps only when all X terms commute.
                pending[:] = angles
            else:
                for i in reversed(range(n)):
                    state = _rotate(state, i, angles[i], single)
                pending = [0.0] * n
        if step in read_steps:
            yield moments(state, n)
