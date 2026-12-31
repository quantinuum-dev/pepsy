"""Open XY response benchmark of arXiv:2612.17309, Appendix C (NumPy CPU)."""

from copy import copy
from numbers import Real
from typing import TypedDict

import numpy as np

from pepsy._internal.validation import normalize_integer, normalize_integer_tuple

from ..mps.compression import _rank_from_tail, _schmidt_tail


_X = np.array([[0, 1], [1, 0]])
_Y = np.array([[0, -1j], [1j, 0]])
_Z = np.array([1, -1])
_DT = 0.05


class XYResponseResult(TypedDict):
    """Sampled XY branches and errors, with the probe axis in requested order."""

    time: np.ndarray
    probes: tuple[int, ...]
    core: tuple[int, int]
    source: int
    unperturbed: np.ndarray
    perturbed: np.ndarray
    exact_branches: np.ndarray
    response: np.ndarray
    reference: np.ndarray
    relative_rms: np.ndarray
    max_error: np.ndarray
    peak_bond: int


def _ground(length):
    # H = -i A K B in odd/even Majorana order. The ground-state cross
    # covariance is minus the orthogonal polar factor, including the edge
    # mode. Its sign chooses one parity in a numerically degenerate doublet.
    off = np.ones(length - 1)
    k = 0.6 * np.eye(length) - np.diag(off, -1) - 0.5 * np.diag(off, 1)
    u, _, vh = np.linalg.svd(k)
    return -u @ vh


def _layers(n):
    # C5 uses one-based site indices.
    return ((range(1, n - 1, 2), _DT / 2), (range(0, n - 1, 2), _DT), (range(1, n - 1, 2), _DT / 2))


def _rotate(matrix, a, b, angle):
    c, s = np.cos(angle), np.sin(angle)
    matrix[[a, b]] = np.array([[c, s], [-s, c]]) @ matrix[[a, b]]


def _reference(ground, source, probes, steps):
    """Exact Gaussian propagation of both branches of the *discrete* circuit."""
    n = len(ground)
    gamma = np.zeros((2 * n, 2 * n))
    gamma[::2, 1::2] = ground
    gamma[1::2, ::2] = -ground.T
    step = np.eye(2 * n)
    field = np.arange(0, 2 * n, 2)
    for i in field:
        _rotate(step, i, i + 1, -0.6 * _DT)
    for layer, t in _layers(n):
        for j in layer:
            _rotate(step, 2 * j + 1, 2 * j + 2, -2 * t)
            _rotate(step, 2 * j, 2 * j + 3, t)
    for i in field:
        _rotate(step, i, i + 1, -0.6 * _DT)
    perturbed = gamma.copy()
    for a in (perturbed, perturbed.T):
        _rotate(a, 2 * source, 2 * source + 1, -np.pi / 2)
    # Need only two Heisenberg rows per readout. All steps are identical.
    rows = np.eye(2 * n)[np.ravel([(2 * i, 2 * i + 1) for i in probes])]
    out = np.empty((2, steps + 1, len(probes)))
    for m in range(steps + 1):
        for b, cov in enumerate((gamma, perturbed)):
            out[b, m] = ((rows[::2] @ cov) * rows[1::2]).sum(axis=1)
        rows = rows @ step
    return out


class _Chain:
    """Mixed-canonical open MPS, with a distinct SVD policy for each cut."""

    def __init__(self, signs):
        self.sites = [np.eye(2, dtype=complex)[int(s < 0)].reshape(1, 2, 1) for s in signs]
        self.center = 0

    def move(self, dest):
        sites = self.sites
        while self.center < dest:
            i = self.center
            left, _, right = sites[i].shape
            q, r = np.linalg.qr(sites[i].reshape(-1, right))
            sites[i] = q.reshape(left, 2, -1)
            sites[i + 1] = (r @ sites[i + 1].reshape(right, -1)).reshape(
                -1, 2, sites[i + 1].shape[2]
            )
            self.center += 1
        while self.center > dest:
            i = self.center
            left, _, right = sites[i].shape
            q, r = np.linalg.qr(sites[i].reshape(left, -1).T)
            sites[i] = q.T.reshape(-1, 2, right)
            sites[i - 1] = (sites[i - 1].reshape(-1, left) @ r.T).reshape(
                sites[i - 1].shape[0], 2, -1
            )
            self.center -= 1

    def split(self, i, gate, cap, tail, *, backward=False):
        # Both exterior bases must be isometric for the tail to be a
        # relative Schmidt weight. Put the center in the direction of travel.
        self.move(min(i + 1, max(i, self.center)))
        a, b = self.sites[i : i + 2]
        left, right = a.shape[0], b.shape[2]
        pair = a.reshape(-1, a.shape[2]) @ b.reshape(b.shape[0], -1)
        if gate is not None:
            pair = (gate @ pair.reshape(left, 4, right)).reshape(2 * left, -1)
        u, s, vh = np.linalg.svd(pair, full_matrices=False)
        rank = _rank_from_tail(_schmidt_tail(s), tail, inclusive=True)
        if cap is not None:
            rank = min(rank, cap)
        u, s, vh = u[:, :rank], s[:rank], vh[:rank]
        s = s / np.linalg.norm(s)
        if backward:
            u = u * s
        else:
            vh = s[:, None] * vh
        self.sites[i : i + 2] = [u.reshape(left, 2, rank), vh.reshape(rank, 2, right)]
        self.center = i if backward else i + 1

    def read(self, i):
        self.move(i)
        p = np.sum(np.abs(self.sites[i]) ** 2, axis=(0, 2))
        return (p[0] - p[1]) / p.sum()


def _prepare(ground, rank):
    # Peel off one nearly pure local mode at a time. Triangularizing only
    # the A rows can create volume-law entanglement during preparation.
    g = ground.copy()
    rotations = []
    for col in range(len(g) - 1):
        for stop in range(col + 2, len(g) + 1):
            # A null left singular vector has its entire B partner inside
            # the window. Measure leakage directly to avoid 1 - σ roundoff.
            cross = g[col:stop, stop:]
            u, _, _ = np.linalg.svd(cross, full_matrices=cross.shape[0] > cross.shape[1])
            a = u[:, -1].copy()
            if np.linalg.norm(a @ cross) < 1e-13:
                break
        b = a @ g[col:stop, col:stop]
        for j in reversed(range(stop - col - 1)):
            angles = []
            for v, matrix in ((a, g), (b, g.T)):
                angle = np.arctan2(v[j + 1], v[j])
                _rotate(matrix, col + j, col + j + 1, angle)
                v[j] = np.hypot(v[j], v[j + 1])
                angles.append(angle)
            rotations.append((col + j, *angles))
    state = _Chain(g.diagonal())
    yx, xy = np.kron(_Y, _X), np.kron(_X, _Y)
    for i, alpha, beta in reversed(rotations):
        gate = (np.cos(alpha / 2) * np.eye(4) + 1j * np.sin(alpha / 2) * yx) @ (
            np.cos(beta / 2) * np.eye(4) - 1j * np.sin(beta / 2) * xy
        )
        state.split(i, gate, rank, 0)
    return state


def _evolve(state, source, probes, steps, policies, perturb):
    if perturb:
        state.sites[source] = state.sites[source] * np.exp(-0.25j * np.pi * _Z)[:, None]
    field = np.exp(-0.3j * _DT * _Z)[:, None]
    gates = []
    for layer, t in _layers(len(state.sites)):
        gate = np.eye(4, dtype=complex)
        for p, angle in ((_X, t), (_Y, t / 2)):
            gate = gate @ (np.cos(angle) * np.eye(4) - 1j * np.sin(angle) * np.kron(p, p))
        gates.extend((i, gate) for i in layer)
    values = []
    peak = max(a.shape[2] for a in state.sites)
    for m in range(steps + 1):
        if m:
            state.sites = [a * field for a in state.sites]
            for i, gate in gates:
                state.split(i, gate, *policies[i])
                peak = max(peak, state.sites[i].shape[2])
            state.sites = [a * field for a in state.sites]
        values.append([state.read(i) for i in probes])
    return np.array(values), peak


def xy_response(
    length, *, chi=32, core=None, probes=None, steps=None, tail=1e-8, preparation_rank=16
) -> XYResponseResult:
    """Return XY branch values, responses and per-probe errors for Appendix C.

    Indices are zero based. By default use the scaling core, the far and
    near probes, and T=0.16*length rounded to a step. Give a half-open
    (start, stop) core to override placement, or (0, 0) for uniform rank.
    The reference and both MPS branches use the same dt=0.05 circuit.

    The preparation uses preparation_rank. During evolution, chi limits
    bath and interface bonds while tail bounds relative discarded squared
    weight inside the core. Interior bonds have no hard rank limit.
    Branches and responses have shape (steps + 1, len(probes)). The
    exact_branches array stacks unperturbed then perturbed trajectories.
    relative_rms is NaN wherever the reference response norm is zero.
    """
    n = normalize_integer(length, name="length")
    chi = normalize_integer(chi, name="chi")
    rank = normalize_integer(preparation_rank, name="preparation_rank")
    steps = round(3.2 * n) if steps is None else normalize_integer(steps, name="steps")
    if n < 2 or min(chi, rank) < 1 or steps < 0:
        raise ValueError("Use length >= 2, positive ranks and nonnegative steps.")
    if isinstance(tail, bool) or not isinstance(tail, Real) or not 0 <= tail < 1:
        raise ValueError("tail must be in [0, 1).")
    source, far = n // 2, 3 * n // 4
    if probes is None:
        probes = tuple(dict.fromkeys(i for i in (far, source + 5) if i < n))
    probes = normalize_integer_tuple(probes, name="probes", allow_scalar=False)
    if not probes or len(set(probes)) != len(probes) or min(probes) < 0 or max(probes) >= n:
        raise ValueError("Provide distinct probe indices in the chain.")
    if core is None:
        start = source - 1
        stop = min(n, start + 2 * ((far - source + 4) // 2))
    else:
        bounds = normalize_integer_tuple(core, name="core", allow_scalar=False)
        if len(bounds) != 2:
            raise ValueError("core must contain exactly (start, stop).")
        start, stop = bounds
    if not 0 <= start <= stop <= n:
        raise ValueError("core must be a half-open interval in the chain.")
    policies = [(None, tail) if start <= i < stop - 1 else (chi, 0) for i in range(n - 1)]
    ground = _ground(n)
    exact = _reference(ground, source, probes, steps)
    state = _prepare(ground, rank)
    for i in reversed(range(n - 1)):
        state.split(i, None, *policies[i], backward=True)
    # Updates replace tensors, so only the list needs a separate copy.
    other = copy(state)
    other.sites = state.sites.copy()
    base, peak0 = _evolve(state, source, probes, steps, policies, False)
    kicked, peak1 = _evolve(other, source, probes, steps, policies, True)
    response = kicked - base
    reference = exact[1] - exact[0]
    error = response - reference
    norm = np.linalg.norm(reference, axis=0)
    relative = np.divide(
        np.linalg.norm(error, axis=0), norm, where=norm > 0, out=np.full_like(norm, np.nan)
    )
    return XYResponseResult(
        time=np.arange(steps + 1) * _DT,
        probes=probes,
        core=(start, stop),
        source=source,
        unperturbed=base,
        perturbed=kicked,
        exact_branches=exact,
        response=response,
        reference=reference,
        relative_rms=relative,
        max_error=np.abs(error).max(axis=0),
        peak_bond=max(peak0, peak1),
    )
