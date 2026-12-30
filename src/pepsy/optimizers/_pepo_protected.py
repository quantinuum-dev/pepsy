"""Protected two-site PEPO updates with factorized exterior environments."""

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np

from ..bp import one_norm_bp, two_norm_bp
from ..operators._pauli_dmt import _options, _split, _svd
from ..operators.pauli_pepo import PauliPEPO, _PAULI, _fuse_pepo, _unfuse_pepo


@dataclass(frozen=True)
class ProtectedOptions:
    basis: str
    environment: str
    pauli_weight: float
    bp_iterations: int
    bp_damping: float
    bp_tol: float
    protection: str
    truncation: str

    def __post_init__(self):
        for name, choices in (
            ("basis", ("computational", "real-pauli")),
            ("environment", ("su", "bp")),
            ("protection", ("pair", "trace")),
            ("truncation", ("optimized", "protected-svd", "projected")),
        ):
            if getattr(self, name) not in choices:
                raise ValueError(f"{name} must be one of {choices}")
        if (
            isinstance(self.bp_iterations, bool)
            or not isinstance(self.bp_iterations, Integral)
            or self.bp_iterations < 1
        ):
            raise ValueError("bp_iterations must be a positive integer")
        for name in ("pauli_weight", "bp_damping", "bp_tol"):
            x = getattr(self, name)
            if isinstance(x, bool) or not isinstance(x, Real) or not np.isfinite(x):
                raise ValueError(f"{name} must be a finite real number")
        if not 0 < self.pauli_weight <= 1:
            raise ValueError("pauli_weight must lie in (0, 1]")
        if not 0 <= self.bp_damping < 1 or not 0 < self.bp_tol < 1:
            raise ValueError("bp_damping must lie in [0, 1) and bp_tol in (0, 1)")


def _axis(data, matrix, axis):
    return np.moveaxis(np.tensordot(matrix, data, axes=(1, axis)), 0, axis)


def _transfer(gate, n, encode, decode, real):
    if not isinstance(gate, (np.ndarray, list, tuple)):
        raise TypeError("Protected PEPO replay expects NumPy gates")
    g = np.asarray(gate, dtype=np.complex128)
    if g.shape not in ((2**n, 2**n), (2,) * (2 * n)) or not np.isfinite(g).all():
        raise ValueError(f"Expected a finite {n}-qubit gate")
    g = g.reshape((2**n,) * 2)
    # Interleave upper/lower at each site before the change of basis.
    action = np.kron(g, g.conj())
    if n == 2:
        action = action.reshape((2,) * 8).transpose(0, 2, 1, 3, 4, 6, 5, 7).reshape(16, 16)
        encode, decode = np.kron(encode, encode), np.kron(decode, decode)
    transfer = encode @ action @ decode
    if not np.isfinite(transfer).all():
        raise FloatingPointError("Nonfinite gate transfer")
    # Conjugation by any complex gate maps Hermitian matrices to Hermitian matrices.
    return transfer.real if real else transfer


def _trace_unit(v):
    # Fix the arbitrary phase before damping signed trace messages.
    pivot = v.flat[np.argmax(np.abs(v))]
    if not abs(pivot) or not np.isfinite(pivot):
        raise ValueError("Unresolved identity direction in trace BP")
    return v / (np.linalg.norm(v) * (pivot / abs(pivot)))


class _Messages:
    """Keep dual norm and linear trace messages in the current virtual basis."""

    def __init__(self, options, readout):
        self.options = options
        self.readout = readout
        self.trace = {}
        self.norm = {}
        self.spectra = {}

    def refresh(self, network):
        opts = self.options
        kwargs = dict(
            max_iterations=opts.bp_iterations,
            tol=opts.bp_tol,
            damping=opts.bp_damping,
            diis=False,
            local_convergence=False,
        )
        traced = network.copy()
        for site in network.gen_site_coos():
            tensor = traced[site]
            ix = network.site_ind(site)
            tensor.modify(
                data=np.tensordot(tensor.data, self.readout[0], axes=(tensor.inds.index(ix), 0)),
                inds=tuple(i for i in tensor.inds if i != ix),
                left_inds=None,
            )
        for ix, tids in traced.ind_map.items():
            for tid in tids:
                if (ix, tid) not in self.trace:
                    d = traced.ind_size(ix)
                    self.trace[ix, tid] = np.ones(d, dtype=traced.dtype) / np.sqrt(d)
        result = one_norm_bp(
            traced, method="d1bp", normalize=_trace_unit, messages=self.trace, **kwargs
        )
        self.trace = result.messages
        info = dict(
            trace_iterations=result.iterations,
            trace_converged=result.converged,
            trace_residual=result.max_mdiff,
        )
        if opts.environment == "bp":
            result = two_norm_bp(
                network, messages=self.norm, optimize="greedy", normalize="L2", **kwargs
            )
            self.norm = result.messages
            info.update(
                norm_iterations=result.iterations,
                norm_converged=result.converged,
                norm_residual=result.max_mdiff,
            )
        if not all(
            np.isfinite(m).all() for group in (self.trace, self.norm) for m in group.values()
        ):
            raise FloatingPointError("Nonfinite BP messages")
        return info

    def metric(self, ix, tid, size):
        if self.options.environment == "su":
            # The physical cores already contain half the bond spectrum.
            s = self.spectra.get(ix, np.ones(size))
            return np.diag(np.sqrt(s)), np.diag(1 / np.sqrt(s))
        h = self.norm[ix, tid]
        values, u = np.linalg.eigh((h + h.conj().T) / 2)
        if values[-1] <= 0 or values[0] < -1e-10 * values[-1]:
            raise ValueError("Invalid BP norm metric")
        # A gauge must remain invertible, including on unused virtual channels.
        s = np.sqrt(np.maximum(values, 1e-12 * values[-1]))
        return (u * s) @ u.conj().T, (u / s) @ u.conj().T

    def reset_bond(self, bond, s, tids, outgoing):
        self.spectra[bond] = np.maximum(s / s[0], 1e-12)
        # The bond now has a new singular basis even when the rank is unchanged.
        # Each message key identifies its destination, not its source.
        for tid, vector in zip(reversed(tids), outgoing):
            self.trace[bond, tid] = _trace_unit(vector)
            if self.options.environment == "bp":
                self.norm[bond, tid] = np.diag(s / np.linalg.norm(s))


def _side(network, site, bond, messages):
    tensor = network[site]
    (tid,) = network.tag_map[network.site_tag(site)]
    physical = network.site_ind(site)
    exterior = tuple(i for i in tensor.inds if i not in (physical, bond))
    order = (*exterior, physical, bond)
    data = tensor.transpose(*order).data
    inverses = []
    for axis, ix in enumerate(exterior):
        weight, inverse = messages.metric(ix, tid, data.shape[axis])
        data = _axis(data, weight, axis)
        inverses.append(inverse)
    # Leave the physical and active legs in R. The gate then sees no outer bonds.
    d = data.shape[-1]
    q, r = np.linalg.qr(data.reshape(-1, 4 * d), mode="reduced")
    q = q.reshape(*data.shape[:-2], -1)
    for axis, inverse in enumerate(inverses):
        q = _axis(q, inverse, axis)
    # Evaluate trace maps on the *undressed* isometries. In complex coordinates
    # the single-layer contraction is linear, with no conjugation.
    vector = q
    for ix in exterior:
        vector = np.tensordot(messages.trace[ix, tid], vector, axes=(0, 0))
    panel = np.kron(vector[None, :], messages.readout)

    def install(factor):
        updated = np.tensordot(q, factor.reshape(r.shape[0], 4, -1), axes=(-1, 0))
        if not np.isfinite(updated).all():
            raise FloatingPointError("Nonfinite PEPO split")
        tensor.modify(
            data=updated.transpose(tuple(order.index(i) for i in tensor.inds)), left_inds=None
        )

    return r.reshape(-1, 4, d), panel, install, tid


def _projected(matrix, right, cap, cutoff, cutoff_mode):
    # Keeping range(M R^T) fixes all selected pair coefficients. Only the
    # orthogonal complement competes for the remaining singular directions.
    u, s, _ = np.linalg.svd(matrix @ right.T, full_matrices=False)
    rank = int(np.count_nonzero(s > s[0] * max(matrix.shape) * np.finfo(float).eps))
    if rank > cap:
        raise ValueError(f"projected protection needs {rank} directions at chi={cap}")
    q = u[:, :rank]
    base = q @ (q.conj().T @ matrix)
    if rank == cap:
        return base
    u, s, v, _ = _svd(matrix - base, max_bond=cap - rank, cutoff=cutoff, cutoff_mode=cutoff_mode)
    residual = (u * s) @ v
    return base + residual - q @ (q.conj().T @ residual)


def _compress(matrix, left, right, opts, cap, cutoff, cutoff_mode, step):
    if opts.protection == "trace":
        left, right = left[:1], right[:1]
    u, s, vh = np.linalg.svd(matrix, full_matrices=False)
    if not s[0]:
        raise ValueError("Zero PEPO target has no resolved trace")
    rank = int(np.count_nonzero(s > max(matrix.shape) * np.finfo(float).eps * s[0]))
    target = left @ matrix @ right.T
    if abs(target[0, 0]) <= 32 * np.finfo(float).eps * s[0] * np.linalg.norm(
        left[0]
    ) * np.linalg.norm(right[0]):
        raise ValueError("Unresolved trace in frozen PEPO environment")
    if rank > cap:
        if opts.truncation == "projected":
            compressed = _projected(matrix, right, cap, cutoff, cutoff_mode)
        else:
            a, b, _ = _split(
                matrix,
                left.conj().T,
                right.T,
                max_bond=cap,
                cutoff=cutoff,
                cutoff_mode=cutoff_mode,
                variant="density",
                absorb="right",
                bond=step,
                diagnostics=True,
                truncation="optimized" if opts.truncation == "optimized" else "paper",
            )
            compressed = a @ b
        u, s, vh = np.linalg.svd(compressed, full_matrices=False)
    keep = min(cap, int(np.count_nonzero(s > max(matrix.shape) * np.finfo(float).eps * s[0])))
    s = s[:keep]
    a, b = u[:, :keep] * np.sqrt(s), np.sqrt(s)[:, None] * vh[:keep]
    delta = a @ b - matrix
    defect = left @ delta @ right.T
    error = np.linalg.norm(defect) / np.linalg.norm(target)
    trace = abs(defect[0, 0] / target[0, 0])
    border = np.linalg.norm(delta @ right.T) / np.linalg.norm(matrix @ right.T)
    if opts.truncation != "projected":
        border = max(border, np.linalg.norm(left @ delta) / np.linalg.norm(left @ matrix))
    if not np.isfinite([error, trace, border]).all() or max(error, trace, border) > 1e-9:
        raise ValueError("Protected PEPO split lost frozen trace or density precision")
    report = dict(
        target_rank=rank,
        kept_rank=keep,
        protected_residual=float(error),
        border_residual=float(border),
        trace_error=float(trace),
        weighted_pair_error=float(np.linalg.norm(delta) / np.linalg.norm(matrix)),
    )
    return a, b.T, s, report


def replay(state, entries, opts, chi, cutoff, cutoff_mode):
    """Return a new state of the input type. No partial update escapes on failure."""
    chi, cutoff, cutoff_mode, _ = _options(chi, cutoff, cutoff_mode, "density", "float64")
    real = opts.basis == "real-pauli"
    native = isinstance(state, PauliPEPO)
    if native:
        output = state.copy()
        network = output.network
    else:
        network, orders = _fuse_pepo(state, pauli=real)

    # Store weighted coordinates only during replay. The computational route
    # conjugates the same weighting into matrix units, preserving complex cores.
    scale = np.array([1.0, opts.pauli_weight, opts.pauli_weight, opts.pauli_weight])
    basis = np.eye(4) if real else _PAULI
    weight = (basis * scale) @ basis.conj().T
    readout = basis.conj().T / scale[:, None]
    encode = (basis * scale) @ _PAULI.conj().T
    decode = _PAULI @ readout
    if opts.pauli_weight != 1:
        for site in network.gen_site_coos():
            network[site].gate_(weight, network.site_ind(site))
    messages = _Messages(opts, readout)
    records = []
    for step, (gate, sites) in enumerate(entries):
        action = _transfer(gate, len(sites), encode, decode, real)
        if len(sites) == 1:
            network[sites[0]].gate_(action, network.site_ind(sites[0]))
            continue
        info = messages.refresh(network)
        bond = network.bond(*sites)
        rl, left, set_left, tid_l = _side(network, sites[0], bond, messages)
        rr, right, set_right, tid_r = _side(network, sites[1], bond, messages)
        matrix = np.einsum(
            "iab,jcb,pqac->ipjq", rl, rr, action.reshape((4,) * 4), optimize=True
        ).reshape(4 * len(rl), 4 * len(rr))
        a, b, s, report = _compress(matrix, left, right, opts, chi, cutoff, cutoff_mode, step)
        set_left(a)
        set_right(b)
        messages.reset_bond(bond, s, (tid_l, tid_r), (left[0] @ a, right[0] @ b))
        records.append(
            dict(
                step=step,
                sites=sites,
                environment=opts.environment,
                basis=opts.basis,
                pauli_weight=opts.pauli_weight,
                protection=opts.protection,
                truncation=opts.truncation,
                **info,
                **report,
            )
        )
    if opts.pauli_weight != 1:
        for site in network.gen_site_coos():
            network[site].gate_(basis @ readout, network.site_ind(site))
    if not all(np.isfinite(t.data).all() for t in network):
        raise FloatingPointError("Nonfinite PEPO after removing Pauli weights")
    if not native:
        output = _unfuse_pepo(network, state.lower_ind_id, orders, pauli=real)
    return output, records
