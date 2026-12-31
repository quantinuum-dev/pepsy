"""Experimental stochastic coherent-core echoes for arXiv:2612.17283."""

from typing import NotRequired, TypedDict

import numpy as np

from pepsy._internal.validation import normalize_integer, normalize_integer_tuple

from ._arrays import CoreArrays
from ._replay import validated_gates


_PAULI = np.array([np.eye(2), [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], np.diag([1, -1])])
_PAULI_DRAW_LIMIT = 1 << 17  # At most 1 MiB of int64 labels per draw.


class OtocResult(TypedDict):
    """Echo means and per-history data. The last three fields require Pauli pairs."""

    c2: float
    c4: float
    samples: np.ndarray
    contacts: tuple[tuple[tuple[int, int, int], ...], ...]
    c4_diag: NotRequired[float]
    c4_off: NotRequired[float]
    diagonal_samples: NotRequired[np.ndarray]


def _frame(size, gates):
    """Factor off SWAPs, retaining the input order of unequal diagonal phases."""
    queue = validated_gates(gates, size, None, CoreArrays("plus", np.asarray))
    labels = list(range(size))
    logical = []
    count = 0
    for t, (_, gate, where) in enumerate(queue):
        count += 1
        # Casting to complex128 cannot recover bits lost when the diagonal
        # was formed. Bound the determinant error at the input precision.
        eps = np.finfo(gate.dtype).eps
        gate = np.asarray(gate, dtype=np.complex128)
        sites = tuple(labels[i] for i in where)
        if len(sites) == 2:
            gate = gate.reshape(4, 4)
            diagonal = gate[[0, 2, 1, 3]]
            if np.array_equal(diagonal, np.diag(diagonal.diagonal())):
                i, j = where
                labels[i], labels[j] = labels[j], labels[i]
                gate = diagonal
            elif not np.array_equal(gate, np.diag(gate.diagonal())):
                raise ValueError("Two-site gates must be diagonal or SWAP times diagonal.")
            # A separable phase has a rank-one table of diagonal entries.
            # Treating it as a contact would measure a bath spin even for
            # an identity or a bare SWAP, destroying later interference.
            phase = gate.diagonal().reshape(2, 2)
            a, b, c, d = phase.flat
            if abs(a * d - b * c) <= 8 * eps:
                # Keep both factors at the same physical gate index. A cut
                # for the Pauli estimator can never fall between them.
                logical.append((t, np.diag(phase[:, 0]), (sites[0],)))
                logical.append((t, np.diag(phase[0] / a), (sites[1],)))
                continue
        logical.append((t, gate.reshape(2 ** len(sites), -1), sites))
    return tuple(logical), tuple(labels), count


@np.errstate(under="ignore")  # logaddexp can safely drop a vanishing relative weight.
def _select(size, queue, probe, targets, width):
    """Time-ordered influence overlap, reserving shortest paths when they fit."""
    edges = [sites for _, _, sites in queue if len(sites) == 2]
    # Each contact adds half of the opposite influence. Keep the weights
    # and their time sum in log space so deep circuits preserve relative
    # scores across cuts. An unreachable site has log weight -infinity.
    log_half = np.log(0.5)
    f = np.full(size, -np.inf)
    f[probe] = 0
    forward = [f.copy()]
    paths = {probe: (probe,)}
    for i, j in edges:
        f[[i, j]] = np.logaddexp(f[[i, j]], log_half + f[[j, i]])
        forward.append(f.copy())
        for a, b in ((i, j), (j, i)):
            if a in paths and (b not in paths or len(paths[a]) + 1 < len(paths[b])):
                paths[b] = (*paths[a], b)
    back = np.full(size, -np.inf)
    back[list(targets)] = 0
    scores = back + forward.pop()
    for i, j in reversed(edges):
        back[[i, j]] = np.logaddexp(back[[i, j]], log_half + back[[j, i]])
        np.logaddexp(scores, back + forward.pop(), out=scores)
    if not np.all(np.isfinite(scores) | np.isneginf(scores)):
        raise FloatingPointError("Invalid OTOC influence score.")
    core = {probe, *targets}
    for target in targets:
        path = paths.get(target, ())
        if len(core.union(path)) <= width:
            core.update(path)
    for i in np.argsort(-scores, kind="stable"):
        if len(core) >= width:
            break
        core.add(int(i))
    return tuple(sorted(core))


def _zero(n, count):
    state = np.zeros((count,) + (2,) * n, dtype=complex)
    state.reshape(count, -1)[:, 0] = 1
    return state


def _apply(state, gate, axes):
    # Axis zero indexes histories. A shared gate broadcasts
    # over it, while a measured phase has one matrix per history.
    front = tuple(range(1, len(axes) + 1))
    physical = tuple(i + 1 for i in axes)
    local = np.moveaxis(state, physical, front)
    updated = gate @ local.reshape(len(state), gate.shape[-1], -1)
    return np.moveaxis(updated.reshape(local.shape), front, physical)


def _project(state, axis, coordinate):
    """Project and rescale one uniform coordinate for all future contacts (Eq. 17)."""
    view = np.moveaxis(state, axis + 1, 1)
    weights = np.sum(abs(view.reshape(len(state), 2, -1)) ** 2, axis=2)
    p = weights[:, 0] / weights.sum(axis=1)
    bit = (coordinate >= p).astype(int)
    # Reuse the conditional coordinate within this branch. At p=0 or p=1
    # the chosen branch always has unit mass since the input is in [0, 1).
    coordinate = (coordinate - bit * p) / np.where(bit, 1 - p, p)
    rows = np.arange(len(state))
    view[rows, 1 - bit] = 0
    view[rows, bit] /= np.sqrt(weights[rows, bit]).reshape((-1,) + (1,) * (state.ndim - 2))
    return bit, np.minimum(coordinate, np.nextafter(1.0, 0.0))


def _butterfly(state, queue, targets, cut=None, pauli=None):
    """Apply V†BV, optionally inserting the same Pauli at the cut in V and V†."""
    if pauli is not None:
        inserts = tuple((_PAULI[p], (i,)) for i, p in enumerate(pauli.T) if p.any())
        queue = queue[:cut] + inserts + queue[cut:]
    for op, axes in queue:
        state = _apply(state, op, axes)
    for axis in targets:
        state = np.flip(state, axis=axis + 1)
    for op, axes in reversed(queue):
        state = _apply(state, op.conj().swapaxes(-2, -1), axes)
    return state


def _echo(queue, initial, probe, targets, cut=None, pair=(None, None)):
    # With M=Z and M|0>=|0>, two Z measurements suffice for the C2
    # and C4 echoes. The same identity gives the direct Eq. 23 estimator.
    def measure(state):
        p = np.moveaxis(state, probe + 1, 1).reshape(len(state), 2, -1)
        z = np.sum(abs(p) ** 2, axis=2)
        return z[:, 0] - z[:, 1]

    first = _butterfly(initial, queue, targets, cut, pair[0])
    second = _butterfly(_apply(first, _PAULI[3], (probe,)), queue, targets, cut, pair[1])
    return measure(first), measure(second)


class OtocCoreSimulator:
    """First and second OTOCs of a Z probe and a product of X butterflies.

    Supply physical sites and a unitary gate stream on the all-zero state.
    Two-site gates must be diagonal, optionally followed by SWAP. The
    explicit core and bath clusters use moving labels, initially physical.
    Without an explicit core, core_size selects by time-ordered influence.
    The default is a full core. Unlisted bath sites form singletons.
    Each cluster evolves as a NumPy complex128 statevector between contacts.
    """

    def __init__(
        self,
        size,
        gates,
        *,
        probe,
        butterfly,
        core=None,
        core_size=None,
        bath_clusters=(),
        max_qubits=20,
    ):
        size = normalize_integer(size, name="size")
        cap = normalize_integer(max_qubits, name="max_qubits")
        if size < 1 or cap < 1:
            raise ValueError("size and max_qubits must be positive.")

        def group(sites, name):
            labels = normalize_integer_tuple(sites, name=name, allow_scalar=True)
            if (
                not labels
                or len(labels) != len(set(labels))
                or min(labels) < 0
                or max(labels) >= size
            ):
                raise ValueError(f"{name} must specify distinct sites in the circuit.")
            return labels

        probe = group((probe,), "probe")[0]
        butterfly = group(butterfly, "butterfly")
        self._queue, self.final_labels, self._gate_count = _frame(size, gates)
        targets = tuple(self.final_labels[i] for i in butterfly)
        required = {probe, *targets}
        if core is None:
            q = size if core_size is None else normalize_integer(core_size, name="core_size")
            if not len(required) <= q <= size:
                raise ValueError("core_size must fit the probe and transformed butterfly.")
            # Check before building the influence history. A full core
            # already fixes every label and needs no selection pass.
            if q > cap:
                raise ValueError("Core exceeds max_qubits.")
            core = (
                tuple(range(size)) if q == size else _select(size, self._queue, probe, targets, q)
            )
        elif core_size is not None:
            raise ValueError("Specify core or core_size, not both.")
        else:
            core = group(core, "core")
        if not required.issubset(core):
            raise ValueError("Core must contain the probe and transformed butterfly.")
        self.core = core
        self._probe = core.index(probe)
        self._targets = tuple(core.index(i) for i in targets)
        used = set(core)
        clusters = []
        for sites in bath_clusters:
            cluster = group(sites, "bath cluster")
            if used.intersection(cluster):
                raise ValueError("Bath clusters and the core must be disjoint.")
            clusters.append(cluster)
            used.update(cluster)
        clusters.extend((i,) for i in range(size) if i not in used)
        self.bath_clusters = tuple(clusters)
        if max(map(len, (core, *clusters))) > cap:
            raise ValueError("Core or bath cluster exceeds max_qubits.")
        self._owner = {
            i: (k, axis)
            for k, sites in enumerate((core, *clusters))
            for axis, i in enumerate(sites)
        }

    def _history(self, coordinates):
        states = [_zero(len(c), len(coordinates)) for c in self.bath_clusters]
        queue, contacts = [], []
        for t, op, sites in self._queue:
            owners, axes = zip(*(self._owner[i] for i in sites))
            if all(k == 0 for k in owners):
                queue.append((t, op, axes))
            elif len(set(owners)) == 1:
                k = owners[0] - 1
                states[k] = _apply(states[k], op, axes)
            else:
                # A measured boundary leaves a diagonal one-site unitary,
                # including any one-body phases. Between bath clusters only
                # a scalar phase survives projection of both endpoints.
                for side, owner in enumerate(owners):
                    if owner:
                        k = owner - 1
                        bit, coordinates[:, k] = _project(states[k], axes[side], coordinates[:, k])
                        contacts.append((t, sites[side], 1 - 2 * bit))
                        if owners[1 - side] == 0:
                            phase = op.diagonal().reshape(2, 2)
                            values = (phase.T if side else phase)[bit]
                            queue.append((t, values[:, :, None] * np.eye(2), (axes[1 - side],)))
        return queue, contacts

    def run(
        self, *, histories=1, seed=0, sampling="sobol", pauli_pairs=0, cut=None, batch_size=1
    ) -> OtocResult:
        """Return C2, C4, individual history estimates and sampled contact signs.

        For pauli_pairs > 0, sample independent uniform Pauli pairs on each
        conditional core after cut physical gates, returning diagonal and
        off-diagonal C4 as well. This direct estimator uses no Pauli pool.
        With a bath, scrambled Sobol sampling requires SciPy and a power
        of two histories. Each call starts fresh. Samples have shape
        (histories, 2) in C2, C4 order. Contacts are grouped by history
        as (zero-based physical gate index, moving bath label, Z sign).
        batch_size bounds simultaneous histories. Ket memory grows linearly
        in this value. The random streams are indexed in history order.
        """
        count = normalize_integer(histories, name="histories")
        batch = normalize_integer(batch_size, name="batch_size")
        if batch < 1:
            raise ValueError("batch_size must be positive.")
        pairs = normalize_integer(pauli_pairs, name="pauli_pairs")
        if count < 1 or pairs < 0 or sampling not in ("sobol", "random"):
            raise ValueError("Use positive histories, nonnegative pauli_pairs and sobol or random.")
        if (cut is None) != (pairs == 0):
            raise ValueError("Supply cut exactly when requesting Pauli pairs.")
        if pairs:
            cut = normalize_integer(cut, name="cut")
            if not 0 <= cut <= self._gate_count:
                raise ValueError("Invalid physical gate cut.")
            # Preserve history-major RNG order without materializing an
            # arbitrarily large (histories, pairs, 2, core) array. A history
            # longer than one panel must finish before drawing the next.
            capacity = max(1, _PAULI_DRAW_LIMIT // (2 * len(self.core)))
            batch = min(batch, max(1, capacity // pairs))
        dim = len(self.bath_clusters)
        # Changing the number of Pauli pairs must leave the bath histories
        # and the unmodified C2 and C4 estimates reproducible.
        bath_seed, pair_seed = np.random.SeedSequence(seed).spawn(2)
        rng = np.random.default_rng(pair_seed)
        if sampling == "sobol" and dim:
            if count & (count - 1):
                raise ValueError("Sobol histories must be a power of two.")
            from scipy.stats import qmc

            points = qmc.Sobol(
                dim, scramble=True, seed=np.random.default_rng(bath_seed)
            ).random_base2(count.bit_length() - 1)
        else:
            points = np.random.default_rng(bath_seed).random((count, dim))
        values = np.empty((count, 2))
        signs = []
        diagonal = np.zeros(count)
        for start in range(0, count, batch):
            region = slice(start, start + batch)
            n = len(points[region])
            initial = _zero(len(self.core), n)
            history, contacts = self._history(points[region])
            signs.extend(tuple((t, label, int(z[i])) for t, label, z in contacts) for i in range(n))
            queue = tuple((op, axes) for _, op, axes in history)
            values[region] = np.stack(_echo(queue, initial, self._probe, self._targets), axis=1)
            if pairs:
                offset = sum(t < cut for t, _, _ in history)
                for first in range(0, pairs, capacity):
                    width = min(capacity, pairs - first)
                    draws = rng.integers(4, size=(n, width, 2, len(self.core)))
                    for pair in draws.transpose(1, 2, 0, 3):
                        diagonal[region] += _echo(
                            queue, initial, self._probe, self._targets, offset, pair
                        )[1]
                    del draws, pair
                diagonal[region] /= pairs
        c2, c4 = np.mean(values, axis=0)
        result = OtocResult(c2=float(c2), c4=float(c4), samples=values, contacts=tuple(signs))
        if pairs:
            avg = float(np.mean(diagonal))
            result.update(c4_diag=avg, c4_off=float(c4 - avg), diagonal_samples=diagonal)
        return result
