"""Phase transport and connected correlations for two real-time branches."""

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit


class TDVPPhase:
    """Restore Schrödinger phase to a sequence of normalized TDVP states.

    Supply the overlap between consecutive raw states and the real energy at
    each endpoint. Overlaps define parallel transport. Trapezoidal integration
    of the energy supplies the dynamical phase. The initial phase is retained.
    """

    def __init__(self, time, energy):
        self.time, self.energy = float(time), float(energy)
        if not np.isfinite([self.time, self.energy]).all():
            raise ValueError("Initial time and energy must be finite.")
        self.parallel_phase = 1. + 0j
        self.dynamical_phase = 0.

    @property
    def factor(self):
        """Complex factor multiplying the current raw state."""
        return self.parallel_phase * np.exp(1j * self.dynamical_phase)

    def advance(self, time, overlap, energy):
        """Advance with ``overlap = <raw_previous|raw_current>``."""
        time, energy, overlap = float(time), float(energy), complex(overlap)
        if not np.isfinite([time, energy]).all() or time <= self.time:
            raise ValueError("The next time must increase and the energy must be finite.")
        if not np.isfinite(overlap) or overlap == 0:
            raise ValueError("Phase transport requires a finite, nonzero consecutive overlap.")
        self.parallel_phase *= overlap.conjugate() / abs(overlap)
        self.dynamical_phase -= (self.energy + energy) * (time - self.time) / 2
        self.time, self.energy = time, energy
        return self.factor


class BornBridge:
    """Normalized transition estimates from amplitudes on two Born batches.

    Each batch has two columns, ``(log reference, log branch)``. Its rows
    are drawn from the reference or branch Born distribution respectively.
    Zero amplitudes have log magnitude ``-inf``. The two batches have equal
    mixture weights regardless of size. Supply ``log_norm_ratio`` (branch
    over reference) if it is known, including for disjoint supports.
    """

    def __init__(self, reference_batch, branch_batch, *, log_norm_ratio=None):
        batches = tuple(np.array(batch, dtype=complex) for batch in (reference_batch, branch_batch))
        for own, logs in enumerate(batches):
            if (logs.ndim != 2 or logs.shape[1] != 2 or not len(logs)
                    or not np.all(np.isfinite(logs.real) | np.isneginf(logs.real))
                    or not np.isfinite(logs.imag).all() or not np.isfinite(logs[:, own].real).all()):
                raise ValueError("Expected two nonempty log-amplitude batches on their own Born supports.")

        if log_norm_ratio is None:
            delta = tuple(batch[:, 1].real - batch[:, 0].real for batch in batches)
            shared = tuple(d[np.isfinite(d)] for d in delta)
            if not all(map(len, shared)):
                raise ValueError("Both Born batches need shared support to estimate the norm ratio.")

            def balance(ratio):
                return expit(2 * (delta[0] - ratio)).mean() - expit(2 * (ratio - delta[1])).mean()

            margin = 32. + np.log(max(map(len, batches)))
            log_norm_ratio = brentq(balance, min(d.min() for d in shared) - margin,
                                   max(d.max() for d in shared) + margin)
        self._log_norm_ratio = float(log_norm_ratio)
        if not np.isfinite(self.log_norm_ratio):
            raise ValueError("The log norm ratio must be finite.")

        self._batches = batches
        self._denominators = []
        for a, b in (batch.T for batch in batches):
            b_magnitude = b.real - self.log_norm_ratio
            scale = np.maximum(a.real, b_magnitude)
            denominator = np.logaddexp(2 * (a.real - scale), 2 * (b_magnitude - scale))
            self._denominators.append((scale, denominator))

    @property
    def log_norm_ratio(self):
        """Estimated or supplied log ratio of the raw branch and reference norms."""
        return self._log_norm_ratio

    @property
    def overlap(self):
        """Estimate the normalized overlap ``<reference|branch>``."""
        return self.matrix_element(*(batch[:, 1] for batch in self._batches))

    def matrix_element(self, acted_reference_batch, acted_branch_batch):
        """Estimate ``<reference|A|branch>`` from logs of ``A @ branch`` on both batches."""
        value = 0j
        for logs, (scale, denominator), acted in zip(
            self._batches, self._denominators, (acted_reference_batch, acted_branch_batch), strict=True,
        ):
            a = logs[:, 0]
            acted = np.asarray(acted, dtype=complex)
            if (acted.shape != a.shape or not np.isfinite(acted.imag).all()
                    or not np.all(np.isfinite(acted.real) | np.isneginf(acted.real))):
                raise ValueError("Expected one operated-branch log amplitude for each sampled configuration.")
            magnitude = (a.real - scale) + (acted.real - self.log_norm_ratio - scale) - denominator
            value += np.exp(magnitude + 1j * (acted.imag - a.imag)).mean()
        return complex(value)


def connected_two_time_correlation(reference, branch, observable, *, insertion_norm=1.,
                                   reference_samples=None, branch_samples=None):
    """Measure a connected correlation from two phase-restored state vectors.

    ``branch`` evolves the normalized connected insertion at the earlier time.
    ``insertion_norm`` restores its original norm. ``observable`` acts through
    matrix multiplication and is Hermitian. Optional configuration indices must
    be drawn from the Born distribution of their own branch. The two batches
    form an equal mixture for transition estimates. Norms and amplitudes still
    come from the supplied full vectors.
    """
    reference = np.asarray(reference).reshape(-1)
    branch = np.asarray(branch).reshape(-1)
    norms = np.array([np.linalg.norm(reference), np.linalg.norm(branch)])
    insertion_norm = float(insertion_norm)
    if (reference.shape != branch.shape or not np.isfinite(norms).all()
            or np.any(norms == 0) or not np.isfinite(insertion_norm) or insertion_norm < 0):
        raise ValueError("Expected compatible nonzero states and a finite, nonnegative insertion norm.")
    reference, branch = reference / norms[0], branch / norms[1]
    acted_reference = observable @ reference
    acted_branch = observable @ branch
    if reference_samples is None and branch_samples is None:
        mean = np.vdot(reference, acted_reference).real
        return insertion_norm * np.vdot(reference, acted_branch - mean * branch)
    if reference_samples is None or branch_samples is None:
        raise ValueError("Supply Born samples from both branches.")
    batches = []
    for samples, vector in ((reference_samples, reference), (branch_samples, branch)):
        indices = np.asarray(samples).reshape(-1)
        if (not np.issubdtype(indices.dtype, np.integer) or not indices.size
                or np.any(indices < 0) or np.any(indices >= vector.size)
                or np.any(vector[indices] == 0)):
            raise ValueError("Sample indices must be nonempty integers on the branch's Born support.")
        batches.append(indices)
    reference_indices = batches[0]
    mean = np.mean(acted_reference[reference_indices] / reference[reference_indices]).real
    centered_branch = acted_branch - mean * branch
    value = 0j
    for indices in batches:
        a, b = reference[indices], branch[indices]
        scale = np.maximum(abs(a), abs(b))
        a, b = a / scale, b / scale
        value += np.mean(a.conj() * (centered_branch[indices] / scale) / (abs(a)**2 + abs(b)**2))
    return insertion_norm * value
