"""Exact one-cut rank limits for the mirrored chain used in ccs_hubbard_convergence.

Run python -m examples.ccs_hubbard_schmidt --length 8 > spectrum.csv.
"""

import argparse
import csv
from math import comb
import sys

import numpy as np

from pepsy.optimizers import FermionicCoreSimulator
from pepsy.optimizers.ccs import _fermion_sector as sector


def _groups(occupations, cut, xp):
    # Restricting the lexicographic combinations to one left charge
    # enumerates a Cartesian product, with the right index varying first.
    numbers = occupations[:, :cut].sum(axis=1)
    return [
        (comb(cut, charge), xp.flatnonzero(numbers == charge))
        for charge in range(cut + 1)
        if xp.any(numbers == charge)
    ]


def weights(state, up, down, cut, xp=np):
    """Squared Schmidt coefficients, normalized and sorted across spin charges."""
    if not 0 < cut < up.shape[1]:
        raise ValueError("A cut must have sites on both sides.")
    sectors = []
    down_groups = _groups(down, cut, xp)
    for u, rows in _groups(up, cut, xp):
        for d, cols in down_groups:
            # Move right-up past left-down. The fermionic sign is constant
            # within this charge block, so it cancels in the reduced state.
            block = state[xp.ix_(rows, cols)].reshape(u, len(rows) // u, d, len(cols) // d)
            matrix = block.transpose(0, 2, 1, 3).reshape(u * d, -1)
            if matrix.shape[0] > matrix.shape[1]:
                matrix = matrix.T
            sectors.append(xp.linalg.eigvalsh(matrix @ matrix.conj().T))
            del block, matrix
    values = xp.concatenate(sectors)
    if xp is not np:
        values = xp.asnumpy(values)
    if (
        not np.isfinite(values).all()
        or values.min() < -1e-11
        or abs(values.sum() - 1) > 1e-10
    ):
        raise FloatingPointError("Invalid full-sector reduced spectrum.")
    values = np.maximum(values, 0)
    return np.sort(values / values.sum())[::-1]


def study(length, interaction, device, cuts, ranks, steps):
    """Measure the best state overlap possible at each requested cut separately."""
    if length < 2 or length % 2 or any(not 0 < c < length for c in cuts):
        raise ValueError("Use an even chain length and interior cuts.")
    if not steps or min(steps) < 0 or sorted(set(steps)) != list(steps):
        raise ValueError("Read steps must be nonnegative and strictly increasing.")
    if not ranks or min(ranks) < 1:
        raise ValueError("Ranks must be positive.")
    initial = ((0, 1), (1, 0)) * (length // 2)
    sim = FermionicCoreSimulator(
        initial, core_size=length, t=1, U=interaction, formula="mirrored",
        max_sector_size=2**28, device=device,
    )

    def readout(state, up, down, xp):
        return {cut: weights(state, up, down, cut, xp) for cut in cuts}

    circuit = (initial, *sim._circuit(0.2))
    series = sector.evolve_region(circuit, steps, True, device=device, readout=readout)
    for step, spectra in series:
        for cut, spectrum in spectra.items():
            # Sum from the tail, avoiding loss of precision near unit fidelity.
            tail = np.r_[np.cumsum(spectrum[::-1])[::-1], 0.0]
            for chi in ranks:
                yield dict(
                    length=length, interaction=interaction, step=step, time=0.2 * step,
                    cut=cut, chi=chi, discarded_weight=tail[min(chi, len(spectrum))],
                    rank_for_99_percent=int(np.count_nonzero(tail > 0.01)),
                    rank_for_999_percent=int(np.count_nonzero(tail > 0.001)),
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--length", type=int, default=8)
    parser.add_argument("--interaction", type=float, default=-2)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--cuts", nargs="+", type=int)
    parser.add_argument("--ranks", nargs="+", type=int, default=(16, 64, 128, 256, 512, 1024))
    parser.add_argument("--steps", nargs="+", type=int, default=(5, 10, 15, 20, 25, 30))
    args = parser.parse_args()
    if args.cuts is None:
        args.cuts = [args.length // 2]
    writer = None
    for row in study(**vars(args)):
        if writer is None:
            writer = csv.DictWriter(sys.stdout, row.keys())
            writer.writeheader()
        writer.writerow(row)
        sys.stdout.flush()
