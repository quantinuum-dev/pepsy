"""Experimental sparse scalar patch sweeps and diagnostics."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import exp2, floor, frexp, fsum, log2
from numbers import Real
from random import Random

import numpy as np

from .._internal.validation import normalize_integer
from ._frontier_kernels import advance, future_scores, project


@dataclass(frozen=True)
class FrontierTrial:
    """One BP-basis proposal, identified by its original patch position."""

    step: int
    width: int
    branches: int
    candidates: int
    retained: int
    loss: float
    objective: float


@dataclass(frozen=True)
class FrontierStats:
    """Counts for one patch. The weight fraction is measured before reweighting."""

    step: int
    width: int
    branches: int
    candidates: int
    retained: int
    sampled: int
    retained_weight_fraction: float
    trials: tuple[FrontierTrial, ...] = ()


def frontier_options(options):
    if options is None:
        raise ValueError("boundary='frontier' requires frontier_options with max_states")
    if not isinstance(options, Mapping):
        raise TypeError("frontier_options must be a mapping")
    if "basis" in options:
        from ._frontier_basis import bp_frontier_options

        return bp_frontier_options(options)
    unknown = set(options) - {"max_states", "selection", "seed", "lookahead"}
    if unknown:
        raise ValueError(f"Unknown frontier_options: {unknown}")
    if "max_states" not in options:
        raise ValueError("frontier_options must specify max_states")
    k = normalize_integer(options["max_states"], name="max_states")
    if k < 1:
        raise ValueError("max_states must be positive")
    selection = options.get("selection", "topk")
    if selection not in ("topk", "reweighted"):
        raise ValueError("selection must be 'topk' or 'reweighted'")
    seed = options.get("seed")
    if seed is not None:
        seed = normalize_integer(seed, name="seed")
        if selection != "reweighted":
            raise ValueError("seed requires selection='reweighted'")
    alpha = options.get("lookahead", 0.0)
    if isinstance(alpha, bool) or not isinstance(alpha, Real) or not 0 <= alpha <= 1:
        raise ValueError("lookahead must be a number between 0 and 1")
    return {"max_states": k, "selection": selection, "seed": seed, "lookahead": float(alpha)}


def validate_network(tn):
    """Gate before any conversion that could detach gradients or lose signs."""
    if tn.outer_inds():
        raise ValueError("Frontier contraction requires a closed scalar network")
    for tensor in tn.tensors:
        a = tensor.data
        if not isinstance(a, (np.ndarray, np.generic)) or a.dtype.kind not in "biuf":
            raise TypeError("Frontier contraction requires real NumPy arrays")
        if not np.isfinite(a).all() or np.any(a < 0):
            raise ValueError("Frontier contraction requires finite nonnegative tensors")


def _scale_arrays(tn):
    """Separate lossless power-of-two scales before both scoring and absorption."""
    arrays, shifts = {}, []
    for tid, tensor in tn.tensor_map.items():
        data = np.asarray(tensor.data, dtype=np.float64)
        mantissa, shift = frexp(float(np.max(data, initial=0.)))
        if mantissa == .5:
            # Leave unit copy tensors and scalar identities unchanged.
            shift -= 1
        if shift:
            # Do not erase a tiny but viable path alongside a huge entry.
            if shift < 0 or np.min(data, where=data > 0, initial=np.inf) >= np.ldexp(
                    np.finfo(float).tiny, shift):
                data = np.ldexp(data, -shift)
                shifts.append(shift)
        arrays[tid] = data
    return arrays, sum(shifts)


def contract_frontier(tn, steps, options, marginals, *, return_report, strip_exponent=False):
    """Carry a state-indexed weight vector and one integer row per live leg."""
    validate_network(tn)
    dtype = np.result_type(*(t.data.dtype for t in tn.tensors))
    if dtype.kind != "f":
        dtype = np.dtype(float)
    k = options["max_states"]
    rng = Random(options["seed"]) if options["selection"] == "reweighted" else None
    arrays, shift = _scale_arrays(tn)
    labels = np.empty((0, 1), dtype=np.intp)
    weights = np.zeros(1)
    previous = ()
    pending = set(tn.tensor_map)
    stats = []
    for step, (added, after) in enumerate(steps):
        if not added:
            continue
        pending.difference_update(added)
        labels, weights, cost = advance(tn, arrays, added, previous, after, labels, weights,
                                       marginals, return_report)
        candidates = weights
        sampled, chosen = 0, None
        if len(weights) > k:
            scores = weights
            if options["lookahead"]:
                scores = future_scores(tn, arrays, pending, after, labels, weights, options["lookahead"])
            labels, weights, chosen, sampled = project(labels, weights, scores, k, rng)
        if return_report:
            calls, flops, peak, branches = cost
            fraction = float(bool(len(weights)))
            if chosen is not None:
                relative = np.exp2(candidates - candidates.max())
                fraction = float(relative[chosen].sum() / relative.sum())
            detail = FrontierStats(step, len(after), branches, len(candidates), len(weights),
                                   sampled, fraction)
            stats.append((step, calls, flops, peak, detail))
        if not len(weights):
            # Extinct stochastic realizations contribute zero to the mean.
            zero = dtype.type(0)
            return ((zero, 0.) if strip_exponent else zero), stats
        previous = after
    total = fsum((weights[0], shift, float(tn.exponent) * log2(10)))
    if strip_exponent:
        exponent = floor(total / log2(10))
        return (dtype.type(exp2(total - exponent * log2(10))), exponent), stats
    return dtype.type(exp2(total)), stats
