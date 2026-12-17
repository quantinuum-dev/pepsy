"""Bounded CMA-ES retries for exact layered DMT overlaps."""

from dataclasses import dataclass
from math import isfinite, log10, log2
from time import perf_counter

import autoray as ar
import cotengra as ctg
import numpy as np

from ...fitting._density_objective import _contraction_layout
from ...tensors.contractions import _resolve_optlib


_RETRY_SECONDS = 0.25
_SINGLE_GATE_RETRY_SECONDS = 1.0


@dataclass(frozen=True)
class _OverlapObjective:
    """Rank affordable trees first, using combo-64 within that group."""

    fixed_flops: int
    limits: tuple
    flop_factor: int
    itemsize: int

    def fits(self, flops, peak):
        log_flops, peak_bytes = self.limits
        work = self.fixed_flops + self.flop_factor * flops
        return ((log_flops is None or work == 0 or log10(work) <= log_flops)
                and (peak_bytes is None or peak * self.itemsize <= peak_bytes))

    def overrun(self, flops, peak):
        log_flops, peak_bytes = self.limits
        work = self.fixed_flops + self.flop_factor * flops
        flop_overrun = 0 if log_flops is None or work == 0 else log10(work) - log_flops
        peak_overrun = 0 if peak_bytes is None else log10(peak * self.itemsize / peak_bytes)
        return max(0, flop_overrun, peak_overrun)

    def __call__(self, trial):
        tree = trial["tree"]
        trial.update(tree.contract_stats())
        combo = log2(1 + trial["flops"] + 64 * trial["write"])
        rank = combo / (1 + combo)
        peak = tree.peak_size()
        if self.fits(trial["flops"], peak):
            return rank
        return 2 + self.overrun(trial["flops"], peak) + 0.001 * rank


def _search_overlap_tree(network, objective, max_trials, max_seconds):
    # The rate cutoff can expire before the first result on a cold worker.
    # Allow several cheap trials within a fixed time and avoid worker startup.
    optlib = _resolve_optlib("cmaes")
    search = ctg.HyperOptimizer(
        minimize=objective, optlib=optlib, max_repeats=max_trials,
        max_time=max_seconds, parallel=False, progbar=False, on_trial_error="ignore",
        simulated_annealing_opts=None, slicing_opts=None, reconf_opts=None, slicing_reconf_opts=None,
    )
    started = perf_counter()
    try:
        tree = network.contraction_tree(optimize=search, output_inds=())
    except KeyError as exc:
        if exc.args != ("tree",) or any(isfinite(score) for score in search.scores):
            raise
        tree = None
    report = dict(trials=len(search.scores), valid_trials=sum(map(isfinite, search.scores)),
                  max_trials=max_trials, max_seconds=max_seconds, seconds=perf_counter() - started,
                  optimizer=optlib)
    return tree, report


def _can_retry_overlap(optimize, max_trials):
    return (max_trials > 0 and isinstance(optimize, (ctg.HyperOptimizer, ctg.ReusableHyperOptimizer))
            and not getattr(optimize, "cache_only", False))


def _retry_overlap_tree(network, initial, fixed_flops, limits, max_trials, cache, *, single_gate):
    """Repair an over-budget path, retaining the closest trial for diagnostics."""
    dtype = np.dtype(ar.get_dtype_name(network.tensors[0].data))
    objective = _OverlapObjective(fixed_flops, limits, 4 if dtype.kind == "c" else 2, dtype.itemsize)
    max_seconds = _SINGLE_GATE_RETRY_SECONDS if single_gate else _RETRY_SECONDS
    key = (_contraction_layout(network), objective, max_trials, max_seconds)
    if key in cache:
        cache.move_to_end(key)
        path, report = cache[key]
        tree = None if path is None else network.contraction_tree(optimize=path, output_inds=())
        report = dict(report, cached=True)
    else:
        _, peak_bytes = limits
        input_bytes = sum(t.size for t in network.tensors) * dtype.itemsize
        if peak_bytes is not None and input_bytes > peak_bytes:
            tree = None
            report = dict(trials=0, valid_trials=0, max_trials=max_trials, seconds=0.,
                          reason="unsliced overlap inputs exceed the peak byte limit", input_bytes=input_bytes)
        else:
            tree, report = _search_overlap_tree(network, objective, max_trials, max_seconds)
        path = None if tree is None else tree.get_path()
        report = dict(report, cached=False)
        cache[key] = path, report
        if len(cache) > 128:
            cache.popitem(last=False)

    if tree is None:
        return initial, dict(report, feasible=False)
    flops, peak = tree.total_flops(), tree.peak_size()
    feasible = objective.fits(flops, peak)
    overrun = objective.overrun(flops, peak)
    original_overrun = objective.overrun(initial.total_flops(), initial.peak_size())
    if feasible or overrun < original_overrun:
        initial = tree
    return initial, dict(report, feasible=feasible)
