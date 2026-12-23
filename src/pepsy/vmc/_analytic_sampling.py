"""Chain-preserving diagnostics and bounded sampling for analytical PEPS."""

from dataclasses import dataclass
from numbers import Real

import numpy as np

from ._analytic_parallel import parallel
from .api import VMCSamples


@dataclass(frozen=True, kw_only=True)
class AdaptiveSamplingConfig:
    """Extend complete chains up to a per-chain limit, testing training draws only."""

    max_draws_per_chain: int
    target_ess: float | None = None
    max_split_rhat: float | None = None
    require_convergence: bool = False

    def __post_init__(self):
        if type(self.max_draws_per_chain) is not int or self.max_draws_per_chain < 2:
            raise ValueError("max_draws_per_chain must be an integer of at least two")
        if self.target_ess is None and self.max_split_rhat is None:
            raise ValueError("Specify target_ess or max_split_rhat")
        for name in ("target_ess", "max_split_rhat"):
            value = getattr(self, name)
            if value is not None:
                if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
                    raise ValueError(f"{name} must be a finite real number")
                object.__setattr__(self, name, float(value))
        if self.target_ess is not None and self.target_ess <= 0:
            raise ValueError("target_ess must be positive and finite")
        if self.max_split_rhat is not None and (
            self.max_split_rhat < 1 or self.max_draws_per_chain < 4
        ):
            raise ValueError("max_split_rhat requires a finite limit >= 1 and at least four draws")
        if type(self.require_convergence) is not bool:
            raise TypeError("require_convergence must be a boolean")

    def satisfied(self, mixing):
        """An unavailable requested statistic cannot establish adequate mixing."""
        for stats in mixing.values():
            if self.target_ess is not None and (
                stats["ess"] is None or stats["ess"] < self.target_ess
            ):
                return False
            if self.max_split_rhat is not None and (
                stats["split_rhat"] is None or stats["split_rhat"] > self.max_split_rhat
            ):
                return False
        return True


def validate_controls(adaptive, sampling, chains, signs, sites):
    if adaptive is not None:
        if not isinstance(adaptive, AdaptiveSamplingConfig):
            raise TypeError("adaptive must be an AdaptiveSamplingConfig")
        if chains < 2 or adaptive.max_draws_per_chain < sampling.n_samples_per_chain:
            raise ValueError("Require two training chains and a cap covering the initial draws")
        if (
            adaptive.target_ess is not None
            and adaptive.target_ess > chains * adaptive.max_draws_per_chain
        ):
            raise ValueError("target_ess exceeds the maximum training sample count")
    if signs is None:
        return None
    signs = np.asarray(signs)
    if signs.shape != (sites,) or not np.all((signs == 1) | (signs == -1)):
        raise ValueError("imbalance_signs must provide one +/-1 value per site")
    return signs.astype(np.int8)


def _rank_rhat(x):
    # Midranks are essential for highly tied spin counts. Transform the
    # distinct values only, including in the NumPy-only installation.
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    if len(counts) == 1:
        return None
    ranks = counts.cumsum() - (counts - 1) / 2
    p = (ranks - 0.375) / (x.size + 0.25)
    try:
        from scipy.special import ndtri
    except ImportError:
        from statistics import NormalDist

        normal = NormalDist()
        quantiles = np.array([normal.inv_cdf(v) for v in p])
    else:
        quantiles = ndtri(p)
    z = quantiles[inverse].reshape(x.shape)
    if not np.any(np.ptp(z, axis=0)):
        # Different chains frozen at different values have unbounded R-hat.
        return np.inf
    within = z.var(axis=0, ddof=1).mean()
    return float(np.sqrt(1 - 1 / len(z) + z.mean(axis=0).var(ddof=1) / within))


def chain_statistics(values):
    """Report chain-mean precision and rank-normalized folded split R-hat."""
    x = np.asarray(values, dtype=float)
    draws, chains = x.shape
    if not np.isfinite(x).all():
        raise FloatingPointError("Nonfinite chain observable")
    result = dict(mean=float(x.mean()), stderr=None, ess=None, split_rhat=None)
    if chains < 2:
        return result
    means = x.mean(axis=0)
    variance = means.var(ddof=1) / chains if np.ptp(means) else 0.0
    result["stderr"] = float(np.sqrt(variance))
    if draws > 1 and variance > 0 and np.any(np.ptp(x, axis=0)):
        result["ess"] = min(float(x.size), float(x.var(ddof=1) / variance))
    if draws >= 4:
        half = draws // 2
        split = np.concatenate((x[:half], x[-half:]), axis=1)
        bulk = _rank_rhat(split)
        folded = _rank_rhat(abs(split - np.median(split)))
        # A binary observable can have constant folded ranks. Its bulk
        # diagnostic still applies. Keep missing or infinite values JSON-safe.
        rhat = max((v for v in (bulk, folded) if v is not None), default=np.inf)
        if np.isfinite(rhat):
            result["split_rhat"] = rhat
    return result


def spin_statistics(configs, edges, signs):
    result = {"magnetization": chain_statistics(configs.mean(axis=2))}
    if len(edges):
        a, b = edges.T
        result["wall_length"] = chain_statistics((configs[..., a] != configs[..., b]).sum(2))
    if signs is not None:
        result["imbalance"] = chain_statistics((configs * signs).mean(axis=2))
    return result


def sample_chains(model, env, sampling, initial, mix, stage, seed, train_chains, adaptive, signs):
    """Grow prefixes without repeating burn-in, resetting RNGs or refitting the Gram."""
    n = sampling.n_chains
    ids = np.array_split(np.arange(n), model.size)[model.rank]
    batch = sampling.chunk_size or model.chunk_size
    walkers = {}
    first = sampling.n_samples_per_chain
    limit = first if adaptive is None else adaptive.max_draws_per_chain
    # Standalone samples do not need gradients. For longer TDVP chains,
    # delayed contraction would evict the useful prefixes of early draws.
    retain = train_chains is not None and model.cache_size and limit > 1

    def extend(count):
        out = np.empty((count, len(ids), model.n_sites), np.int8)
        accepted = moved = 0
        for i in range(0, len(ids), batch):
            group = ids[i : i + batch]
            if i not in walkers:
                rngs = [np.random.default_rng([seed, stage, int(k)]) for k in group]
                x = (
                    np.stack([r.choice([-1, 1], model.n_sites) for r in rngs])
                    if initial is None
                    else initial[group]
                )
                bits = env.bits(x)
                amp = env.amplitudes(bits)
                if not np.all(np.isfinite(amp) & (amp != 0)):
                    raise ValueError("Provide initial spins with finite nonzero amplitudes")
                walkers[i] = bits, amp, rngs
            bits, amp, rngs = walkers[i]
            for draw in range(count):
                burn = sampling.burn_in if completed == 0 and draw == 0 else 0
                for _ in range(sampling.thin + burn):
                    a, m = env.sweep(bits, amp, rngs, mix)
                    accepted += int(a)
                    moved += int(m)
                part = out[draw, i : i + len(group)]
                part[:] = 1 - 2 * bits[:, model.present]
                if retain:
                    env.retain(part, model.chunk_size)
        return out, accepted, moved

    completed = accepted = moved = rounds = 0
    target = first
    configs = None
    while True:
        local = parallel(model.comm, lambda: extend(target - completed))
        parts = [local] if model.comm is None else model.comm.allgather(local)
        blocks, a, m = zip(*parts)
        next_draws = np.concatenate(blocks, axis=1)
        configs = next_draws if configs is None else np.concatenate((configs, next_draws))
        accepted += sum(a)
        moved += sum(m)
        completed = target
        rounds += 1
        # Broadcast one result even on heterogeneous nodes. Small rounding
        # differences at a threshold must never split an MPI collective.
        mixing = parallel(
            model.comm,
            lambda: spin_statistics(configs[:, :train_chains], model.edges, signs),
            root=True,
        )
        if adaptive is None:
            status = "fixed"
            break
        if adaptive.satisfied(mixing):
            status = "target_met"
            break
        if completed == limit:
            if adaptive.require_convergence:
                raise FloatingPointError(
                    f"Mixing targets unmet after {completed} draws per chain: {mixing}"
                )
            status = "limit_reached"
            break
        target = min(2 * completed, limit)
    total = n * (sampling.burn_in + completed * sampling.thin)
    return VMCSamples(
        configs,
        n_samples_per_chain=completed,
        n_chains=n,
        acceptance_rate=accepted / total,
        diagnostics=dict(
            move_rate=moved / total,
            mixing=mixing,
            sampling_status=status,
            sampling_rounds=rounds,
            draws_per_chain=completed,
        ),
    )
