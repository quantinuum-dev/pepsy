# 2026-12-19 — Patch contraction agent skill

- **Scope.** Record fixed-point tree cancellation, disconnected
  factorization, and overlap coefficient merging for agents working
  on patch contractions.
- **Baseline.** Pepsy `develop` at `6f7ffbc`.

The [patch-contraction skill](../.github/skills/patch-contraction/SKILL.md)
routes through the existing maintainer and agent bundle. It gives the
leaf reduction identity and distinguishes verified fixed-point caps
from fixed caps supplied after a finite number of BP sweeps.

The public `autoreduce=True` path already prunes each normalized BP
region. On the seed-17 4×4×4 strip cover, it reported 207 region jobs
versus 455 unpruned, excluding BP normalization work. The log estimates
agreed within $1.3\times10^{-12}$ with converged caps and differed by
$9.5\times10^{-6}$ with four-sweep caps. The
[Patchwork prototype](2026-12-19-sparse-patchwork-windows.md) counted
retained singleton factors as well as core contractions in its 263
regions.

In a two-patch example where each patch had a different leaf on the
same cycle, the current pruning path ran three jobs on the same
reduced cycle. Combining the coefficients would schedule one job.
A two-bond parallel-edge control retained its cycle and agreed
with the unpruned scalar. Both skill validators, the repository
catalog validator, and whitespace checks passed.
