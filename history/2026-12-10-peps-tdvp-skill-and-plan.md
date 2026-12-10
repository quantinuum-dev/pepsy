# 2026-12-10 — PEPS TDVP skill and implementation plan

The local `develop` worktree at `185d168` adds the
[PEPS TDVP skill](../.github/skills/peps-tdvp/SKILL.md) to the selection
router, skill catalog, and upload manifest. The skill covers deterministic
velocities, frozen boundary maps, backend parity, and quench diagnostics.

The [design and plan](../docs/development/plans/peps_tdvp.md) records the
projected least-squares solve, explicit tangent contractions, and midpoint
update. The [TFIM time study](2026-12-10-peps-tdvp-tfim-refinement.md#higher-boundary-caps-over-time)
supports short-time accuracy and shows the remaining late-time error.
The next comparisons vary retained rank and time step, alongside profiling
to guide a factored-column implementation.

The skill validators, catalog validator, local links, six focused PEPS
TDVP tests, and `git diff --check` passed.
