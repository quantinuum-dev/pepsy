# 2026-12-16 · Pull and review DMT patching

The `develop` branch advanced from `39fc577` to `f265359`. The pull
carried across the existing geometry options, changelog and API edits.
Both `ell` with top-level `periodic` and the new `patching` mapping
remain available as separate ways to configure geometry. Stash
`67c8503` records the overlapping edits from before the pull.

## Review finding

The [scalar MPS fit](../src/pepsy/optimizers/dmt/_fit.py#L1352) overwrites
its circuit-derived patch target when the caller supplies a separate
`global_target`. On a six-site product MPS with an X gate, the scalar
fit reports zero initial local error when the global reference is the
pre-gate state. The dense local fit reports 1.0. Retaining the layered
circuit as the scalar replica target also gives 1.0 in an isolated
probe. The pulled implementation retains the issue.

## Validation

All 57 upstream patching tests passed in the CPU environment. The
integrated DMT patching, optimizer and density-fit selection had 195
passes. Ruff and `git diff --check` passed for the integrated tree.

## Follow-up fix

The scalar MPS fit now retains the layered circuit as its local target
when a separate reference supplies the global target. The new
[regression](../tests/test_dmt_patching.py#L333) exercises `DmtOptimizer.run`
and checks the local loss against independent dense RDMs. It failed
before the fix with 0.0 versus 1.0 and passed afterward.

The working-tree fix passed all 58 patching tests and 17 related
density-fit target tests. Ruff and whitespace checks passed.
