# 2026-12-16 — DmtOptimizer review

Scope covers the stateful API, gate and MPO fit targets, and exact MPS batch
planning. The first review started on `develop` at `f265359`. The follow-up
integrated the upstream normalization commit `2d4ae97`.

- [Loss selection](../src/pepsy/optimizers/dmt/_fit.py#L758) now resolves
  `rdm_loss="auto"` at fit time. It supports patched fits with explicit RDMs,
  gate windows, and warm-up sweeps.
- [Independent global references](../src/pepsy/optimizers/dmt/_fit.py#L1321)
  preserve automatic observable targets from the whole-block circuit.
- [Exact batch planning](../src/pepsy/optimizers/dmt/_gate_budget.py)
  estimates closed patch replicas and keys schedules by loss representation.
  See the [cost model and dependency checks](../docs/development/notes/2026-12-16-dmt-optimizer-review.md).
- [Input normalization](../src/pepsy/optimizers/dmt/_normalization.py)
  runs before a fit downcasts the state. Tiny trace factors that would
  overflow a local MPO core are distributed across the chain.

## Validation

All 110 optimizer and patching tests passed in the CPU environment, including
NumPy, Torch, and JAX cases. A Torch CPU probe also checked scalar-budget
planning, cache reuse, and two consecutive exact gates against the dense
state. All 57 public API and package-layout checks passed in the editable
package environment. Ruff and `git diff --check` passed.

The wider CPU selection passed 283 tests. Two MPO compression tests also
failed with the baseline `DmtOptimizer` modules in an isolated copy.
`test_native_symmray_rejected_without_densification` reached a missing
`symmray.get_symmetry` before compression and passed in the editable environment
with Symmray 0.5.0. The protected-SVD backward test
`test_torch_trace_gradient_through_actual_compression` returned a NaN gradient.

After pulling `2d4ae97`, the staged snapshot passed all 154 optimizer,
patching, and normalization cases, 25 related density-fit and variational
MPO cases, and 57 public API and package-layout checks. Ruff and
`git diff --cached --check` passed. The staged publication contains the DMT
review changes on `develop`.
