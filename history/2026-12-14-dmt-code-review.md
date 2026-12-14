# 2026-12-14 — DMT and DmtOptimizer review

Reviewed protected MPO compression and stateful RDM fitting; one cutoff-scale
overflow is confirmed. No implementation changes were made.

- Scope: user-requested review of DMT and `DmtOptimizer`.
- Branch / baseline: `develop`, `371dc7da`.
- Publication: this review record is uncommitted; nothing was pushed.

## Confirmed finding

`operators/mpo_dmt.py::_prepare_mpo_dmt` converts absolute cutoffs with an
unbounded `math.exp`. A finite input and cutoff can overflow during this
conversion. Reproducer on both the local environment and isolated supported
Autoray: create `rho = qtn.MPO_identity(4) / 16`, set `rho.exponent = -160`,
then call `compress_mpo_dmt(rho, max_bond=16, cutoff=1e-6,
cutoff_mode="sum2")`. It raises `OverflowError: math range error` before
compression. Relative cutoff succeeds and preserves the exponent. The shared
`_pauli_dmt._scaled_cutoff` already clamps the corresponding logarithm to
the maximum representable float; the ordinary-MPO adapter should apply an
equivalent policy. This affects extreme scales with explicit absolute
policies, including squared-sum cutoffs, rather than the default relative path.

## Environment and validation

The mandated `genpy` environment contains Quimb 1.15.0, Autoray 0.8.4,
Cotengra 0.8.4, NumPy 2.5.2, Torch 2.9.1, JAX 0.8.2, SciPy 1.18.0 and
NLopt 2.11.0. Autoray is below `pyproject.toml`'s `>=0.9` requirement.
The shared environment was not modified. Autoray 0.11.0 was installed only
under `/tmp/pepsy_dmt_review_deps` and selected through `PYTHONPATH` for
the supported-dependency checks.

- Local environment: DMT optimizer, ordinary MPO DMT, replay and refinement
  suites returned **194 passed, 1 failed**. The trace-gradient test returns
  NaN after a prior native Torch SVD, even inside a stabilized-policy context.
  The test passes in a fresh process without that warm-up. Anomaly detection
  traced the failure to native `LinalgSvdBackward0` in protected-basis SVD.
- With isolated Autoray 0.11.0: the same four suites returned **195 passed**.
  This resolves the observed gradient failure without changing Pepsy source.
- Local preservation-policy, constraint, region-contraction, planning-cache
  and public-interval suites: **94 passed, 1 skipped**.
- Broader density-fit/target checks used isolated Autoray and a process-local
  substitution of `build_optimizer` with `"greedy"` to bound planning cost.
  The default-planner construction test was excluded. The first segment
  returned **147 passed, 1 failed, 1 deselected**. The remaining segment
  returned **76 passed, 11 skipped, 1 failed**. The direct-reference
  parametrization omitted by the first segment's fail-fast run passed later.
- `test_density_fit_uses_one_capped_gate_reference_for_both_losses[default-dmrg]`
  also fails in isolation: enabling the larger-reference diagnostic changes
  two small fitted amplitudes by at most `3.39e-9`, exceeding its `2e-12`
  absolute comparison tolerance. Its preceding loss, fidelity and RDM-error
  assertions pass. This is an unresolved numerical-equivalence check, not
  evidence that the fit's reported losses are wrong.
- `test_gate_reference_reports_final_compression_without_replay_events`
  observes two extra `norm(optimize=None)` calls in the combined run but
  passes in isolation. Planner propagation/test-order behavior remains
  unresolved.
- The initial unredirected-cache attempt hit sandbox filesystem restrictions;
  subsequent checks set `XDG_CACHE_HOME` under `/tmp`. An unmodified-default
  planner run was interrupted during compilation after 58 passes. Neither
  interrupted run establishes a full-suite result.

Logs are under `/tmp/pepsy_dmt_review_*.log`. No full numerical suite or GPU
validation was performed. No Ruff run was needed for this documentation-only
review record; `git diff --check` passed.

## Interpretation and next steps

Protected SVD's marginal constraints, residual-rank optimum, and positivity
limits are distinguished in the current API and domain contracts.
`DmtOptimizer` uses fidelity-gated capped replay before its RDM fits by
default; weighted RDM losses do not themselves impose exact preservation.

The next focused change would clamp the adapter's cutoff conversion and add
an extreme-exponent regression. Updating the shared environment and changing
numerical-equivalence tolerances were outside this review's scope.
