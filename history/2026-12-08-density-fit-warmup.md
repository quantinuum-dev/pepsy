# 2026-12-08 — Cached one-site RDM warm-up

- Scope — add inexpensive fixed-rank warm-up passes for DensityFit MPS and
  density MPO candidates before their full autodiff optimizations.
- Branch and baseline — `develop`, `2137d687`.
- Commit status — working-tree edits.

`warmup_sweeps` activates alternating one-site `FIT` passes with cached
RDM environments. Pure MPS updates use a damped gradient at unit norm.
Density MPO updates use trace-preserving least squares. Each pass must
preserve or reduce the full patch error to be accepted. See the
[API guide](../docs/api/fitting/local.md#optional-one-site-rdm-warm-up)
and [implementation note](../docs/development/notes/2026-12-08-density-fit-warmup.md).

The focused selection passed 80 tests. Five failures in the broader FIT
selection also reproduced on the baseline. The implementation note records
the small JAX timing and error comparison.
