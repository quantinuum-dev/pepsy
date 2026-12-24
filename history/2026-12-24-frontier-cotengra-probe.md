# 2026-12-24 — Cotengra order search for a sparse patch

Feasibility check on `develop` at `816d9840`. Extended the
[earlier investigation](2026-12-24-frontier-hyperindices.md) with an
in-memory custom score, exhaustive comparison and timing checks.
Only the [measurement note](../docs/development/notes/2026-12-24-frontier-hyperindices.md#follow-up-probe-with-cotengra)
and this handoff changed in this follow-up. No staging, commit or publication.

Cotengra 0.8.4 accepted a callable score through `HyperOptimizer`.
An exploratory `HyperMultiOptimizer` search raised `AttributeError` for
`varmults`. The ordinary optimizer worked without a shim. Cached candidate
scores were cheaper to refresh than a fresh search. The model missed a
small case dominated by grouping overhead. No general executor or package
change. Verified the three selected paths against the row reference,
local links and whitespace. No suite rerun for this feasibility check.
