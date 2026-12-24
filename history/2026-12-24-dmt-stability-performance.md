# 24 December 2026 — Review DMT accuracy, positivity and speed

Reviewed the [unstaged numerical fixes](2026-12-24-dmt-numerical-fixes.md)
on `develop` at `d361b020`. This pass added the
[report and tested recorder](../docs/development/notes/2026-12-24-dmt-stability-performance.md)
and this handoff. No library changes, staging, commit or push.

- The user wants positivity loss reported while heuristic evolution
  continues. Keep physicality diagnostics separate from verification
  of the protected constraints. In a dense eight-site comparison over
  five bond caps and 280 gates, all triple preservation errors were
  below 8.5e−15. At χ = 32 the first global negative eigenvalue appeared
  at gate 9, the sampled four-site loss at gate 13 and no triple
  crossed −1e−9 through gate 56.
- The report records measured diagnostic costs, a long-chain precision
  limit and competing feasible completions. A temporary NumPy division
  prototype reduced median time by 6.8–13.3% on eight CPU cases.
  The prototype remains unintegrated.
- The layout, tiers, reserve, overlap and refinement CPU selection
  passed 136 tests with two JAX cases deselected and one Torch QR
  warning. Ran both code blocks from the report together, checked
  relative links, the skill catalog and whitespace. No full-suite or
  GPU rerun. See the earlier handoff for the full-suite failures.
