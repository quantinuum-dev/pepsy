# 2026-12-18 — PatchContract execution API

- Scope: review Pepsy's public patch contraction calls and make native BP
  execution available directly from a reusable patch plan.
- Branch and baseline: `develop`, `991beb6`.

The [patch API guide](../docs/api/boundary/sweeps.md) now starts with the three
execution calls. `contract` applies the configured boundary,
`contract_batch` executes aligned exact sweeps, and `contract_bp` applies
the plan's regions through the existing loop-cluster expansion. It returns
`LoopClusterResult` with the estimate, convergence information, and
messages. Its default is D2BP on the original state. D1BP remains available
for a closed scalar network through `norm="1norm"`.

Passing messages to `contract_bp` warm-starts the solve by default.
`run_bp=False` uses the supplied messages directly. The scalar
`boundary="bp"` shortcut keeps its existing message-reuse default and
still supports contraction cost reports. Both factories accept an explicit
boundary selection. The BP adapter shares the scalar geometry cache,
contraction plans, and batching path with the scalar shortcut. Native D2BP
continues through `pepsy.bp.loop_cluster_expand`.

The regressions cover sparse U(1) and flat Z₂ with both plain and relay BP,
explicit expansion from supplied messages, default warm starts, and shared
scalar plan reuse. Compatibility was checked with Symmray 0.5.0, Autoray
0.11.0, Cotengra 0.8.4, and Quimb 1.16.0 and 1.15.0.

- Patch, BP, fermionic boundary, public API, and layout selection on Quimb
  1.16.0 passed 164 tests with 12 optional skips.
- The patch suite with CPU Torch and JAX passed all 46 tests.
- The focused compatibility selection on Quimb 1.15.0 passed 19 tests.
- The final call and validation-message cases passed seven tests.
- Ruff and `git diff --check` passed.
