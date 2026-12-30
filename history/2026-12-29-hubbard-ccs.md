# 2026-12-29 — Fermionic CCS, native DMT and blocked MPS

Branch `develop` started at `ec6c1fa8`. This entry accompanies the
optimizer integration commit requested for publication. Concurrent
BP, PEPS, boundary and scalar-observable DMT edits remain outside
the commit. We compared the isolated and staged trees and verified
the pre-existing unstaged diff independently.

The [Hubbard checks](../docs/development/notes/2026-12-29-hubbard-ccs.md)
cover fixed parents, overlaps, the 16-site chain, Table I, Julia Patchwork
and native Symmray replay through MPS, blocked MPS, PEPS and MPO DMT.
The long-time 60-site covariance still has a negative eigenvalue at
width 14. Sector evolution runs on CPU. Native DMT requires neutral
open MPOs with NumPy blocks. [Cylinder results](../docs/development/notes/2026-12-29-ccs-anneals.md)
cover the 7 ns cutoff and layout search and a complete 2 ns CPU/GPU
replay. The seed-zero improvement does not establish ensemble accuracy.

Local archives in `store/ccs-ensembles-20261229/` passed integrity checks.

| Archive | SHA-256 |
| --- | --- |
| `hubbard-ccs.zip` | `372c0f9edb84074ad6935a18981c71b08148d4b1456d1ac34e19ed48af5a7315` |
| `blocked-seven-and-anneal.zip` | `a6ad977da8261e3f6c78d43d8698b77980c750364763f6bdfed37c69aafb3730` |

## Verification

The isolated smoke run and final fermionic/API selection each passed
117 tests. The MPO selection passed 409. The broader DMT run started
before the layered trace fix and had 1,533 passes, one expected failure
and six failures in `test_optimize_mpo.py`. All six passed on replay with
the fix. The new Python examples ran, including comparison against the
Julia CSV. The working tree with concurrent edits passed 768 CCS,
MPO DMT, API and package tests. The added Table I regression passed
separately there. Ruff, local links and whitespace checks passed.

The full suite remains unverified. We corrected a test fixture that
leaked a dense Cotengra choice into Symmray and a stale density planner
mock. A 177-test regression selection passed. The subsequent parallel
CPU run stopped at 1,597 passes, 57 skips and six failures in
`test_compression_keeps_norm_ledger_on_backend_without_clocks` and
`test_convergence_sweep_reuses_generator_stream`. All six also failed
on an unchanged export of `ec6c1fa8` in the CPU environment. No tree
optimizer changes are included.
