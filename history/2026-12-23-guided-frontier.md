# 2026-12-23 — Environment-aware BP + K

- Scope was to implement and compare magnitude and environment pruning
  with fixed and adaptive orders in the sparse Frontier example.
- Branch `develop` at `7a60908b`. Unstaged working-tree edits only.
  No commit or push. Pre-existing DMT and PEPS edits remain separate.

The [guided sweep](../examples/sparse_frontier/guided.py) estimates joint
suffix weights by a second BP-basis sweep. It can score nearby site
choices while preserving the original peak cut width. The
[benchmark](../examples/sparse_frontier/guided_bench.py) uses the
existing magnitude baseline, loop controls and exact references.
No public package behavior changed.

[Results and dependency audit](../docs/development/notes/2026-12-23-guided-frontier.md)
cover 728 evaluations repeated twice. At K = 256, the fixed guided sweep
improved absolute error on 50 of 53 random inputs. Reordering cost more
and gave mixed improvements. The reverse tables consume additional
memory. A temporary greedy binary-tree pilot was less accurate.

- The sparse example, Frontier optimizer, patch Frontier and BP relay
  suites passed 170 tests in the project environment. One Torch test
  skipped. Missing CMA-ES and KaHyPar triggered fallback warnings.
- The shared Python 3.12 environment passed all 15
  [new tests](../examples/sparse_frontier/test_guided.py) plus the Torch
  check. Its older Quimb stack required the existing lazy warmup in
  a fresh benchmark process.
- Ruff passed on `src`, `tests` and the example. The full repository
  suite was not run. No dependency changes.
