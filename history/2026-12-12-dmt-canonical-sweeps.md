# 2026-12-12 — Canonical RDM sweeps after DMT handoff

Branch `develop` started at `80cd5ac` with DmtOptimizer and its fidelity
handoff in the working tree. The canonical-sweep changes are in the
working tree.

The stateful weighted-MPS default now uses fixed-layout, one-site RDM
sweeps. Warm-up and joint sweeps move a normalized orthogonality center.
The fitted MPS returns to the midpoint or the requested center. Startup
DMRG replay can keep smaller ranks. Explicit solver settings and automatic
gradient paths for bounds and gate windows remain available.
[Numerical checks and upstream support](../docs/development/notes/2026-12-12-dmt-canonical-sweeps.md).

Stateful DMT and warm-up checks passed 21 tests. The joint sweep, window,
and replay selection passed 24 tests. The canonicalization and fixed-bond
selection passed 11 tests. Public API and layout passed 57 tests. The skill
validators, documentation links, Ruff, and whitespace check passed.
