# 2026-12-15 — DMT interval replay with regional and global protection

Added an opt-in interval path for fixed distant diagonal gates in ordinary
`MpoOptimizer` replay on NumPy and Torch. The transfer uses matrix-unit
coordinates and delegates compression and measurement to the existing
interval kernel.

The matched 12-thread CPU wall replay took 35.33 s with intervals and
170.36 s with canonical replay through $t=0.4$. On the A5000, the first
interval step took 113.02 s with `gesvd` and 116.17 s with `gesvdj`, both
in complex128. See the [benchmark record](../docs/development/notes/2026-12-15-dmt-protected-interval-replay.md)
for settings, protection errors and trajectory accuracy.

The dense regression covers exact and lossy interval updates with reversed
sites, both global moments, crossing regions and distinct ket/bra payloads.
The existing non-diagonal replay check exercises fallback from interval mode.

The final dense regression passed all four cases. The broader DMT replay,
observable, interval, public API and package-layout selection passed 321
cases. One package-layout test launches isolated Python, which ignored the
source checkout on `PYTHONPATH`. It passed when rerun in a temporary
environment with a checkout path file. An export of the staged changes
passed eight focused tests and Ruff. `git diff --check` passed.

Branch `develop`, baseline `943a7ea`.
