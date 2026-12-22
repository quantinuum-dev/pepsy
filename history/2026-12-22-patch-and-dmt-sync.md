# 2026-12-22 — Patch benchmark and DMT results

Pepsy `develop` started at `44a4b15d`. Commit `c5a54319` adds the
[CMI and PNE benchmark](../examples/patch_window_cmi_pne.py) and the
December 19 measurements. Its uniform 10×8 case reproduced the recorded
errors with Quimb 1.16.0. Quimb 1.15.0 rejects the `diis` argument to
`D1BP`. The patch, BP cluster patch and sliding PNE tests had 81 passes
and 18 skips. Ruff passed on Pepsy source, tests and the new example.

The [DMT sweep](2026-12-18-dmt-iteration-sweeps.md) subsequently completed.
All five saved trajectories contain 22 periods. Replaying the
[plotting notebook](../../pepsy_examples/DMT/strang_trust_krylov_4x4.ipynb)
recovered the interrupted figure and summary in `pepsy_examples` commit
`4e9e145`. The examples push through `adca865` also includes the executed
patch tutorial and the Eli comparison. All nine Eli plotting tests passed.
