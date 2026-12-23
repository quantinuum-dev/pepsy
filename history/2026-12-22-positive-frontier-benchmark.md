# 2026-12-22 — Random positive scalar networks

- Scope was a comparison of the [Frontier optimizer](2026-12-22-frontier-optimizer.md)
  with exact, patch, MPS, BP and loop-series contractions.
- Branch `develop` at `991beb6b` with the previous local Frontier implementation.
  No library changes or commits in this comparison.
- Local benchmark files reside alongside the earlier Ising experiments in
  `prac/decoding/frontier_ising/positive_d3.*` and `positive_d3_*.csv`.

## Evidence

Twelve independent uniform positive open 6×6 networks, 60 dimension-three
bonds, no physical legs. All 23 methods used the same tensors. Warm exact
greedy took 0.32 ms. At K = 256, single-site reweighting gave 6.63% relative
RMSE, row patches 3.76% and hard top-K 99.95%. At one seven-leg cut even
the best 256 exact products carried only 23.84% on average. Boundary MPS at
χ = 8 gave 0.000439% and BP patches 3×3 gave 0.000111%.

Checked 1,356 estimates, exact contractions, BP convergence, the shared
sweep order and unmodified inputs. A reduced replay and Ruff passed.
The installed Quimb/Cotengra stack initially failed on `get_function`
during loop-series vector reduction. Initializing a lazy reduction before
BP worked without editing dependencies. No full suite run for this benchmark.
