# 2026-12-22 — BP basis versus sparse residuals

- Scope was to test a factorized BP background plus signed K-state
  corrections on the [positive benchmark](2026-12-22-positive-frontier-benchmark.md).
- Branch `develop` at `991beb6b` with the previous local changes.
  Prototype only, no edits to Pepsy source and no commit or push.
- Local experiments and data are in `prac/decoding/frontier_ising/bp_signed*`.

On 12 uniform 6×6 open D = 3 networks, BP alone had 0.1296% relative RMSE.
Pruning a signed residual in original coordinates gave 1.662% at K = 256.
A dual BP basis with one protected product row and 255 signed coefficients
gave 0.000419% at 15.14 ms including setup. Opposite basis factors satisfy
$FG^\top=I$. K = 256 improved on BP across 96 additional uniform and
lognormal networks. K = 1024 improved on boundary MPS χ = 8 in 89 of 96
cases at higher cost. Exact greedy was faster on the original benchmark.

Verified frame identities, unpruned agreement on 108 networks, unchanged
inputs on the paired set, summaries and scratch Ruff. No Pepsy suite run
for this standalone experiment. The prototype assumes pairwise positive
D = 3 bonds and small cuts. Truncated signed top-K has no lower-bound
guarantee. Test larger lattices and equal-time budgets before integration.
