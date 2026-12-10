# 2026-12-10 Gate-window DensityFit

- Scope — Fit a unitary gate batch by updating only its canonical MPS window.
- Branch and baseline — `develop` at `c2627a5` before the task.
- Commit status — The initial implementation is at `d5e99fa`. The
  compatible-layout reuse follow-up accompanies this entry.

`DensityFit.run(..., gate_window="touching")` retains configured patches
that intersect the batch's MPS interval, including boundary-crossing patches.
`gate_window="all"` scores every configured patch while freezing the same
exterior. The gradient solver varies the capped window cores jointly.
Exterior RDM environments are cached within each batch, compatible patch
contractions are batched, and compatible JAX loss layouts take fresh
environments and targets as numerical inputs.
[API guide](../docs/api/fitting/local.md#gate-window-rdm-fits)

Eight focused regressions passed, including dense loss and derivative
comparisons, frozen exterior tensor checks, exact gate targets, and
reuse with changed states. The combined CPU DensityFit, Ising light-cone,
public API, and package-layout selection passed 125 tests before the final
cache-reuse regression was added. Ruff and `git diff --check` passed.

On the saved 4×4 quench state at bond cap 8, a four-gate batch on the
MPS window `[4, 8)` reduced the touching-patch loss from
`1.01609e-3` to `4.21844e-4` in 12 L-BFGS-B iterations across 173
connected four-site patches. The all-patch window fit reduced its loss
from `7.35445e-4` to `3.46849e-4` across 280 patches.
On the local CUDA device, the 12-iteration touching-patch run took 45.5 s
on the first call and 0.96 s when repeated at the same layout. The repeat
reported layout reuse and returned the same loss. This timing covers one
short gate batch and includes cold setup on the first call.
