# 2026-12-19 — Incremental PEPS tVMC validation

- Tested and fixed the two reproduced issues in the [implementation review](2026-12-19-peps-tvmc-implementation-review.md), one at a time, then moved to a 2×2 sampled drive.
- Baseline `9761ab4` on `develop`. Changes are in the working tree.

## Torch gauge projection

On a seeded random dense 3×4 PEPS with $D=2$ and boundary cap $\chi=1$,
the TDVP entry point removed 126 directions by default. The test establishes
active truncation by comparing the sampled amplitudes with exact contraction.
The default now projects only with exact dense contraction. Explicit `True`
retains projection for compressed dense PEPS. The existing small exact PEPO
handoff test also verifies that direct TDVP still projects gauge directions.
[Driver](../src/pepsy/vmc/torch/tdvp.py) · [Regressions](../tests/test_vmc_tdvp.py)

The default-case regression failed before the change. All 37 Torch TDVP and
compiled-amplitude tests passed afterward.

## NetKet failed-step recovery

A rejected midpoint previously advanced the exposed time and left an invalid
integrator endpoint. A generator failure after an unreported internal step
also left the driver past the last yielded time. The adapter now rolls back the
integrator, warm start, counters, model state and sampler to the preceding
requested stop, or the start of the call. The sampler regression matches an
uninterrupted trajectory exactly after retry. The rollback discards the
failed-stage QGT and retains small immutable checkpoints in memory.
[Adapter](../src/pepsy/vmc/netket.py) · [Regressions](../tests/test_netket_tdvp.py)

Both recovery regressions failed before the change. The post-change focused
NetKet selection passed 19 tests on CPU with NetKet 3.22.4 and JAX 0.11.2.
The 57 public API and package-layout checks passed in the installed project
environment. The original smoke attempt through `PYTHONPATH` could not import
the checkout from Python's isolated subprocess. Ruff and whitespace passed.

## Sampled 2×2 driven correlation

Used the exchange pulse $J(t)=1-0.8\cos(0.8t)e^{-t^2/50}$, $h=1.2$, and
$O=\sum_i X_i/(2\sqrt{4})$. The two branches started at $t'=-0.90$ from an
exactly embedded dense 2×2 state and its connected insertion. The background
was prepared by sparse evolution from the ground state at $t=-25$. Dynamics
on each branch used NetKet midpoint TDVP and exact amplitude contractions.
The 2×2 graph has the four unique nearest-neighbor bonds. This setup checks the
drive and phase conventions before the periodic 4×4 comparison.

At each stop, exactly contracted PEPS vectors were used for measurement. After
parallel transport, each branch received its own dynamical phase from the
trapezoidal energy integral. The inserted branch also retained its initial
norm in the correlation. At $t=-0.84$, the sparse DOP853 reference gave
$C(t,t')=0.0168657747-0.0058371843i$. The callable Hamiltonian was evaluated
at every expected midpoint stage in both branches.

| Step | Samples per stage | Sampler seed | Absolute correlation error | Inserted-state infidelity |
| --- | --- | --- | --- | --- |
| 0.02 | 256 | 45 | $2.03\times10^{-5}$ | $1.12\times10^{-3}$ |
| 0.01 | 256 | 45 | $1.78\times10^{-5}$ | $7.86\times10^{-4}$ |
| 0.01 | 256 | 46 | $1.76\times10^{-5}$ | $7.82\times10^{-4}$ |
| 0.01 | 1024 | 45 | $5.91\times10^{-6}$ | $1.33\times10^{-4}$ |
| 0.01 | Full sum | — | $3.40\times10^{-7}$ | $4.64\times10^{-11}$ |

Using parallel transport alone left a correlation error of about
$5.18\times10^{-3}$. The phase calculation used full vectors. At the probe
time, the smallest Born probability was $1.83\times10^{-3}$ in the inserted
branch and $3.36\times10^{-2}$ in the background. The sampling and full-sum
controls prioritize coverage on the inserted branch over further timestep
refinement at 256 samples. A reusable correlation estimator and phase
propagation still need independent validation.
