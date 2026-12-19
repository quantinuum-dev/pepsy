# 2026-12-19 — Driven 4×4 window and 6×6 imaginary-time screen

- Scope. Extend both branches from the verified native PEPS handoff, compare timestep and sample budgets, and test a small 6×6 imaginary-time filter.
- Baseline. `develop` at `1d6264e`, including the working-tree [native handoff workflow](2026-12-19-native-peps-probe-insertion.md).
- Commit status. Uncommitted experiment record.

## Driven 4×4 window

Both runs use the same $D=4$ checkpoint at $t'=-0.90$, exact contraction and no compression along the open virtual PEPS bonds, and a periodic TFIM Hamiltonian. The trajectories used the RTX A5000, centered sample-space Cholesky with physical-slice derivatives, ridge $10^{-5}$, 1,024 samples per stage, 16 chains, and 16 single-spin proposals per retained draw. The initial branch sampler seeds were 45 and 46. Phase transport and the correlation were evaluated by full-vector contraction. Sparse propagation was computed both from the physical and the fitted handoffs.

| Midpoint timestep | $C(t'+0.1,t')$ | Absolute physical-reference error | Absolute fitted-handoff propagation error |
| ---: | --- | ---: | ---: |
| 0.01 | 0.16362577 − 0.04154672i | 3.26e-4 | 3.50e-4 |
| 0.005 | 0.16364374 − 0.04157706i | 3.17e-4 | 3.51e-4 |

The sparse physical correlation is $0.16340691-0.04178848i$. At the ten shared nonzero delays, the two PEPS curves differ by at most $4.90\times10^{-5}$, with difference $3.53\times10^{-5}$ at delay 0.1. Both runs accepted every requested step. The finer run's endpoint tangent relative residuals on fresh 1,024-draw batches were $5.62\times10^{-3}$ and $1.21\times10^{-3}$ for the background and inserted branches. Its regularized solve equation residuals were $1.82\times10^{-10}$ and $4.76\times10^{-14}$.

For the drive $H(t)=-J(t)\sum ZZ-1.2\sum X$, the reported work uses trapezoidal quadrature of $-\dot J(t)\langle\sum ZZ\rangle$. With $\Delta t=0.005$, the maximum work-corrected energy deviations through the window were $1.36\times10^{-3}$ and $7.58\times10^{-3}$. The same quadrature on the sparse trajectories gave maxima of $3.91\times10^{-7}$ and $2.13\times10^{-6}$. The final fitted-reference propagation infidelities were $1.07\times10^{-4}$ and $1.27\times10^{-3}$.

## Sample refinement and extension

With 2,048 samples per stage and $\Delta t=0.01$, both branches accepted all 30 midpoint steps through delay $0.3$. At delay $0.1$, the correlation was $0.16342928-0.04161317i$, a shift of $2.07\times10^{-4}$ from the 1,024-sample run at the same timestep. This realized shift is 5.9 times the endpoint difference from halving the timestep at 1,024 samples.

| Delay | PEPS correlation, 2,048 samples | Physical-reference error | Fitted-handoff propagation error |
| ---: | --- | ---: | ---: |
| 0.1 | 0.16342928 − 0.04161317i | 1.77e-4 | 1.56e-4 |
| 0.2 | 0.13689517 − 0.06682575i | 3.26e-4 | 2.61e-4 |
| 0.3 | 0.10831550 − 0.07503738i | 5.38e-4 | 4.19e-4 |

At delay $0.3$, the background and inserted branches had fitted-reference infidelities of $4.44\times10^{-4}$ and $5.03\times10^{-3}$. The endpoint regularized residuals were $8.39\times10^{-8}$ and $3.43\times10^{-13}$, and the tangent residuals were $1.29\times10^{-2}$ and $3.74\times10^{-3}$. The absolute endpoint work-corrected energy errors after removing the sparse quadrature baseline were $1.82\times10^{-4}$ and $4.70\times10^{-3}$. The corresponding raw log squared norms changed by $-6.79$ and $-1.76$ from their initial values. Full-vector readout normalized each endpoint and retained the transported phase. Sampling and bond convergence beyond delay $0.1$ remain open.

## Open-boundary 6×6 imaginary-time screen

Applied nonunitary Strang PEPO steps with $\Delta\tau=0.04$ from $|+\rangle^{\otimes 36}$, for $J=1$, $h=1.2$. The full-PEPO fitter used norm and overlap caps 8 and 16. Independent local-energy contractions at caps 8, 16 and 24 gave $E/N=-1.2$ initially. At $\tau=0.08$, $E/N=-1.39220298$ for $D=2$ and $-1.39221734$ for $D=3$ at cap 24. At $\tau=0.16$, those values were $-1.50686102$ and $-1.50691349$. The $D=3$ run reached $\tau=0.24$ and $E/N=-1.59780814$, with a cap-16 to cap-24 difference of $3.84\times10^{-9}$. The six-step filter completed within the CPU budget. The subsequent $D=3$ variance calculation fell outside that budget.

The $D=2$ endpoint at $\tau=0.16$ has estimated total energy variance 21.9820. This comes from the symmetric second difference of $\log\|e^{-\epsilon H}\psi\|^2$ divided by $4\epsilon^2$, using uncompressed Strang targets and $\epsilon=0.005$. Cap 16 to 24 changes this estimate by about $6\times10^{-7}$. Using $\epsilon=0.01$ gives 21.9860. The initial product state's exact variance is 60, so the checkpoint has substantial variance after filtering. `itf-d2-steps4.npz` stores the $D=2$ tensors and index layout.

## Artifacts

The local [experiment directory](/tmp/pepsy-driven-window.cCkDue) contains `run_window.py`, `compare_window.py`, `work_check.py`, and `itf_screen.py`. The trajectory archives contain endpoint tensor layouts, phase information, and normalized vectors along the delay grid. GPU tests used JAX 0.11.2, NetKet 3.22.4 and float64.
