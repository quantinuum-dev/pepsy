# 2026-12-10 — PEPS TDVP bond balancing

Working-tree changes on `develop` at baseline `d1a7a2b`. The
[driver](../src/pepsy/optimizers/peps/tdvp.py) accepts `balance_sweeps`.
Each pass equalizes the two slice norms on a virtual bond using inverse
diagonal scales. The driver solves with frozen scales and transports the
velocity back to the integrator's coordinates. The default remains zero
passes. The [gauge regression](../tests/test_peps_tdvp.py) compares projected
state velocities and one midpoint step on equivalent $3\times3$ PEPS.

## Physical velocity

The $4\times4$ Heisenberg check uses $D=4$, seed 21, and two simple-update
preparation steps. Applying positive diagonal factors from $0.5$ to $2$ to
one horizontal bond, with reciprocal factors on the neighboring tensor,
changed the dense state by less than $10^{-12}$ in relative norm. At each
setting, contract the exact PEPS tangent by substituting one velocity tensor
at a time and project out the component along the current state.

| $\chi_{\mathrm b}$ | Ridge | Balancing passes | Relative gauge difference | Relative error vs. Schrödinger velocity |
| ---: | ---: | ---: | ---: | ---: |
| 16 | $10^{-4}$ | 0 | $5.657\times10^{-2}$ | 0.2923 |
| 16 | $10^{-4}$ | 2 | $1.289\times10^{-3}$ | 0.07868 |
| 16 | $10^{-4}$ | 4 | $1.541\times10^{-4}$ | 0.07447 |
| 16 | $10^{-4}$ | 8 | $9.554\times10^{-6}$ | 0.07415 |
| 36 | $10^{-4}$ | 8 | $8.594\times10^{-6}$ | 0.07204 |
| 16 | $10^{-5}$ | 8 | $7.622\times10^{-6}$ | 0.05278 |

The error uses the exact phase-projected Schrödinger velocity as reference.
It includes finite-bond projection, boundary approximation, and regularization
effects.

## Time evolution

The same Heisenberg state evolved to $t=0.4$ with $\Delta t=0.02$.
Each balanced configuration changes one setting from the balanced
$\chi_{\mathrm b}=16$, ridge $10^{-4}$ baseline.

| $\chi_{\mathrm b}$ | Ridge | Balancing passes | Exact-reference $1-F$ | Total energy drift |
| ---: | ---: | ---: | ---: | ---: |
| 16 | $10^{-4}$ | 0 | $1.7100\times10^{-2}$ | $+1.4523\times10^{-3}$ |
| 16 | $10^{-4}$ | 8 | $5.7267\times10^{-4}$ | $-7.9176\times10^{-3}$ |
| 36 | $10^{-4}$ | 8 | $3.7483\times10^{-4}$ | $-7.5653\times10^{-3}$ |
| 16 | $10^{-5}$ | 8 | $3.5812\times10^{-4}$ | $-1.1898\times10^{-2}$ |

At $t=2$, the balanced $\chi_{\mathrm b}=16$, ridge $10^{-4}$ trajectory
had fidelity $0.494440$ against exact evolution. The matched
[unbalanced run](2026-12-10-peps-tdvp-driver.md) had fidelity $0.171923$.
The balanced run's maximum shifted and unshifted relative residuals were
$1.00\times10^{-7}$ and $1.38\times10^{-3}$. The endpoint total energy
drift was $+0.04480$ and the raw PEPS norm was $2.30\times10^{-5}$ of its
initial value.

```bash
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -Bu examples/peps_tdvp_xxz.py --model heisenberg --steps 20 \
  --report-every 20 --maxiter 1200 --balance-sweeps 8 --boundary-chi 16 --ridge 1e-4
```

Use 100 steps for the $t=2$ run. The three TDVP tests, 55 public API and
package tests, and the three-step balanced CLI run with the default CG
budget passed. Ruff and `git diff --check` passed.
