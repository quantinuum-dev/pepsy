# 2026-12-10 — Finite-PEPS TDVP through $t=2$

Extended the [XXZ example](../examples/peps_tdvp_xxz.py) with model selection,
checkpoint-time readouts and separate solver and trajectory diagnostics.
The [TDVP plan](../docs/development/plans/peps_tdvp.md) records the boundary
FIT and velocity-sweep options. These are working-tree changes on `develop`
at `d1a7a2b`, with the [short-run setup](2026-12-10-finite-peps-tdvp.md)
as the experimental baseline.

## Long trajectories

Three $4\times4$ open-boundary runs used $D=4$, purified
$\chi_{\rm boundary}=16$, 100 explicit-midpoint steps of $\Delta t=0.02$ and
JAX complex128 autodiff with compression maps frozen inside each solve.
Checks use normalized PEPS contracted to the exact spin basis and reference
states from sparse `expm_multiply`.

| Model | $1-F$ at $t=0.4$ | $1-F$ at $t=1$ | $1-F$ at $t=2$ | Total $\Delta E$ at $t=2$ | $m_s$ at $t=2$ | Exact $m_s$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Heisenberg | 0.017100 | 0.180539 | 0.828077 | −0.011117 | 0.008882 | 0.021350 |
| Easy-plane XXZ | 0.012040 | 0.143555 | 0.760271 | −0.020082 | 0.053483 | 0.040616 |
| Easy-axis XXZ | 0.010168 | 0.098755 | 0.660508 | −0.166506 | −0.009252 | 0.004840 |
| Heisenberg, $\Delta t=0.01$ | 0.014702 | 0.141721 | 0.706131 | −0.097369 | 0.030879 | 0.021350 |

The largest relative residual of any shifted solve stayed below $10^{-7}$.
Without the shift, each trajectory's maximum relative residual was 0.0119,
0.00860 and 0.00558, respectively. The raw endpoint PEPS norms, relative to
their starting values, were 0.0008877, 0.0008341 and 0.0002008. Endpoint
energy readout at ordinary boundary cap 16 differed from exact PEPS readout
by 0.000974, 0.000539 and 0.001355. The easy-axis job emitted its endpoint and
final Pepsy diagnostics before the execution session sent SIGTERM.

The Heisenberg refinement ran 200 steps with a checkpoint restart at $t=1$.
The endpoint changed by 0.122 in fidelity and 0.0863 in total energy relative
to the $\Delta t=0.02$ run. The smaller step improved fidelity while increasing
the energy drift in this experiment.

The exact states at $t=2$ retain 93.5%, 96.8% and 90.3% of their squared
Schmidt weights in the top 16 components across the middle column cut.
This checks the best single-cut rank-16 approximation and does not isolate
the errors of the two boundary compressions, the PEPS velocity projection,
or regularization along the measured trajectories.

## Boundary and solve probes

- On a $3\times3$, $D=2$ complex OBC PEPS with $\chi=2$, the mixed JAX
  derivative of a scalar overlap matched central finite differences to
  $7.7\times10^{-10}$ for `direct`, $8.7\times10^{-10}$ for one-site `eff`,
  and $2.1\times10^{-9}$ for `dmrg2`. The probe used `contract_layered`,
  `preserve_backend=True`, three fixed sweeps, direct initialization of
  the fit guess and zero cutoff. It tests derivative propagation on these
  inputs. Metric positivity and robustness across rank changes are separate
  tests.
- On the earlier exact $2\times3$ tangent system with a ridge of
  $10^{-4}\lVert S\rVert_2$, a symmetric six-site block velocity sweep reduced
  the relative residual from 0.104 after one pass to $8.49\times10^{-4}$
  after 100 and $2.06\times10^{-4}$ after 1,000. Plain CG needed 58 iterations
  and CG with the symmetric block-sweep preconditioner needed 83 at relative
  tolerance $10^{-9}$ on that fixture.

## Reproduction

```bash
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -Bu examples/peps_tdvp_xxz.py --steps 100 --report-every 10 --maxiter 600
```

For the Heisenberg refinement use `--model heisenberg --dt 0.01 --steps 200
--report-every 20 --maxiter 600`. Ruff, local documentation links and
`git diff --check` passed.
