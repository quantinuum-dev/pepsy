# 2026-12-10 — TFIM baseline for PEPS TDVP

Working-tree benchmark on `develop` at baseline `d1a7a2b`. The
[example](../examples/peps_tdvp_tfim.py) fixes the seed and compares TDVP
with sparse exact propagation of the same initial state. The
[TDVP plan](../docs/development/plans/peps_tdvp.md#tfim-benchmark-for-subsequent-changes)
identifies the quantities to track in later iterations.

## Setup

The open $4\times4$ square uses
$H=-\sum_{\langle ij\rangle} Z_iZ_j-h\sum_i X_i$.
Prepare the seeded $D=4$ PEPS with 12 simple-update sweeps at $h=4$
and imaginary-time step $0.08$, then evolve at $h=1.5$. The exact initial
post-quench energy per site is $-0.661969619$,
$m_x=0.331871707$, and the mean bond correlation is $0.109441372$.

Use explicit midpoint at $\Delta t=0.02$, ridge $10^{-4}$, and eight
balancing passes. At boundary cap 32, the frozen-ket construction truncates
each half to rank five and merges them into a physical-column MPS with
bond dimension at most 25. The exact readout contracts and normalizes
the full PEPS at each reported checkpoint.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -Bu examples/peps_tdvp_tfim.py --backend torch --device cuda --steps 20

JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -Bu examples/peps_tdvp_tfim.py --backend jax --steps 60
```

## Checkpoints against exact evolution

The explicit Torch CUDA run completed at $t=0.4$. The CPU JAX reference
agrees at the shared checkpoints. The longer JAX job received SIGTERM
after reporting $t=1.2$, its last verified checkpoint.

| Backend | $t$ | Fidelity | $m_x$ PEPS / exact | Mean $ZZ$ PEPS / exact | Energy drift per site | Raw norm ratio |
| --- | ---: | ---: | --- | --- | ---: | ---: |
| Torch CUDA | 0.20 | 0.992234722 | 0.313630 / 0.319255 | 0.122865 / 0.122058 | $+0.007227$ | $1.831\times10^{-1}$ |
| Torch CUDA | 0.40 | 0.955781938 | 0.271326 / 0.280370 | 0.159576 / 0.160943 | $+0.01562$ | $2.799\times10^{-2}$ |
| JAX CPU | 0.40 | 0.955781988 | 0.271326 / 0.280370 | 0.159576 / 0.160943 | $+0.01562$ | $2.799\times10^{-2}$ |
| JAX CPU | 0.80 | 0.583556179 | 0.265714 / 0.264527 | 0.151696 / 0.176786 | $+0.03585$ | $1.140\times10^{-3}$ |
| JAX CPU | 1.00 | 0.301279441 | 0.259818 / 0.260769 | 0.132191 / 0.180544 | $+0.07396$ | $2.833\times10^{-4}$ |
| JAX CPU | 1.20 | 0.128434944 | 0.250267 / 0.263581 | 0.116550 / 0.177732 | $+0.1117$ | $1.162\times10^{-4}$ |

Through $t=0.4$, the maximum shifted residual was $1.00\times10^{-7}$
on Torch and $9.98\times10^{-8}$ on JAX. The maximum unshifted residual was
$6.97\times10^{-4}$ on both. Elapsed time including checkpoint readouts
was 212 s on Torch CUDA and 62 s on JAX CPU.

At $t=1.2$, the JAX shifted residual was $1.00\times10^{-7}$ and the
unshifted residual was $1.75\times10^{-3}$. The smaller residuals quantify
the approximate velocity solve. Fidelity, correlations, and raw norm give
separate checks on the trajectory. In particular, at $t=1.0$ the transverse
magnetization agrees to about $10^{-3}$ and the mean bond $ZZ$ already differs
by $0.0484$.

Both backends passed a one-step run of the saved example. Ruff and
`git diff --check` passed.
