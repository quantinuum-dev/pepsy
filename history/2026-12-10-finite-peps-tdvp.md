# 2026-12-10 — Finite-PEPS TDVP on XXZ lattices

- Scope covers the PEPS energy optimizer, sweep and DMRG/FIT boundary review,
  a deterministic TDVP plan and $4\times4$ real-time experiments.
- Branch is `develop` at baseline `d1a7a2b`. Changes are in the working tree.
- The [plan](../docs/development/plans/peps_tdvp.md) and
  [example](../examples/peps_tdvp_xxz.py) are experimental. Production APIs
  and dependency declarations are untouched.

## Numerical checks

All three examples use open boundaries, $D=4$, a purified double-layer
boundary cap $\chi=16$ from ket rank four, $\Delta t=0.02$, and three
explicit-midpoint steps. Initial near-Néel PEPS tensors use seeds 21, 23 and
25 and two Pepsy simple-update preparation sweeps with fixed gate ordering.
The force uses local column terms. The reference uses exact evolution in the
full 16-spin basis via `expm_multiply`, with independently constructed spin
exchange and field terms.

| Model at $t=0.06$ | $1-F$ vs. exact | $1-F$ for holding the initial state | $\lvert\Delta E\rvert$ | $\lvert\Delta m_s\rvert$ vs. exact |
| --- | ---: | ---: | ---: | ---: |
| Heisenberg | $6.064\times10^{-4}$ | $1.541\times10^{-2}$ | $2.86\times10^{-3}$ | $2.26\times10^{-4}$ |
| Easy-plane XXZ, $\Delta=0.55$, $h_s=0.25$ | $3.174\times10^{-4}$ | $1.244\times10^{-2}$ | $6.70\times10^{-3}$ | $4.09\times10^{-4}$ |
| Easy-axis XXZ, $\Delta=1.45$, $h_s=-0.2$ | $3.549\times10^{-4}$ | $2.036\times10^{-2}$ | $9.29\times10^{-3}$ | $5.58\times10^{-4}$ |

The shifted CG relative residual stayed below $10^{-7}$. The largest
relative residual evaluated without the shift was about $7.1\times10^{-3}$.
Final Pepsy energy readout and DMRG2/FIT norm-squared readout agreed with
their exact contractions within $6\times10^{-9}$ and $1.5\times10^{-7}$
in absolute error, respectively. Halving the Heisenberg time step to $0.01$
at fixed final time gave $1-F=5.841\times10^{-4}$.

## Validation and limits

- Ran `JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -Bu examples/peps_tdvp_xxz.py`
  with the existing Python 3.12 environment, JAX 0.11.2 and Quimb 1.15.0.
- Focused PEPS boundary numerics, ALS CG and global JAX regression selection
  yielded 44 passes and four CuPy failures. The failures occur in Autoray
  0.8.4's namespace-cache lookup for an unhashable `cupy.cuda.device.Device`,
  on the untouched Quimb direct-boundary path. No full-suite pass is claimed.
- Ruff, plan/journal local links and `git diff --check` passed.
- An early one-sided prototype gave Heisenberg infidelity $4.6\times10^{-3}$
  with a different preparation. It motivated the two-sided variant and is
  not a controlled comparison of sweep orientations. The working example
  still fuses each four-spin physical column. Factoring columns, adding a
  gauge-aware preconditioner and verifying larger lattices remain proposed.
