# 2026-12-10 — PEPS TDVP solver stability and gauge balancing

Validation started on `develop` at `185d168`. The fixed-cap comparison
uses the [seeded TFIM quench](../examples/peps_tdvp_tfim.py) on a $4\times4$
open lattice with $D=4$, nominal cap 56, merged cap 49, and ridge
$10^{-4}$. [Previous stability audit](2026-12-10-peps-tdvp-stability-audit.md).

## Implemented

- Torch reports CG iterations, total metric matvecs, and both residuals.
  Profile mode adds timings and probes $S$ and $g$ along central horizontal
  and vertical bond gauges.
- Full bond-Gram balancing is available to Torch and JAX. It applies a
  matrix gauge on each bond and transports the warm start and velocity.
- Torch can precondition the shifted system using a low-rank Nyström
  approximation of the coupled metric. Sketch setup counts toward cost.

Gram balancing is opt-in. Torch automatically selects the sketch for
large, weakly shifted CPU and CUDA solves. [API and parameters](../docs/api/optimizers/peps.md#deterministic-real-time-tdvp).

## Joint solver at fixed shift

Cold-start Torch CPU solves used the original $t=0$ state and the diagonal
JAX midpoint trajectory at $t=0.2$. Balancing used eight diagonal passes.
Times include preparation and the preconditioner. Each true shifted
residual was below $10^{-7}$ and the rank-96 physical velocities matched
ordinary CG to relative $1.4\times10^{-6}$ or better.

| Time | Sketch rank | CG iterations | Total metric actions | Solve time |
| ---: | ---: | ---: | ---: | ---: |
| 0.00 | 0 | 382 | 386 | 5.68 s |
| 0.00 | 64 | 146 | 214 | 3.19 s |
| 0.00 | 96 | 99 | 199 | 2.99 s |
| 0.20 | 0 | 385 | 389 | 5.68 s |
| 0.20 | 64 | 172 | 240 | 3.65 s |
| 0.20 | 96 | 125 | 225 | 3.36 s |

Exact site-block Jacobi increased iterations from 381 to 726 and from
373 to 595 in a separate comparison at the same shifts and tolerance.
Block actions matched the full metric on single-site probes to relative
$3.4\times10^{-14}$. Setup took 3.73 to 4.26 s. The coupled sketch gave
the useful speedup on this fixture.

## Default sketch with midpoint warm starts

Matched runs used the same seeded state, time step $0.02$, ridge $10^{-4}$,
and eight diagonal balancing passes. Counts include sketch setup, both
midpoint stages, and true residual checks.

| Device | Boundary cap | Steps | Ordinary CG matvecs | Rank-96 matvecs | Ordinary / rank-96 time |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU | 32 | 3 | 2,194 | 1,148 | 19.08 / 10.68 s |
| CPU | 56 | 3 | 2,198 | 1,153 | 31.41 / 18.10 s |
| CUDA | 56 | 2 | 1,469 | 771 | 15.03 / 8.34 s |

The largest phase-aligned normalized state difference was $3.5\times10^{-7}$.
All shifted residuals stayed below $10^{-7}$. Rank 64 gave smaller savings
on both devices in the matched comparisons. The default rank-96 rule
uses a half-boundary cap of at least five, at least 2,048 tensor parameters,
and $0<\mathrm{ridge}\le10^{-4}$. A failed sketch solve retries ordinary CG
at the same shift. Explicit `preconditioner_rank=0` selects ordinary CG.

## Mixed virtual gauge

At $t=0.2$, a real invertible shear on the central horizontal bond and its
inverse preserved the dense state. After eight balancing passes, the
relative difference between the two projected physical velocities was
$5.67\times10^{-3}$ with diagonal balancing and $4.22\times10^{-6}$ with
full Gram balancing. Physical velocity errors were about $5.77\%$ and
$4.25\%$, respectively. Individual compressed gauge probes remained nonzero.

The trajectory used the same step size and cap as the earlier diagonal
JAX CUDA run. Both used $\Delta t=0.02$ and eight balancing passes.
[Diagonal reference](2026-12-10-peps-tdvp-tfim-refinement.md#higher-boundary-caps-over-time).

| Time | Diagonal fidelity | Gram fidelity | Gram physical velocity error |
| ---: | ---: | ---: | ---: |
| 0.20 | 0.995085331 | 0.997883655 | 3.60% |
| 0.40 | 0.981568513 | 0.991643721 | 7.10% |
| 0.60 | 0.937051961 | 0.967549544 | 15.42% |
| 0.80 | 0.841128796 | 0.884517529 | 30.19% |
| 1.00 | 0.645390587 | 0.710640942 | 48.70% |
| 1.20 | 0.371128490 | 0.376943179 | 74.26% |

At $t=1.2$, Gram balancing had larger physical velocity error than the
diagonal run ($74.26\%$ versus $51.45\%$) and larger energy drift per site
($+0.1018$ versus $+0.06855$). The maximum shifted CG residual was below
$10^{-7}$ in both runs. The Torch CLI also exercised Gram balancing and
the sketch together for a midpoint step, with both shifted residuals below
$10^{-7}$.

```bash
JAX_PLATFORMS=cuda python examples/peps_tdvp_tfim.py --backend jax \
  --boundary-chi 56 --balance-mode gram --steps 60 --report-every 10 --velocity-error
python examples/peps_tdvp_tfim.py --backend torch --boundary-chi 56 \
  --balance-mode gram --preconditioner-rank 64 --steps 1 --profile --velocity-error
```

## Midpoint and amplitude

On JAX CUDA with diagonal balancing, one step of size $0.02$ starting at
$t=0.2$ differed from two half steps by $1.13\times10^{-4}$ in normalized,
phase-aligned state distance. Halving the time step through $t=0.4$ changed
exact-reference fidelity from $0.981568531$ to $0.981625029$. Scaling all
site tensors and the warm start after each accepted step, using the exact
dense norm, restored norm from $0.02742$ to one at $t=0.4$ and changed
fidelity by about $1.2\times10^{-8}$. This was an integration experiment.
Uniform tensor scaling rescales $S$ and the adaptive shift by the same
factor, so the fitted velocity follows the amplitude scaling in exact
arithmetic when the frozen contraction transforms covariantly.

## Validation

The PEPS TDVP, PEPS sweep CG, public API, and package layout selection had
95 passing tests. The five failures also reproduced from the baseline
commit in a separate checkout. The NumPy sweep case fails in Cotengra
constant folding. Four CuPy sweep cases fail in Autoray device dispatch.
Ruff, the skill catalog validator, and `git diff --check` passed.
