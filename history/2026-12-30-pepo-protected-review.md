# 30 December 2026 — Real Pauli PEPO review

Reviewed [protected replay](../docs/api/optimizers/pepo.md#protected-svd)
from `2612f4d1` on a clean export of `develop` at `36e993c6`. The small
counterexamples also reproduced in the working tree. This uncommitted
journal is the only repository change from the review. No fixes or pushes.

## Reproduced issues

- [Conversion](../src/pepsy/operators/pauli_pepo.py#L45) compares the
  imaginary part against the largest entry anywhere in a core. On a
  four-site path around an open 2×2 square, encode
  $\rho=(I^{\otimes4}+Z^{\otimes4})/16$ in two virtual channels.
  Multiply the middle Z factors by $\pm i\,10^{-14}$ with opposite
  signs and the endpoints by $10^{14}$. Conversion accepts the gauge
  and changes $\langle Z^{\otimes4}\rangle$ from 1 to 0. Check local
  reality separately for each virtual tuple before projecting.
- [Numerical rank](../src/pepsy/optimizers/_pepo_protected.py#L219)
  can discard physical information even with spare rank and zero cutoff.
  The same path with real middle factors scaled by $10^{-8}$ and endpoints
  by $10^8$ loses the Z string under an SU identity gate at $\chi=8$.
  BP retains it. On the [four-qubit fixture](../tests/test_pepo_protected.py#L24)
  with the first four gates, real Pauli $\alpha=10^{-4}$ and $\chi=16$,
  both methods keep rank 7 and give full Frobenius error 1.015.
  The frozen residual stays below $10^{-15}$.
- [Computational weighting](../src/pepsy/optimizers/_pepo_protected.py#L280)
  at $\alpha=10^{-5}$ gives Frobenius error 596 for a two-site identity on
  the all-zero 2×2 product density. The frozen check passes on the already
  inaccurate target. Prefer an unweighted exact path when possible and
  detect ill-conditioned transformations.
- [Trace BP](../src/pepsy/optimizers/_pepo_protected.py#L108) starts
  every edge with equal entries. Represent one product bond with factors
  $(1,-1)/2$ and $(1,-1)$, using local coefficient vectors $(f,0,0,f)$
  with $f=1,1/2$ in each row. Both environments reject the trace-one
  input on an identity gate. Retry a distinct initial direction on a
  zero message and retain the final trace guard.
- [Boundary validation](../src/pepsy/operators/pauli_pepo.py#L13) accepts
  a periodic 2×2 network. Parallel bonds then break the single-bond lookup.
  Check multiplicities. The [benchmark](../examples/pepo_protected_ising_4x4.py#L62)
  applies `eigvalsh` directly to ordinary SU pairs with Hermiticity defect
  up to 0.00101. Report the defect and label any Hermitian-part spectrum.

## Physical checks

With converged BP on the four-qubit tree, independent enumeration of
256 Pauli strings reproduced the reported weighted error within $2\times10^{-16}$
across both bases, complex gauges and all three split rules. Closing the
loop with the fifth fixture gate at $\chi=4$, $\alpha=0.4$ and optimized
BP gave trace 1.1094 and minimum eigenvalue −3.145 despite convergence
and a maximum frozen residual below $1.4\times10^{-14}$. This illustrates
the documented limit of product environments.

[4×4 Ising schedule](../examples/pepo_protected_ising_4x4.py), Quimb 1.16,
$\chi=8$, $\alpha=0.4$, 20 iterations, normalized pair RMS. The plain
control replaced only the split with a capped SVD at the same numerical
rank threshold in a temporary process. All listed message solves converged.

| Split | SU, 2 steps | BP, 2 steps | SU, 4 steps | BP, 4 steps |
| --- | ---: | ---: | ---: | ---: |
| Plain weighted | 0.000652 | 0.000631 | 0.009289 | 0.008304 |
| Optimized trace | 0.000690 | 0.000683 | 0.009261 | 0.008391 |
| Optimized pair | 0.000629 | 0.000594 | 0.008979 | 0.008881 |
| Projected pair | 0.000622 | 0.000609 | 0.009143 | 0.008613 |
| Conventional pair | 0.020766 | 0.019631 | 0.067226 | 0.064999 |

At unit weight the two-step plain BP RMS was 0.001122 and optimized
pair BP gave 0.001990. Ordinary SU gave 0.001157 after two steps and
0.034147 after four. At $\alpha=0.4$, conventional pair protection can
use the full eight-direction budget on full-rank borders. Its four-step
BP trace error was only 0.000028 despite the large RMS. Optimized BP's
physical trace error rose from 0.000029 to 0.014805.
One single-threaded two-step BP replay spent 2.08 of 2.25 seconds
refreshing messages. Profiling suggests prioritizing environment reuse.

## Validation

Quimb 1.16 passed 217 tests with 21 skips across both PEPO optimizer
modules, Pauli DMT, cutoffs, public API and package layout. Quimb 1.15
passed the 32 protected tests and reproduced the original two-step
benchmark. The DMT mathematics probe, focused Ruff and whitespace checks
passed. The full suite was not run.
