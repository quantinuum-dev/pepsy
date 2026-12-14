# 2026-12-14 — CCSAQ and Gauss–Newton refinement

Added `refine_solver="ccsaq"` and `refine_solver="gauss-newton"` on
`develop` at `34565e8`. These changes are in the working tree.

CCSAQ uses the existing NLopt objective, autodiff gradients, and feasible
iterate selection. Gauss–Newton uses SciPy for pure MPS global fidelity.
The mixed derivative of a contracted inner product provides the projected
state curvature through Torch or JAX. The same construction applies to the
mean RDM constraint when each normalized patch has at most 4096 entries.
Explicit constraints and larger RDM patches use exact curvature. The
objective model uses diagonal damping of $10^{-4}$. The [API guide](../docs/api/fitting/local.md#rdm-first-fit-with-constrained-refinement)
describes the supported configurations and the RDM acceptance bound.

## Validation

The eight focused tests passed. They compare both curvature products to
dense finite-difference Jacobians on Torch and JAX, reproduce zero-slack
MPS fidelity refinement against dense results, and compare MMA and CCSAQ
for density MPOs at zero and positive slack. Ruff and `git diff --check`
passed. The 114 smoke tests passed after an editable install in a temporary
environment. The package-layout test uses Python's isolated mode and needs
an installed package to import Pepsy.

The 503-case DMT and gradient-solver run reported 490 passed, 11 skipped,
and two failures in the JAX fixed-bond cache tests. Both failures
reproduced on `34565e8` because the tracing wrapper dropped keyword
arguments. Forwarding them in the test wrapper preserved the cache
assertions, and both repaired cases passed when rerun.

## Warm CPU comparison

Each row uses the same first-stage seed and bound within a case. Torch
complex128, a bond-two evolution MPO, two-site lattice patches, and zero
RDM slack were used throughout. The nominal solve budgets were two
seconds at 3×3 and four at 4×4. Each refiner ran twice in reverse order.
The 3×3 case had 400 real parameters. The 4×4 case had 9552. Due to the
solvers' stopping points, the actual times were 2.02–2.39 s and 4.02–4.87 s.
Fitting the first-stage seed and warming the curvature products were
outside the solve budgets.

| Refiner | 3×3, χ = 4 median infidelity | 4×4, χ = 16 median infidelity |
| --- | ---: | ---: |
| First-stage seed | 0.015052 | 0.098823 |
| NLopt MMA | 0.004421 | 0.085291 |
| NLopt CCSAQ | 0.004622 | 0.083967 |
| SciPy exact Hessian-vector products | 0.014356 | 0.098460 |
| SciPy damped Gauss–Newton | 0.014588 | 0.098459 |

All 16 refinement runs met the original mean squared RDM cap and lowered
infidelity. Dense checks reproduced both Gauss–Newton results. At χ = 16,
CCSAQ lowered the RDM error from $5.07539\times10^{-7}$ to
$4.59935\times10^{-7}$. The warm Gauss–Newton RDM product took about 116 ms
versus 156 ms for the exact product on that case. Its objective product
took about 43 ms versus 24 ms. The trust-region runs took six iterations
in the same 4×4 budget. GPU timing and long-run convergence remain
unmeasured.
