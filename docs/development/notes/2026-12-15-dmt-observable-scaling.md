# DMT observable scaling and contraction follow-up

Fixed diagnostic overflow and reduced observable-protection overhead without
changing protected constraints, truncation policy, or nonlocal replay routing.

## Scale ownership

The [review](../../../history/2026-12-15-mpo-dmt-review.md) reproduced
`OverflowError` with opposite ordinary-state/observable exponents of ±400,
even though their combined physical expectation is finite. Observable errors
were converted to physical units before applying the external state exponent.
The ordinary report adapter also evaluated the state scale independently.

For bounded scalar readouts a,b with logarithmic scales ℓ_a,ℓ_b and the
external state scale ℓ_ρ, compute the defect with s=max(ℓ_a,ℓ_b):

$$
\log\epsilon_O=
\log\left|a e^{\ell_a-s}-b e^{\ell_b-s}\right|
+ {\color{blue}s}+{\color{purple}\ell_\rho}.
$$

Combine the logarithms before exponentiation. A zero defect remains zero.
An absolute diagnostic above float range becomes infinity; underflow becomes
zero. These representability limits do not disable the existing scaled
constraint/trace checks or change numerical feasibility decisions.

The ordinary adapter sets the workspace's observable log scale once; workspace
copies preserve it. Split, sweep and interval observable errors are therefore
already in physical state-and-observable units. The ordinary report adapter
rescales its other norm/error fields with the same safe scalar helper and
does not rescale observable fields twice. Pauli workspaces keep zero external
state scale. Observable input snapshots and changed-range invalidation remain.

## Contraction and rank reuse

Replace the three-input observable-environment einsum with two native matrix
products. Intermediate storage is proportional to state bond × observable
bond × local dimension, avoiding simultaneous summation over both virtual
bonds at each output entry on NumPy. The mirrored contraction shares the
same implementation with exchanged core bond axes. Reshape/transpose and
matrix products retain backend, dtype, device and gradients.

Automatic side selection computes its two initial ranks once. After each
observable, only the chosen side changes, and its augmented rank is already
known. This reduces 4m basis calculations to 2+2m for m observables, with the
same ordering and tie-breaking. No numerical ranks survive tensor writes.

Complete 12-site compression against the baseline `8c1a4494` implementation,
four alternating warmed timings per variant, one CPU BLAS thread:

| Backend | Observable count | Baseline median | Updated median | Speedup |
| --- | --- | --- | --- | --- |
| NumPy | 1 | 73.1 ms | 64.0 ms | 1.14× |
| NumPy | 7 | 187.7 ms | 113.2 ms | 1.66× |
| Torch CPU | 1 | 85.1 ms | 82.9 ms | 1.03× |
| Torch CPU | 7 | 201.1 ms | 165.0 ms | 1.22× |

Inputs: complex128 `mixture(12, rank=64)` from the ordinary replay tests,
chi=32, zero cutoff/refinement, `regions=()`, full-region checks off and
reports on. Observables were normalized collective Z-squared, optionally
plus six ZZ pairs `(i,i+6)`. Both variants used the same current splitting
and diagnostic code; baseline observable preparation/contractions and side
selection were loaded from Git solely inside the benchmark process.
Canonicalized physical output differences were at most 1.02e-16 in
Hilbert–Schmidt norm; protected expectation defects were below 4.9e-16.
Core-array equality is inappropriate because the canonical gauge can differ.
These are local CPU measurements, not GPU or trajectory performance claims.

## Validation and upstream classification

Classification: **adopt** native reshape/transpose/matmul operations; no
compatibility shim, dependency change, or installed-library edit.
The installed versions, signatures and official upstream checks from the
[same-task review](../../../history/2026-12-15-mpo-dmt-review.md) still apply.
The nonlocal interval-routing proposal remains separate and unimplemented.

New regressions cover opposite ±400 exponents across both split methods and
compression, sandwich, interval and multi-gate replay; combined-scale scalar
errors and diagnostic range limits; independent noncontiguous rectangular
environment contractions and refreshes on NumPy/Torch/JAX; complex Torch
gradients in both directions; dependent-observable side choices; and lossy
four-qutrit compression with adjacent/nonlocal gate replay against independently
embedded dense targets.
The independent Torch test oracle explicitly resolves lazy conjugation before
NumPy conversion; an initial oracle conversion failure was not a DMT failure.

Final validation results and working-tree status are in the
[fix handoff](../../../history/2026-12-15-mpo-dmt-fixes.md).
The broad selection passed 869 tests with one unavailable-CuPy skip and one
existing expected failure; the two final qutrit regressions and nine downstream
DMT tests also passed. No full-suite result is claimed.

## Follow-up: observable channel underflow

Whole-core normalization could erase nonzero channels under finite reciprocal
virtual gauges. On the six-site product mixture at chi=8, a collective
Z-squared observable with diagonal bond factors `(1e-200, 1, 1e200)` and
their inverses changed its independent expectation by 0.0174 while reporting
zero error. Float32 factors of `1e±30` also reproduced a measurement defect.

For neighboring cores A,B, let l_mu,r_mu be their channel maxima, replacing
zero maxima by one. Apply the diagonal gauge

$$
{\color{blue}c_\mu}
=\exp\!\left[\tfrac12(\log l_\mu+\log r_\mu)\right],\qquad
{\color{purple}A'_{a\mu p}}
=\frac{A_{a\mu p}}{l_\mu}c_\mu,\qquad
B'_{\mu bq}=\frac{B_{\mu bq}}{r_\mu}c_\mu.
$$

The contracted operator is unchanged because c_mu squared equals l_mu r_mu.
Neither their ratio nor their product is materialized. Process bonds in
descending initial `max(abs(log(l)-log(r)))`: a chain-order pass spread the
extreme scale into neighboring bonds and still lost information in the probe.
The ordering uses host scalar decisions; array operations remain native.
Keep zero endpoints in this invertible gauge to retain their derivatives.

Balancing and each whole-core normalization check for nonzero entries lost
to underflow. If this finite-precision repair is insufficient, raise before
state commit; do not claim support for every ill-conditioned gauge. No change
to protected constraints, cutoff policy, or nonlocal replay routing is made.
Conversion to the state's precision checks nonzero masks as well, so a source
entry lost during alignment cannot bypass the later normalization guards.

Classification: **adopt** native channel equilibration and precision guards;
no compatibility shim or dependency modification. The installed versions
were rechecked and match the review above; the same official Quimb, Autoray,
Cotengra and Symmray pages were revisited for this follow-up.
New checks cover lossy ordinary/Pauli compression on NumPy/Torch/JAX in both
precisions, complex Torch gradients including zero endpoints, and failed
normalization without a state or canonical-metadata commit.
The timing table above predates this channel-balancing follow-up; the final
preparation path has not been benchmarked again.
Later final-path measurements and a further complex-subnormal repair are in
the [deeper review](2026-12-15-dmt-deeper-review.md).
