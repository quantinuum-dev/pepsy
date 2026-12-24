# Adaptive DMT with weak pivots and subnormal centers

The [second review](../../../history/2026-12-24-dmt-review-b.md) gives
the reproductions on `d361b020`. Before these fixes the four-site case
dropped both optional triples and the 132-site identity transfer failed.

## Fixed border

Write the protected rows as $R=[P\ B]$ and columns as
$C=[P^\dagger\ D^\dagger]^\dagger$. Eliminating the shared pivot
gives the minimum completion rank

$$
{\color{purple}r_{\min}} =
\operatorname{rank} R + \operatorname{rank} C
- {\color{blue}\operatorname{rank} P}.
$$

Counting these ranks requires no division by small singular values.
The [solver](../../../src/pepsy/operators/_dmt_refine.py) reuses the
pivot SVD and applies the same absolute numerical threshold to all three
spectra. It keeps a valid conservative seed when the Schur solve is unsafe.
Otherwise it first factors the fixed border with a zero free block.
If needed it fills the free block with $D P_{\rm stable}^{+} B$ using
only well-conditioned pivot directions. Both constructions retain the
weak protected entries. The accepted seed pays its actual numerical
rank and uses the remaining capacity for the residual.

The row and column constraints, norm limit and post-QR checks still
apply. A measured minimum over the limit permits a tier retry. When
that minimum fits but neither construction is safe, strict mode raises
`FloatingPointError`. The fallback makes no general optimality claim.

- The [four-site regression](../../../tests/test_pauli_dmt_tiers.py)
  retained both triples at caps 6 and 8 with a rank-four border, including
  a 25% reserve at cap 8. The uncoupled case gave zero sampled marginal
  error. The coupled case also matched its dense result to absolute
  tolerance 1e−14.
- A separate dense reference used seed 1843, 16 real and 16 complex
  rotations of a ten-dimensional target, caps 5 and 6, and both absorption
  directions. Three pivot directions coupled to the free block. The
  fourth had singular value 1e−10 and no coupling. Across the 128 splits
  the largest fixed-border defect was 4.61e−15 and the largest free-block
  error against the direct dense completion was 9.25e−15 or less.
- [Refinement tests](../../../tests/test_dmt_refinement.py) separate a
  rank rejection from an unsafe completion and check a pivot below the
  user cutoff on NumPy, Torch and JAX. Stabilized Torch gradients for a
  protected scalar agreed within 1.1e−12. An exploratory backward pass
  with stabilization disabled failed on a residual with repeated zero
  singular values. Torch registration and defaults are unchanged.

## Complex normalization

**Adopt** the existing observable component-wise real division for
canonical scaling, trace contractions, marginal panels and weighted
purity. It preserves the native array dtype and avoids a reciprocal
overflow when the divisor is a representable subnormal. The
[same-session compatibility review](2026-12-24-dmt-review.md#compatibility)
applies. No backend registration or dependency changes were needed.

For 132 weighted product cores at α = 0.2 the center norm was 2.445e−39.
On CPU the NumPy and Torch `complex64` identity transfers both gave
trace and purity within 4e−6 of one. The NumPy tests also exercised
an adjacent gate with floating-point overflow, invalid operations and
division by zero configured to raise. On this CPU JAX flushed the
subnormal to zero in `complex64` and rejected the unresolved trace.
The JAX `complex128` transfer returned trace and purity of one.
