# Complex grids and double-layer PEPS · 2026-12-22

**The mean of the random tensor entries matters.** On the 6×6 centered
complex Gaussian grids, BP failed on every seed. At $K=1024$ the original
basis gave 104% RMSE for complete assignments and 335% for pivoted sparse
MPS. On the corresponding 4×4 PEPS norms BP always converged. The best
tested loop cutoff reached 1.47% RMSE.

## Two different contractions

Use 12 seeds (0–11) per column. Draw each entry as $(x+iy)/\sqrt2$.
The Gaussian ensemble uses independent standard normals. The uniform
control uses independent $U(0,1)$ components and therefore has a nonzero
mean. Both use complex128 throughout.

- **Flat** contracts a 6×6 grid directly to a complex number at $D=3$.
- **Norm** contracts a 4×4 PEPS with its conjugate at $D=3$, physical
  dimension 2 and fused dimension 9. The reference is the squared norm.
  All 24 exact results agreed with the independent sum of the squared
  magnitudes of 65,536 amplitudes to within $1.1\times10^{-14}$ relative.

$$
{\color{purple}\mathrm{RMSE}_{\%}}
=100\sqrt{\frac1{12}\sum_{j=1}^{12}
\left|\frac{{\color{blue}\widehat Z_j}}{{\color{green}Z_j}}-1\right|^2}.
$$

The error includes phase. Approximate norms can acquire imaginary parts.
For sparse $K=4096$ on Gaussian norms, the imaginary component alone had
0.133% RMS error relative to the exact norm.

## Relative RMSE (%) · median CPU milliseconds

| Method | Flat Gaussian | Flat uniform | Norm Gaussian | Norm uniform |
|---|---:|---:|---:|---:|
| Exact greedy | 0 · 0.645 | 0 · 0.654 | 0 · 10.1 | 0 · 10.1 |
| BP | — | 0.0909 · 23.8 | 3.97 · 22.9 | 0.0538 · 10.4 |
| Loops 4 | — | 0.00325 · 25.6 | 1.74 · 24 | 0.000857 · 11.5 |
| Loops 6 | — | 0.0032 · 28.7 | 1.47 · 25.1 | 0.000786 · 12.6 |
| Loops 7 | — | 0.000305 · 32 | 1.5 · 26.4 | 3.86e-5 · 13.7 |
| Loops 8 | — | 0.000171 · 47.7 | 1.59 · 30.6 | 2.86e-5 · 17.9 |
| K-state 16 | 100 · 1.47 | 0.0869 · 25.9 | 4.16 · 24.8 | 0.0511 · 12.3 |
| K-state 64 | 101 · 2.35 | 0.0253 · 26.7 | 4.43 · 27.4 | 0.0405 · 14.4 |
| K-state 256 | 97.4 · 5.19 | 0.000691 · 29.5 | 3.43 · 38 | 0.0213 · 24.5 |
| K-state 1024 | 104 · 12.8 | 3.88e-6 · 37.2 | 2.76 · 73.9 | 0.00278 · 59.8 |
| K-state 4096 | <1e-11 · 16.7 | <1e-11 · 41 | 1.63 · 197 | 0.000601 · 180 |
| Sparse 16 / 4 / 8 | 100 · 42.5 | 0.0746 · 48.2 | 4.04 · 31.8 | 0.0532 · 18.9 |
| Sparse 64 / 8 / 16 | 110 · 48.7 | 0.0212 · 56.6 | 4.48 · 38.8 | 0.0476 · 22.4 |
| Sparse 256 / 16 / 32 | 249 · 68.3 | 0.000362 · 76.6 | 4.15 · 76.7 | 0.0231 · 70 |
| Sparse 1024 / 32 / 64 | 335 · 130 | 1.12e-6 · 139 | 2.36 · 245 | 0.00299 · 230 |
| Sparse 4096 / 64 / 128 | <1e-11 · 201 | <1e-11 · 218 | 1.44 · 594 | 0.000667 · 569 |
| Wide 256 | 212 · 71.3 | 6.91e-5 · 80.4 | 3.42 · 142 | 0.0227 · 127 |
| Wide 1024 | 424 · 130 | 8.89e-7 · 140 | 2.14 · 625 | 0.00227 · 690 |
| MPS χ 1 | 100 · 3.03 | 2.5 · 3.03 | 68.4 · 1.6 | 0.732 · 1.59 |
| MPS χ 2 | 102 · 3.27 | 0.934 · 3.2 | 59.7 · 2.06 | 0.65 · 1.99 |
| MPS χ 4 | 100 · 3.54 | 0.0119 · 3.4 | 39 · 3.31 | 0.228 · 3.18 |
| MPS χ 8 | 78.3 · 4.03 | 0.000568 · 3.99 | 12.8 · 7.2 | 0.00567 · 7.01 |
| MPS χ 16 | 26.5 · 4.76 | 2.67e-8 · 4.67 | 2.47 · 13.9 | 4.17e-5 · 13.6 |
| MPS χ 32 | <1e-11 · 5.38 | <1e-11 · 5.31 | 1.06 · 20.7 | 1.19e-6 · 20.5 |
| MPS χ 64 | <1e-11 · 5.36 | <1e-11 · 5.24 | 0.161 · 33.7 | 1.32e-8 · 33.4 |
| MPS χ 81 | <1e-11 · 5.31 | <1e-11 · 5.25 | <1e-11 · 40.5 | <1e-11 · 40.3 |

- **—** indicates zero converged BP solves in 12 attempts after 1,000
  iterations at tolerance $10^{-10}$ (median failed attempt 2.10 s).
  The other three columns each had 12 convergences in 9–25 steps.
- **Flat Gaussian only** uses complete K-state assignments in the original
  basis and pivoted sparse MPS in that basis. Their times exclude the
  independent failed BP attempts. All other columns use BP frames for
  both sparse approaches and include the solve time.
- **Sparse** lists $K/\chi/b$. **Wide** uses $\chi=81,b=729$. K includes the
  reference and counts reusable connected patterns in both sparse MPS
  variants. The prefix beam was 8192 with no unresolved bounds.
  **MPS** uses dense local SVD in the original basis.
- The flat cut has at most $3^7=2187$ assignments. The $K=4096$ flat results
  are full-capacity checks. The norm cut can have $9^5=59049$ assignments.
  Dense full capacity is reached at $\chi=27$ and 81 respectively.
- Median timings use one warmed call per input with shuffled methods,
  one BLAS thread, the same site orders as the
  [positive study](2026-12-22-frontier-positive.md), and precomputed
  geometry. First-time degree-eight geometry enumeration took 3.21 s
  for the flat grid and 219 ms for the norm. Timings exclude preparing
  the arrays, checking the wavefunction and creating reusable plans.

## Interpreting the errors

1. **Cancellation.** Dropping small-magnitude terms can change their signed
   sum substantially. On the Gaussian flat grids the median absolute
   relative error at sparse $K=1024$ was 206%, with a worst case of 668%.
   A larger budget did not ensure a better answer before full capacity.
2. **Pivoting.** A tiny zero-word amplitude destabilizes the connected
   expansion. Before each projection, a left pass greedily fixes digits
   using a uniform suffix. A reverse pass optimizes each digit with the
   others fixed. Swap these digits with zero and undo the swaps afterward.
   The cost of both passes is included. This is a heuristic with no
   guarantee of finding the largest amplitude. The BP-based runs use
   the original vacuum and incremental projection.
3. **Norm accuracy.** On Gaussian norms, loops through six edges gave
   1.47% at 25.1 ms. Sparse $K=4096$ gave 1.44% at 594 ms. Dense
   $\chi=32$ gave 1.06% at 20.7 ms, and $\chi=64$ gave 0.161% at 33.7 ms.
   Exact contraction was faster on these sizes. The ordering may change
   on larger grids.

## Phase and loop checks

[Dual frames](../../../examples/sparse_frontier/bp_basis.py) align the
zero column with each incoming message and preserve the bilinear edge
contraction. The complex conjugation for the PEPS bra happens at fusion.

$$
{\color{blue}A}{\color{green}B}^{\mathsf T}=I,
\qquad P={\color{blue}A_{:0}}{\color{green}B_{:0}}^{\mathsf T},
\qquad {\color{purple}Q}=I-P.
$$

The [complex benchmark](../../../examples/sparse_frontier/complex_bench.py)
uses Pepsy's connected edge sets and contracts the nonzero symbols of the
rotated tensors. Up to degree eight the only disconnected configurations
are two vertex-disjoint plaquettes, added at degree eight. A single excited
leg vanishes at an exact BP fixed point. The [tests](../../../examples/sparse_frontier/test_complex_bench.py)
verify complete short-strip sums and the disconnected term independently.

**Compatibility.** Prototype in examples only. Quimb 1.15.0 on this machine
emitted a complex-to-real warning inside the exponential suppression in
`process_loop_series_expansion_weights`. The explicit finite loop sum above
avoids that step. Its timings and truncation rule differ from the resummed
positive benchmark. The [upstream references](2026-12-22-patch-frontier.md#upstream-audit)
were rechecked along with the installed BP and loop signatures.
NumPy 2.5.2, SciPy 1.18.0, Autoray 0.8.4, Cotengra 0.8.5.dev2+g6d7f7578b,
Symmray 0.5.1.dev5+g2105c828f. No installed code or public API changed.

[Reproduce the study](../../../examples/sparse_frontier/README.md#complex-grids-and-peps-norms).
The report covers 1,140 completed estimates out of 1,200 planned settings.
The remaining 60 are BP and four loop cutoffs on the 12 failed solves.
