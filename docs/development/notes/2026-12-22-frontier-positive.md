# Positive grids and double-layer PEPS · 2026-12-22

**Exact contraction is practical at both sizes.** Median time with a greedy
path was 0.57–0.58 ms for the flat 6×6 network and 3.97–3.98 ms for the
4×4 PEPS norm. Dense boundary MPS was the strongest approximation for
high accuracy at low latency in these tests.

## When did sparse MPS help?

- At $K=1024$, sparse MPS with $\chi=32,b=64$ reduced RMSE relative to
  complete BP assignments on all four families. It took 3.1–4.0 times as
  long. At the same K the 6×6 uniform RMSE improved sevenfold, compared
  with a factor of 1.13 on 4×4 uniform norms.
- On each family, **BP + K at 4096 was faster and more accurate than
  sparse MPS at 1024**. The two representations spend K differently.
  This is a time comparison. Memory use was not measured.
- On 6×6 uniform inputs, sparse MPS at 1024 outperformed loops through
  degree 8 in accuracy and time. On uniform 4×4 norms, even the sparse
  4096 setting had larger RMSE than degree 8 and took eight times as long.
- Larger loop cutoffs sometimes increased error. On lognormal norms,
  going from 4 to 8 lowered median absolute relative error from 0.305% to
  0.234% while worst error rose from 1.84% to 3.59%.

## Relative RMSE (%) · median wall time (ms)

Each cell covers the same 12 seeds within a column. Values below
$10^{-11}$ percent lie near floating-point roundoff.

| Method | Flat uniform | Flat lognormal | Norm uniform | Norm lognormal |
|---|---:|---:|---:|---:|
| BP | 0.13 · 20.7 | 3.57 · 34.7 | 0.0813 · 8.13 | 3.38 · 12.7 |
| Loops 4 | 0.00395 · 36.5 | 0.99 · 50.5 | 0.0013 · 13.9 | 0.696 · 18.4 |
| Loops 6 | 0.00375 · 71.5 | 0.85 · 85.6 | 0.000972 · 23.8 | 1.08 · 28.4 |
| Loops 7 | 0.00132 · 102 | 0.823 · 116 | 0.000393 · 32.3 | 1.04 · 37.1 |
| Loops 8 | 0.00126 · 259 | 0.76 · 273 | 0.000392 · 66.9 | 1.2 · 72 |
| BP + K 16 | 0.071 · 22.1 | 2.03 · 36.2 | 0.0813 · 9.61 | 2.89 · 14.3 |
| BP + K 64 | 0.0129 · 22.9 | 0.505 · 37 | 0.0807 · 11.8 | 1.75 · 16.4 |
| BP + K 256 | 0.000419 · 25.6 | 0.0491 · 39.8 | 0.0335 · 21.3 | 1.02 · 26.2 |
| BP + K 1024 | 2.51e-6 · 32.9 | 0.00195 · 47 | 0.00363 · 55.2 | 0.28 · 58.8 |
| BP + K 4096 | <1e-11 · 36.3 | <1e-11 · 50.3 | 0.000795 · 170 | 0.0465 · 175 |
| Sparse 16 / 4 / 8 | 0.0666 · 43.2 | 1.98 · 58 | 0.0807 · 16 | 3.05 · 21 |
| Sparse 64 / 8 / 16 | 0.00675 · 50.3 | 0.398 · 65.9 | 0.0776 · 21.3 | 2.31 · 28.1 |
| Sparse 256 / 16 / 32 | 0.000504 · 69.4 | 0.0529 · 84.9 | 0.0384 · 66.9 | 1.27 · 69.6 |
| Sparse 1024 / 32 / 64 | 3.59e-7 · 131 | 0.000529 · 147 | 0.00322 · 216 | 0.228 · 216 |
| Sparse 4096 / 64 / 128 | <1e-11 · 210 | <1e-11 · 224 | 0.000686 · 536 | 0.0554 · 542 |
| Wide 256 | 0.000135 · 73 | 0.0284 · 88 | 0.0311 · 140 | 0.935 · 121 |
| Wide 1024 | 3.35e-7 · 132 | 0.000348 · 148 | 0.00211 · 670 | 0.0808 · 541 |
| MPS χ 1 | 1.75 · 2.96 | 64 · 2.97 | 0.835 · 1.56 | 55.7 · 1.53 |
| MPS χ 2 | 0.524 · 3.11 | 15.5 · 3.14 | 0.676 · 1.83 | 21 · 1.85 |
| MPS χ 4 | 0.0134 · 3.21 | 0.894 · 3.33 | 0.232 · 2.25 | 11.2 · 2.35 |
| MPS χ 8 | 0.000242 · 3.53 | 0.036 · 3.56 | 0.00934 · 3.91 | 0.806 · 3.9 |
| MPS χ 16 | 8.44e-9 · 3.97 | 0.0000576 · 3.96 | 0.000064 · 5.65 | 0.0635 · 5.68 |
| MPS χ 32 | <1e-11 · 4.14 | <1e-11 · 4.14 | 1.53e-6 · 8.44 | 0.0045 · 8.45 |
| MPS χ 64 | <1e-11 · 4.12 | <1e-11 · 4.09 | 5.87e-9 · 12.3 | 0.000141 · 12.3 |
| MPS χ 81 | <1e-11 · 4.09 | <1e-11 · 4.04 | <1e-11 · 14.4 | <1e-11 · 14.4 |

**BP + K** keeps complete assignments in the BP basis. **Sparse** lists
$K/\chi/b$ for the [branching MPS](2026-12-22-frontier-branching.md).
K includes the vacuum. Its other slots hold reusable connected patterns.
**Wide** keeps K fixed with loose caps $\chi=81,b=729$. Both sparse
schedules use magnitude pruning, incremental updates and beam 8192.
No search bound was unresolved. No Gram refit was applied.
**MPS** uses QR center moves and local SVD in the original basis.

## Inputs and checks

[Run the benchmark](../../../examples/sparse_frontier/README.md#positive-grids-and-peps-norms)
to generate the [driver's](../../../examples/sparse_frontier/positive_bench.py)
raw samples, timing breakdown and interactive comparison.

- 48 open grids, 25 configurations each, 1200 evaluations. Seeds 0–11
  for every family. Draw source entries independently from $U(0,1)$ or
  $\exp(1.25\,N(0,1))$. All source tensors are positive real arrays.
- **6×6 flat** uses $D=3$ and no physical legs. The saved Cotengra order
  exposes up to seven legs, so $K=4096$ covers all $3^7=2187$ assignments.
- **4×4 PEPS** uses $D=3$ and a two-dimensional physical leg. Fuse the
  physical trace locally before timing. The resulting grid has dimension
  9 per edge. The row sweep exposes up to five legs, or $9^5=59049$
  assignments. The norm is squared.

$$
{\color{blue}B}_{(a,a')(b,b')(c,c')(d,d')}
=\sum_{s=0}^1{\color{purple}A^s_{abcd}}\,
\overline{{\color{purple}A^s_{a'b'c'd'}}},
\qquad {\color{green}Z}=\langle\psi|\psi\rangle.
$$

All 24 norms agreed with independent contractions of the 65,536
wavefunction amplitudes within $6.7\times10^{-16}$ relative error.
Dense $\chi=81$ agreed with exact contraction on every sample.
The study does not cover signed or complex PEPS, larger cuts or GPU costs.

$$
{\color{purple}\mathrm{RMSE}_{\%}}
=100\sqrt{\frac1{12}\sum_{j=1}^{12}
\left(\frac{{\color{blue}\widehat Z_j}}{{\color{green}Z_j}}-1\right)^2}.
$$

## Timing protocol

One warmed run per configuration per input, shuffled within each input.
CPU, one BLAS thread. All BP methods include the same D1BP solve on the
closed grid at tolerance $10^{-10}$. All solves converged in 9–21 steps.
Loops use Pepsy's edge-resolved series with multi-excitation correction,
through the stated number of excited edges. No terms were skipped.
MPS methods and BP + K use the same site order per grid.

Medians exclude building inputs, preparing plans, enumerating loop geometry
and warming dispatch. Plan construction for the whole schedule took 13.8 ms
on the flat grid and 5.6 ms on the norm. For a new geometry the following
enumeration costs matter.

| Degree | Flat terms | Flat ms | Norm terms | Norm ms |
|---|---:|---:|---:|---:|
| 4 | 25 | 4.75 | 9 | 1.35 |
| 6 | 65 | 151 | 21 | 16.9 |
| 7 | 105 | 709 | 33 | 52.4 |
| 8 | 247 | 3204 | 67 | 210 |

**Compatibility.** This study reuses the existing example algorithms and
the [upstream audit](2026-12-22-patch-frontier.md#upstream-audit).
The standalone driver initializes lazy dispatch before Quimb vector
reductions and evaluates a lazy wavefunction before the independent norm
check. No package or dependency changes.
