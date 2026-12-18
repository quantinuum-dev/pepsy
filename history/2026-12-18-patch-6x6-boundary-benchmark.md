# 2026-12-18 — Boundary closures on 6×6 PEPS

- Scope — explain CMI and compare boundary closures, site clusters, windows,
  and the edge series against exact norms.
- Branch and baseline — `develop` at `2c0c1a6`. Benchmark only. This handoff is
  uncommitted.

The benchmark used open 6×6 PEPS with physical and virtual dimension 2 and
float64 tensors. The positive random tensors use independent uniform entries
in [0.2, 1.8] and the signed tensors use standard normal entries. Each group
uses seeds 17, 42, and 83. The third case is a coherent zero-field
ferromagnetic Ising PEPS at $K=0.44$, with positive entries. Each site is
Frobenius-normalized.

Two exact contractions of the fused double layer agreed to relative tolerance
$10^{-11}$. The Ising norm also agreed with an independent spin transfer
matrix to $2.4\times10^{-14}$ relative error. With Quimb 1.16.0, Cotengra
0.8.4, and one BLAS thread, the direct greedy tree took about 1.1 ms to plan and
1.0 ms to execute. The exact Pepsy column sweep took about 2.7 ms warm.

The table gives absolute relative error in the squared norm. Random columns
are medians of the three seeds. BP patches and series terms share a converged
D2BP message set per state, with residual tolerance $10^{-11}$.

| Method | Positive random | Signed random | Positive Ising |
| --- | ---: | ---: | ---: |
| BP | 6.17e-4 | 1.72% | 62.5% |
| BP windows 2×2 | 2.03e-5 | 4.78% | 22.9% |
| BP windows 3×3 | 1.98e-7 | 1.79% | 5.81% |
| BP windows 4×4 | 1.07e-9 | 0.173% | 1.37% |
| BP windows 5×5 | 4.04e-10 | 0.0996% | 0.235% |
| Site cluster $L=6$ | 9.28e-7 | 1.80% | 9.81% |
| Site cluster $L=8$ | 2.93e-8 | 0.607% | 3.98% |
| Site cluster $L=10$ | 1.41e-9 | 0.440% | 1.48% |
| Edge series $k=4$ | 2.04e-5 | 6.43% | 37.1% |
| Edge series $k=6$ | 1.64e-5 | 3.21% | 31.0% |
| Edge series $k=8$ | 3.59e-7 | 2.37% | 27.6% |
| Edge series $k=10$ | 1.58e-7 | 0.731% | 26.0% |

The edge series uses Pepsy's default multi-excitation resummation. The
integer site cutoff uses generalized-loop regions. The public integer edge
cutoff and an independent enumeration from induced site regions both found
1,365 terms at $k=10$ and gave the same estimates for all seven states.
Integer enumeration added about 78 seconds during the concurrent benchmark.
After reusing that geometry, the series took about 2.1 seconds per state.
The 6×6 full patch agreed with the reference to $4\times10^{-15}$ relative
across every boundary guess. The comparison stopped at cutoff 10.
For 2×2 patches, fixed $|0\rangle\langle0|$ gave median errors 88.4% and 58.9%
on positive and signed random states, respectively. Identity closure gave
59.8% and 44.6%. One parallel D2BP update from identity gave 0.52% and 8.64%.
Keeping only the leading eigenvector of that update gave 0.105% and 190%.

On a six-leg column frontier, width-two CMI with a centered separator gave
errors 1.09e-6 and 0.929% for positive random and Ising, respectively. Searching
contiguous separators at the same width reduced them to 6.13e-8 and 0.733%
and increased warm time from about 3.7 ms to about 16 ms. The centered
width-four separator gave 3.44e-9 and 0.0272% in about 4 ms. The signed norm
tensors do not satisfy the entrywise nonnegativity requirement for CMI.

Reproduction scripts and raw values are in
`/tmp/pepsy-patch-6x6-20261218/`. No package code or pytest files changed.
