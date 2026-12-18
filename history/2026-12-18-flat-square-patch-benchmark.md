# 2026-12-18 — Single-layer square patch benchmark

- Scope — compare exact contraction, window sizes, boundary closures, D1BP,
  CMI, and boundary MPS on open scalar grids.
- Branch and baseline — `develop` at `2c0c1a6`. This benchmark handoff is
  uncommitted. No package code or pytest files changed.

Each site has only its incident virtual legs. The benchmark contracts a real
scalar with no physical leg, ket-bra doubling, or squaring. The primary grid
is 6×6 with $D=2$ and $D=3$. Random cases use seeds 17, 42, and 83. Positive
tensors have log-normal entries with log standard deviation 0.7, and signed
tensors have Gaussian entries. The nonnegative model cases are ferromagnetic
Ising at $K=0.44$ and the three-state Potts model at
$K=\log(1+\sqrt{3})$. The $D=3$ Ising representation splits one of the two
virtual channels isometrically. Potts uses all three channels.

The 6×6 reference uses a direct greedy tree. The exact Pepsy column sweep
and independent classical spin-transfer contractions for Ising and Potts
agree within 5e-11 relative. On one BLAS thread, greedy planning took about
1.2 ms and applying the tree took 0.57–0.68 ms. The warm exact Pepsy column
sweep took 1.5–1.7 ms. The comparison uses float64, Quimb 1.16.0,
and Cotengra 0.8.4.

## Errors on the 6×6 grid

Entries are absolute relative errors in the scalar. Random columns are
medians across the three seeds. Window results use stride one and fixed
incoming messages during each comparison.

| Method | Positive random D=2 | Positive random D=3 | Ising D=2 | Potts D=3 |
| --- | ---: | ---: | ---: | ---: |
| D1BP alone | 2.02e-3 | 2.17e-3 | 62.5% | 70.2% |
| 2×2 fixed index zero | 19.1% | 99.0% | 95.1% | 99.3% |
| 2×2 uniform | 7.78% | 1.25% | 22.9% | 28.1% |
| 2×2 one parallel D1BP update | 0.523% | 0.0428% | 22.9% | 28.1% |
| 2×2 converged D1BP | 1.36e-4 | 3.31e-4 | 22.9% | 28.1% |
| 3×3 converged D1BP | 2.46e-5 | 3.83e-7 | 5.81% | 7.53% |
| 4×4 converged D1BP | 3.08e-7 | 3.42e-7 | 1.37% | 1.83% |
| 5×5 converged D1BP | 2.93e-8 | 4.32e-8 | 0.235% | 0.319% |
| CMI with two shared cut legs | 3.56e-5 | 6.51e-6 | 0.893% | 1.12% |
| CMI with four shared cut legs | 6.30e-8 | 8.52e-7 | 0.0245% | 0.0283% |
| Boundary MPS, $\chi=4$ | 1.81e-8 | 8.62e-7 | 3.35e-9 | 0.0168% |

CMI used centered overlaps and a column sweep. Its warm time was 3.0–3.6 ms.
Boundary MPS with $\chi=4$ took 9–11 ms. The public patch path took about
64–67 ms for 2×2 or 3×3 once messages were available. A benchmark-only
implementation prepared the region contraction expressions in advance and
differenced the sliding rectangles by axis. It reduced warm execution to
about 5.6–5.8 ms for 2×2 and 7.1–7.5 ms for 3×3, with 13–20 ms of setup.
The two paths agreed within 5e-10 relative across the tested closures. After
one parallel local update, the greedy one-hot rule selected the coordinate
with largest absolute product of the two directed messages. Its median 2×2
errors were 69% at $D=2$ and 90% at $D=3$ on positive random inputs. This
coarse cap performed worse than retaining both full local messages.

Initializing the $D=3$ Ising channels with a symmetry-preserving split of
the $D=2$ messages reproduced the $D=2$ patch sequence. The default
initialization reached a different fixed point and gave 24.4% error for a
3×3 patch. The independent exact contraction is unchanged by the channel
split.

D1BP did not converge at residual tolerance 1e-10 on any of the six signed
random networks, including damping, relay BP, and four phase-normalized
update configurations per network. The signed tensors fail CMI's entrywise
nonnegativity condition.
Boundary MPS reached roundoff at $\chi=8$ for signed $D=2$ and at
$\chi=27$ for signed $D=3$ on this width. The signed $D=3$ median relative
errors were 42.4% at $\chi=8$, 3.34% at $\chi=16$, and 0.116% at
$\chi=24$.

## 10×10 check at D=3

For one positive random grid and the embedded Ising model, the exact
column sweep took 29–35 ms. The perpendicular sweep agreed. A higher-quality
direct path took 4.25 s to find and 5.8–5.9 ms to apply, and its result
agreed with both sweeps. The Ising transfer value agreed to 8.84e-14
relative. Width-four CMI took about 9.3 ms and gave 9.09e-7 error for the
positive random case and 1.49% for Ising. Boundary MPS at $\chi=4$ took about
33 ms and gave 2.25e-6 and 1.45e-6, respectively.

Temporary reproduction scripts, timing logs, and raw values are in
`/tmp/pepsy-flat-square-20261218/`. The prepared rectangle experiment is
in `preplanned.py`. The public API measurements are in `bench.py`.
