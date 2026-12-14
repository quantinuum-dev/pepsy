# 2026-12-14 — Protected SVD and optimized DMT efficiency

Reviewed Pepsy `develop` at `34565e8` with the working-tree DMT edits. The review uses Quimb `1.16.0`, Autoray `0.11.0`, and NumPy `2.5.5` on one CPU BLAS thread. Timings are medians of three repetitions after warm-up, with alternating order. Diagnostic contractions are outside the timing.

## Comparison with White et al.

[Section III and Appendix B](https://arxiv.org/pdf/1707.01506) protect the trace and the two cut-extended reduced density operators. These contain every contiguous three-site region. The paper subtracts the disconnected density contribution, truncates the free connected block by SVD, and adds the disconnected contribution back. Pepsy's strict density `protected-svd` path implements this construction. For left and right protected ranks $p,q$, it uses a conservative free-rank budget of $\chi-p-q$. The paper's generic qubit case has $p=q=4$.

Pepsy's `optimized` path retains the feasible paper candidate and tries a generalized Schur completion, with guarded alternating updates when enabled. This can share rank across the protected blocks. A resolved completion with zero cutoff solves the fixed-border problem at a single cut. The sweep and later circuit gates have their own evolving targets. Explicit lattice regions and cover selection extend the paper's chain protection.

## Gate-stream timing

The input is the positive product mixture from [the benchmark fixture](../examples/mpo_dmt_benchmark.py), with eight sites, input bond 40, and `chi=16`. The 14 gates are $\exp[-0.31i(ZZ+0.3XI+0.2IY)]$ on even and odd chain bonds twice. Both methods protect default chain triples. Final errors use the same independently evolved dense state. Per-gate errors use each run's own exact post-gate target.

| Update | Truncation | Cutoff | ALS limit | Time (ms) | Relative final HS error | Largest final triple error |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| canonical | protected-svd | auto | 0 | 71.6 | 0.15115 | 0.0035523 |
| canonical | optimized | auto | 0 | 86.3 | 0.12095 | 0.0022415 |
| canonical | optimized | auto | 8 | 110.8 | 0.12095 | 0.0022415 |
| canonical | optimized | 0 | 8 | 74.4 | 0.12095 | 0.0022415 |
| full | protected-svd | auto | 0 | 262.3 | 0.15573 | 0.0036509 |

Per-gate triple errors were below $6\times10^{-15}$. Canonical replay used one full sweep and thirteen local splits. The full route used fourteen full sweeps. Auto cutoff with ALS enabled attempted fifteen sweeps with no accepted ALS improvement. The resolved zero-cutoff route used zero ALS sweeps. These are measurements for this circuit and cap.

## Plaquette compression and storage

The same fixture with 36 sites, input bond 136 and `chi=96` protected the 25 open 6×6 plaquettes in snake order. With zero cutoff and `min_cover`, the results below matched every selected plaquette to within $1.2\times10^{-14}$. Real Pauli storage represents the same trace-one mixture as the complex ket/bra MPO. Conversion and independent validation are outside timing.

| Method | Complex MPO (s) | Real Pauli (s) | Relative HS error |
| --- | ---: | ---: | ---: |
| protected-svd | 1.044 | 0.498 | 0.76592 |
| optimized, ALS limit 0 | 1.463 | 0.709 | 0.52870 |

The original split with `smallest` took 1.068 s at error 0.77317 in the separate method comparison. Switching to `min_cover` took 1.011 s at error 0.76592 while keeping the same plaquettes. At zero cutoff, the optimized 0, 2, and 8 sweep limits gave the same error and zero ALS sweeps. Of 35 bonds, 29 used Schur and six used the exact fitting path. In the optimized profile, native SVD and QR together accounted for about 51% of instrumented runtime. The two storage timings are for standalone compression.

With automatic cutoff on the same plaquettes, the optimized sweep limits 0, 2, and 8 took 1.471, 2.055, and 2.041 s respectively, with relative HS errors equal to 0.52870 at the displayed precision. Both nonzero limits attempted 31 ALS sweeps. This comparison supports starting with Schur completion and enabling ALS where a matched error test shows a gain.

## Temporary kernel experiment

A process-local prototype reused the projected protected bases in the paper candidate and cached fixed target projections across candidate checks. It retained the computed tolerances and acceptance guards. At automatic cutoff and a two-sweep limit, median time fell from 2.055 to 1.958 s. At zero cutoff with no ALS, it fell from 1.448 to 1.377 s. The final core arrays were identical in both matched cases. The focused DMT refinement and ordinary MPO tests returned 44 passes and 14 skips with the prototype. The experiment used a temporary driver in a separate process.

## Replay default follow-up

`MpoOptimizer.run(mode="dmt")` now defaults to `dmt_max_refinement_sweeps=0` on `develop`. Optimized replay compares its feasible SVD and Schur candidates. A positive override enables ALS. Manual compression can prime the default replay cache by passing `max_refinement_sweeps=0` with matching verification settings. The regression covers the omitted budget, an explicit budget of two, and cache priming with matching settings.

The MPO replay, DMT refinement, compression, optimizer, and alignment suites returned 323 passes and 40 skips. Ruff and `git diff --check` passed.
