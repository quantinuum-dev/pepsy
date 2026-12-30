# CCS reproduction and reliability, 2026-12-30

Started on `develop` at `7b452989`. An unrelated Pauli PEPO change
advanced the branch to `2612f4d1` during validation. Keep parallel
MPO and DMT work separate. This entry accompanies the Hubbard changes.

- Replayed [Appendix C and compression](../docs/development/notes/2026-12-30-hubbard-bath.md)
  and [vacancy and square dynamics](../docs/development/notes/2026-12-30-hubbard-dynamics.md).
  Figure 6 differs from Figure 7 for nominally equal parameters.
  Device comparisons use PDF coordinates and color intervals. Direct
  Willow archive access returned HTTP 403.
- The [convergence sweep](../docs/development/notes/2026-12-30-hubbard-reliability.md)
  calibrated `check_cutoff` against exact sectors. No tested approximation
  reached the target on 16 sites at $Jt=6$. [Covariance diagnostics](../docs/development/notes/2026-12-30-covariance-origin.md)
  separate signed overlap and diagonal contributions. Both error bounds
  are one-sided. Spin rounding remains opt-in. Its INT12 results improve
  on gate rounding here but differ from Figure 13(b).
- Isolated CCS, MPS fermion, gate-cache, symmetry layout, API and package
  tests passed with 968 tests on CPU and CUDA. The CPU environment alone
  passed 651 with 317 optional skips. Ruff passed for source, tests and
  CCS examples. These were targeted suites.

The first Hubbard changes were pushed as `1b4232ad`. A follow-up
[Schmidt analysis](../examples/ccs_hubbard_schmidt.py) measures the
one-cut state fidelity limit for the same circuit. At $Jt=6$ the
central rank needed for 99% retained weight was 14,071 for $U/J=-2$
and 575 for $U/J=8$. This is independent of the MPS time evolution.
The original adaptive hybrid and long-time two-dimensional methods
remain future work.

The spectrum update was pushed as `f2dca43f`. The
[annealing comparison](../docs/development/notes/2026-12-30-ccs-ensembles.md)
used the supplied extracted King data. Scored 100 OC-CCS predictions
and 80 controls, 70 ordinary rank-128 MPS predictions and a separate
20-seed balanced diamond run. Balanced placement improved 19 of 20
diamond results. The authors' exact cylinder and diamond orders were
unavailable. Reference arrays and generated data stay outside Git.
The final isolated selection passed 971 tests with CPU and CUDA,
including the three additional Schmidt checks. Ruff and local link
checks passed.
