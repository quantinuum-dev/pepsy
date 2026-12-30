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

The original adaptive hybrid and long-time two-dimensional methods
remain future work.
