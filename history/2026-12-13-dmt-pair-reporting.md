# 2026-12-13 — Computational-basis DMT and pair reporting

- Scope covered direct computational-basis transfers in `pepsy_examples/DMT/dmt.py`,
  combined gate conjugation, and the cost and accuracy of DMT error reports.
- Baselines were Pepsy `develop` at `33b2965` and Pepsy Examples `main` at
  `a0dfe1e`. Changes are in the working trees.
- The two-site regional readout reuses normalized open contractions. The
  example builds RX and ZZ transfers directly in matrix units and fixes the
  input/output index layout in its independent statevector overlap.
- The focused CPU package selection passed 85 tests. All three example
  tests passed. The CuPy QR test failed identically on the published package
  baseline. A whole three-site conjugation followed by one DMT sweep also
  matched its dense reference.

[Timing and validation](../docs/development/notes/2026-12-13-dmt-pair-reporting.md)
