# 29 December 2026 — Symbolic gate review

Baseline `1a0d3e20` on `develop` was already on the remote. Prepared
the follow-up for the requested commit and push in an isolated checkout.
The independent scalar-observable and coherent-core work stays outside
this change. No production jobs or snapshots changed.

- [Shared stream parsing](../src/pepsy/optimizers/mps/_streams.py) accepts a
  single bundled descriptor and one-element site tuples. Two named events
  still form a sequence. The `rot` constructor keeps native array angles
  connected to their gradient graph.
- [Replay regressions](../tests/test_dmt_gate_stream.py) reproduced the
  detached Torch angles and descriptor parsing failure on the baseline.
  See the [numerical checks](../docs/development/notes/2026-12-29-pauli-dense-gates.md#symbolic-rotation-gradients)
  for dense references and traced derivatives. A separate four-site check
  confirmed both pictures and four transfer channels for fixed generic ZZ.
- The CPU replay, control and layout selection passed 350 tests with
  three CUDA skips. The second environment passed 75 overlapping stream
  and compiler tests. The smoke profile passed 116 tests and the API
  and package selection passed 58. Ruff, whitespace and relative links
  passed. The full extended suite and GPU paths remain unverified.
