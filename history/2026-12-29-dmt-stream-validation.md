# 29 December 2026 — Gate stream validation

Reviewed `develop` from the published commit `3a091be0`. Prepared this
follow-up for the requested commit and push in an isolated checkout.
The separate scalar-observable and coherent-core edits remain outside
this change. Production runs and their inputs were left alone.

- [Stream tests](../tests/test_dmt_gate_stream.py) reproduced boolean
  positions resolving to qubit 0 or 1 and single-precision overflow during
  compilation. Rejected replacements preserve the previous queue. Repeated
  identity cores share a finiteness check within one application.
- The [connected-region regression](../tests/test_dmt_connected_regions.py)
  failed on the baseline because the default interval path reuses the
  workspace plan directly. Both truncations now check plan identity for
  interval updates and cache hits for explicit SWAP routing. All four
  cases check protected marginals against dense evolution.
- The [compiler note](../docs/development/notes/2026-12-29-pauli-dense-gates.md#queue-validation)
  records the independent CPU reconstruction check for both precisions.
- The broad CPU selection passed 1,320 tests with four CUDA skips and one
  expected failure for unresolved float32 trace detection. Four initial
  failures covered the two cache assertions above and two subprocesses
  missing Torch or Loky. With the updated tests and the dependency paths
  inherited by subprocesses, all 121 focused tests passed, including
  those cases. The API and layout selection passed 58 tests and the smoke
  profile passed 116. Ruff, relative links and whitespace checks passed.
  The full extended suite and GPU execution remain unverified.
