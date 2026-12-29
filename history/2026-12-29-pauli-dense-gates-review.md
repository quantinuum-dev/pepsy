# 29 December 2026 — Review of dense Pauli DMT gates

Reviewed the [uncommitted compiler](2026-12-29-pauli-dense-gates.md)
on `develop` at `0920f093`. All edits remain unstaged and uncommitted.
The separate scalar-observable work and production queues are unchanged.

- The adjacent driver rejects nonfinite transfers before clearing the
  previous report or moving the center. The standalone exception type
  remains unchanged. A zero gate keeps its zero derivative connected.
- Automatic compilation warns for trainable product gates. The
  [numerical review](../docs/development/notes/2026-12-29-pauli-dense-gates.md#independent-review-on-29-december)
  covers 1,600 random operators, 20 full-rank Torch gradients, CUDA
  evolution, lossy protected compression and canonicalization. Fixed
  compilation retains the entangling derivative at zero angle. Singular
  state QR can still invalidate the end-to-end gradient.
- The final eight-module CPU selection passed 422 tests, including the
  [32 compiler tests](../tests/test_pauli_dmt_dense_gates.py). This run
  excluded 33 JAX cases. The Quimb 1.16 environment passed 58 public
  API and layout tests and 29 compiler and cutoff checks. Four Torch
  tests skipped there and passed in the shared environment.
  Ruff, relative links and whitespace checks passed. No full repository
  suite or production trajectory replay.
