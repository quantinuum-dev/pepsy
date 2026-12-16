# 2026-12-16 — DmtOptimizer reference and evolution scales

The pull confirmed `develop` at `73f02ea`. The review reproduced both
underflow and overflow in `complex64` fits using MPS and density-MPO
references or a nonunitary evolution MPO with a very small or large core.

The fit now prepares state references before converting precision. Evolution
MPOs rescale risky core magnitudes on their native backend before conversion,
including the capped-reference path. Positive rescaling preserves their
normalized action. Observable MPOs keep their physical scale.

The [regression cases](../tests/test_dmt_input_normalization.py) compare
normalized outputs and observable losses for both representations, including
standalone references, direct evolution, and capped evolution references.

The staged snapshot passed 166 optimizer, normalization, and patching tests,
30 related target and variational MPO tests, and 57 public API and layout
checks. A Torch CPU probe covered `float32` evolution with `complex128`
fitting. Ruff and `git diff --cached --check` passed.
