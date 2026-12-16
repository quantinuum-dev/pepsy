# 2026-12-16 — Accumulated DMT evolution scales

The pull confirmed `develop` at `ffd3eaa`. An eight-site nonunitary evolution
MPO with individually moderate core scales reproduced `complex64` overflow
and underflow for both MPS and density-MPO inputs. Compensating left and right
scales also failed when the contraction combined the large scales first.

The [scale check](../src/pepsy/optimizers/dmt/_normalization.py) now sums
absolute logarithms of the maximum entry moduli to flag risky intermediate
products. The calculation allows for four copies of the evolution MPO in
a density overlap. Real-component scaling keeps the complex-modulus
calculation finite. Positive rescaling preserves the normalized evolution.

The [regressions](../tests/test_dmt_input_normalization.py) compare the
outputs for large, small, and compensating scale products. They also check
that a chain of unit complex phases keeps its input scale.

The staged snapshot passed 173 optimizer, normalization, and patching tests,
30 related target and variational MPO tests, and 57 public API and package
layout checks. Torch and JAX CPU probes passed for compensating complex core
scales on both state representations. Ruff and whitespace checks passed.
