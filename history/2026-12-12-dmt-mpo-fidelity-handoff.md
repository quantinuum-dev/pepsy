# 2026-12-12 — DMRG-SRC handoff for MPO evolution

Branch `develop` started at `80cd5ac` with the stateful DMT handoff already
in the working tree. The changes are in the working tree.

MPO steps on a pure MPS use the same cumulative fidelity as gate replay.
The trial uses `MpsOptimizer(mode="dmrg")` with `guess-src` and three
one-site sweeps at `chi`. The switch occurs at a product of 0.9995 or below.
The RDM fit retries the step from the incoming state. An optional
`reference_max_bond` caps the global MPS reference during that fit.
[MPO steps](../docs/api/optimizers/dmt.md#mpo-steps-and-explicit-targets).

The single-precision overlap for a regression case rounded fidelity
0.99950002 below 0.9995. A double-precision contraction near the floor
resolves the decision. Added regressions cover the two sides of that floor,
cumulative MPO handoff, deferred reference construction, and continued
RDM fitting when a gate stream follows the rejected MPO step.

The focused stateful and MPO selection passed 42 tests. Public API and
package layout passed 57 tests. Skill validation, Ruff, and the Git
whitespace check passed.
