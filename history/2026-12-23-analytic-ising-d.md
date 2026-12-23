# 2026-12-23 — VMC API review

Branch `develop`, baseline `e85234f3`. This follow-up is scoped to the
[VMC API](../docs/api/vmc.md#recommended-public-workflow), tests and
documentation. The preceding [preflight commit](2026-12-23-analytic-ising-c.md)
was pushed. The 10 × 10 preset, paused trajectory and unrelated optimizer
work are untouched.

The three backends now share one setup call. Analytical fitting accepts
retained batches and preserves validation chains. Named readouts share
flip ratios and reserve `energy` for the Hamiltonian. See the
[module map](../docs/development/modules/vmc.md#analytical-spin-backend)
for operator compilation and parallel row ownership. The fit passes stage
settings by keyword. The contraction and solver formulas are unchanged.

Checked 323 root exports and 138 VMC exports in the development environment.
The optional JAX reconstruction helper in `pepsy.backends` resolved in the
JAX environment. The public API, layout and import checks passed 83 tests.
The fixed-input analytical and preflight selection passed 35 tests. VMC
API and symmetric tensor checks passed 242 with 32 skips. Ruff, links,
whitespace and two guide examples with injected samples passed. No full
suite, MPI, CUDA or trajectory run. The parallel tests checked partition
ordering with synthetic ownership and an empty rank.
