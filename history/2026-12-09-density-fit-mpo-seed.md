# 2026-12-09 — DensityFit FIT seed options for MPO steps

- Scope — Expose zip-up and SRC guess strategies before the configured FIT sweeps.
- Branch and baseline — `develop` at `b27f9de`, with existing DensityFit edits.
- Commit status — working-tree edits.

**Adopt** `fit_init_strategy="guess-zipup"` or `"guess-src"` for the
two-site FIT initializer, using `fit_sweeps` for its sweep count and
`fit_init_seed` for the SRC sketch. A supplied QR-factorized MPS can serve
as the global target while the layered MPO action supplies local RDMs.
[DensityFit API](../docs/api/fitting/local.md#fit-initialization-for-an-mpo-step)

Quimb 1.15.0 generates SRC noise on NumPy. NumPy inputs run SRC and the
initial FIT sweeps before the JAX handoff. Device inputs use Pepsy's existing
direct-guess compatibility fallback where backend-native SRC noise is
unavailable. See the [CuPy backend audit](../docs/development/notes/2026-12-09-density-fit-cupy.md)
and [Quimb SRC documentation](https://quimb.readthedocs.io/en/latest/tensor/tensor-1d-compress.html).

The QR-reference regressions check both compressor choices, five two-site
FIT sweeps, JAX dispatch, and agreement with the dense losses. Layered
density MPO probes passed on NumPy and CuPy for both choices, with the
expected direct-guess warning for CuPy SRC. All 47 CPU target tests and six
CUDA regression cases passed. Ruff and Git whitespace checks passed.
