# 2026-12-23 — PatchContract corrections

The four issues from the patch contraction review were fixed on `develop`
at baseline `f0ab27a0`. These fixes are included in the local
[SU patch commit](2026-12-23-su-patch-boundaries.md). Existing DMT
and VMC work was preserved.

- [Complex CMI](../src/pepsy/boundary/_complex_cmi.py) scales each shared
  slice for the Gram contraction and restores weights for adaptive covers.
- [Scalar BP](../src/pepsy/bp/cluster.py) preserves signed counts when
  pruning trees and retains full regions without confirmed convergence.
  This also applies to frozen gauges and re-expansion.
- [Reduced pair preparation](../src/pepsy/bp/reduced_update.py) invokes
  the existing backend guard before Quimb splits.

The [patch tests](../tests/test_patch_contract.py) cover tiny amplitudes,
weighted selection, fixed boundaries and signed intersections. The
[reduced update tests](../tests/test_bp_cluster_patches.py) include a
fresh Torch process. All 607 focused tests passed with Torch CUDA, JAX CPU
and Symmray enabled. Ruff and `git diff --check` passed.
See the [validation record](../docs/development/notes/2026-12-23-patch-contraction-fixes.md)
for backend versions, numerical checks and the baseline density-fit failure.
The full suite remains incomplete. No dependencies were changed.
