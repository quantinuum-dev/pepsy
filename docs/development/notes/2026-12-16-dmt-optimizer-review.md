# 2026-12-16 — DMT optimizer review

Patched exact MPS batches previously reported identical contraction costs for
`rdm_loss="auto"` and `"dense"` on a six-site test circuit. The fit used closed
replicas in the first case and light cones in the second. The planner now
uses the fit's loss-selection policy and estimates closed replica purities and
cross terms before any exterior contractions run. Its schedule cache keys
include the selected patch-loss representation.

The estimate uses full uncontracted replicas. The actual fit contracts and
reuses exterior environments. Hard-bound residuals and optimizer work have
separate costs.

## Upstream checks

The CPU numerical environment uses Quimb 1.15.0, Cotengra
0.8.5.dev2+g6d7f7578b, and Autoray 0.8.4. The editable package environment
uses Quimb 1.16.0, Cotengra 0.8.4, Autoray 0.11.0, and Symmray 0.5.0.
Both expose `TensorNetwork.contraction_tree(optimize=..., output_inds=...)`,
`ContractionTree.total_flops()`, and `ContractionTree.peak_size()`.
The patch planner uses the library's layered norm and contraction-tree APIs
with Pepsy's existing replica index wiring. This adopts existing capabilities
for dense networks.

[Quimb releases](https://quimb.readthedocs.io/en/latest/changelog.html) ·
[Cotengra documentation](https://cotengra.readthedocs.io/en/latest/) ·
[Cotengra releases](https://cotengra.readthedocs.io/en/latest/changelog.html) ·
[Autoray](https://github.com/jcmgray/autoray) ·
[Symmray arrays](https://symmray.readthedocs.io/en/latest/abelian_arrays.html) ·
[Symmray](https://github.com/jcmgray/symmray)
