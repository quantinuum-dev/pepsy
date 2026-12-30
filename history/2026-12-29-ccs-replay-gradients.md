# 2026-12-29 — Fixed gates under Torch transforms

This follow-up commit on `develop` reviews [CCS replay](../docs/api/optimizers/ccs.md)
from `3835b9bc`. Separate DMT observable changes remain outside this commit.

Fixed gates can lack accessible storage inside a Torch transform. Both
exact-batch classifiers tried exporting them to NumPy. The shared guard
now keeps those gates in dense fusion. The [CCS](../tests/test_ccs_gradients.py)
and [MPS](../tests/test_mps_exact_batch.py) regressions failed on the
baseline and now match analytic values and first derivatives under
`torch.func.jvp` and `torch.func.grad`.

An isolated export passed 480 focused tests including Torch CPU and CUDA,
188 base CCS tests, 116 smoke tests and 83 API, layout and import checks.
Ruff passed. The full repository suite was not run. Rescoring the 100
[saved predictions](../docs/development/notes/2026-12-29-coherent-cores.md#disorder-ensembles)
reproduced all five diagnostic files. The mean MPS errors still require
the reference archive.
