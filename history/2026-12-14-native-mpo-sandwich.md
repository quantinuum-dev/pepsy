# 2026-12-14 — Native MPO sandwiches for DMT

Worked on Pepsy `develop` at `79ca040` with the existing dense gate
convention and DMT edits. The changes are in the working tree.

- `DmtOptimizer` and `MpoOptimizer` now use Quimb's native lazy
  sandwich for a complete evolution MPO. The exact target retains the
  density MPO's physical labels. `MpoOptimizer` then contracts the sites
  and runs protected compression. The fit contracts its layered target.
- The [MPO guide](../docs/api/optimizers/mpo.md#exact-mpo-sandwich-followed-by-dmt)
  shows how to build the forward MPO on a native identity and how to use
  either the lazy sandwich or explicit upper and lower operations. An
  explicit adjoint combines array conjugation with a physical-index
  transpose. The lower lazy method directly right-multiplies that adjoint.
- Both ordinary MPO canonicalization and protected DMT initialize Pepsy's
  existing capability-gated CuPy namespace shim for raw CuPy arrays.
  Autoray 0.8.4 otherwise fails before the split when CuPy's device
  object is used as a cache key. The shim retains the original device and
  leaves the decomposition on CuPy. [Compatibility record](../docs/development/notes/autoray_2026_09.md).

## Validation

- Quimb 1.15.0 with Autoray 0.8.4 passed 49 focused CPU cases for the two
  directional full-MPO targets, independent upper and lower dense gates,
  and native replay with NumPy, Torch, and JAX. Four additional density
  fit cases and the seven Ising example tests passed.
- Quimb 1.16.0 with Autoray 0.11.0 passed 53 focused cases, including the
  native two-site auto-swap and graded Symmray replay.
- CuPy 14.1.1 on CUDA passed the existing relaxed-compression check and
  two cached/reversed replay regressions. Direct, SVD, DMRG, and DMT
  matched the same independent dense CUDA result. Both full-MPO
  optimizers matched dense products on CuPy, including the reverse
  `DmtOptimizer` action. Result cores retained the native arrays and
  device.
- A separate Torch CPU check executed the documented forward construction,
  explicit adjoint layers and lazy sandwich against one dense product.
- Ruff and `git diff --check` passed.

[Quimb's upper and lower operator API](https://quimb.readthedocs.io/en/latest/autoapi/quimb/tensor/tnag/core/index.html#quimb.tensor.tnag.core.TensorNetworkGenOperator.gate_lower_with_op_lazy)
