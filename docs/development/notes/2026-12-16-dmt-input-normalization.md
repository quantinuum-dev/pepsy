# 2026-12-16 — normalized DMT input states

`DmtOptimizer` now prepares unit-norm MPS and trace-one density MPO inputs
before building exact gate, compressed gate and evolution-MPO targets.
See the [owning API](../../api/optimizers/dmt.md#canonical-rdm-updates).

- The live state is an owned normalized copy; explicit `fit_step` inputs and
  replay/target working copies follow the same preparation policy.
- The legacy `DensityFit` preparation policy is unchanged. Evolution MPO and
  observable scales retain their existing meaning.
- No assumption that an arbitrary evolution MPO is unitary is introduced.
  Fixed-target normalization remains in readouts, and candidate normalization
  remains differentiable inside the loss.

## Numerical method

Rescale core components before contracting a directional trace vector (MPO)
or norm matrix (MPS). Rescale each updated environment and its current core
by the same positive factor, using its square root for the doubled MPS norm.
The terminal scalar fixes unit trace/norm. This preserves the normalized
physical state, ranks, tags, backend and device without QR/SVD or dense arrays.
External positive exponents cancel. Only the final scalar validation reads
back to the host; there is no per-core device synchronization.

Use real-component divisions to avoid a complex reciprocal overflow for
subnormal NumPy/Torch inputs. Devices that flush subnormal arithmetic to zero
reject unresolved inputs rather than returning an invalid normalized state.
The JAX/XLA CPU check explicitly probes that backend limit.

## Audit and validation

**Adopt:** existing `_working_arrays` precision/device conversion and native
Autoray contractions. Reuse the unchanged installed-library audit in the
[patching note](2026-12-16-dmt-patching.md#upstream-audit). No dependency or
compatibility shim changes are needed.

Checks cover caller preservation, extreme scales and canceling core gauges,
raw unitary target trace/norm, nonunitary normalized output, both state
representations, and NumPy/Torch/JAX. Broader regression results are recorded
in the [handoff](../../../history/2026-12-16-dmt-input-normalization.md).
The final normalization/replay/patching selection passed 140 tests, including
40 new cases; four physical-scale variational MPO regressions also passed.
