# Native backend light cones on 2D graphs

Circuit and Ising light cones now evaluate NumPy, Torch and JAX states using
the existing Pepsy backend converters. The
[API guide](../../api/fitting/local.md#independent-local-rdms-and-global-mps-reference)
owns usage; the [2D example](../../../examples/density_fit_2d_targets.py)
accepts all three backends.

## Implemented contract

For a patch $A$ and its backward unitary cone $\mathcal C_A$,

$$
{\color{purple}\rho_A}=
\frac{\operatorname{Tr}_{\bar A}
\bigl({\color{blue}U_{\mathcal C_A}}|\psi\rangle\langle\psi|
U_{\mathcal C_A}^\dagger\bigr)}{\langle\psi|\psi\rangle}.
$$

The support is the physical gate graph, not adjacency along the MPS chain.
Thus 2D vertical bonds and periodic row seams participate in the cone.
The Ising specialization additionally cancels exterior-exterior gates of
the commuting middle layer. The state remains an open-boundary MPS (or a
density MPO for the Ising evaluator), independently of physical periodicity.

- Fixed gates are validated and snapshotted on the host during compilation.
  NumPy, Torch and JAX gate inputs are accepted. Evaluation does not download
  state tensors or RDM matrices to NumPy.
- Shared preparation lives in `pepsy.backends.convert` and reuses
  `infer_backend_converter_from_sample`. Constants follow the state backend,
  working dtype and device, with matching complex promotion when needed.
- Norms and traces remain backend scalars in the computation graph. One
  combined validity flag is checked per call; traced JAX execution uses one
  scalar callback. State derivatives are retained in Torch/JAX and JAX JIT.
- Cotengra expressions cache layouts and shapes, not state-dependent values
  or traced arrays. The same compiled plan can switch array backends and
  refresh its numerical input.

## Compatibility and audit

Rechecked installed versions: Quimb 1.15.0, Autoray 0.8.4, Cotengra 0.8.4,
JAX 0.8.2 and Torch 2.9.1. Inspected the existing converter signatures and
Cotengra's array-expression interface. The official upstream audit in the
[parent implementation note](2026-12-09-independent-mps-targets.md#upstream-audit)
remains applicable to this unchanged environment.

- **Adopt:** the existing NumPy/Torch/JAX converter factories and
  state-derived `MpsOptimizer.to_backend`, backend-native contractions,
  and native state autodiff.
- **Compatibility shim:** legacy Autoray does not supply the scalar
  `stop_gradient` operation needed by replay in a fresh process. Backend
  configuration registers `torch.detach` or `jax.lax.stop_gradient` only
  when its dispatch entry is missing. Public converters, state-derived
  conversion and reference building share this initialization and the
  existing capability-gated namespace isolation. Existing custom dispatch
  and linalg policies are not replaced.
- **Defer:** native Symmray/fermionic light cones and general local dimensions.
  CPU checks and logical-device placement do not establish GPU coverage.

## Validation scope

The backend matrix compares dense-reference RDMs on a 2x3 graph with both
horizontal periodic seams, vertical bonds, and reordered nonconsecutive
patches. Complex128 comparisons use absolute tolerance $5\times10^{-12}$;
complex64 comparisons use $3\times10^{-5}$. Both general unitary and
commuting Ising circuits are checked, including density-MPO Ising inputs.

Additional checks cover numerical refresh/path reuse, no device-array host
downloads during evaluation, state metadata and data ownership, switching
backends on one plan, input-state derivatives against finite differences,
JAX JIT, and fitting with independent targets/references. A separate run
uses two logical JAX CPU devices to verify nondefault-device placement.
Fresh-process converter and optimizer workflows guard against registration
order masking failures. Final counts and full-suite limits are in the
[session handoff](../../../history/2026-12-09-independent-mps-targets.md).
