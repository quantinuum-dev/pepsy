# Patch contraction checks on 2026-12-23

[Complex CMI](../../api/boundary/sweeps.md#complex-cmi-boundaries) now
rescales each tensor at fixed shared indices before forming the Gram matrix.
These positive factors preserve the Schmidt vectors. Adaptive scores restore
the relative squared norms in log space. Projection uses the original network.

For [scalar BP](../../api/boundary/sweeps.md#scalar-bp-region-contractions),
replacing a leaf by its outgoing message requires a fixed point. A skipped
or unconverged solve keeps the full regions, including during re-expansion.
After normalization a pruned tree contributes its signed count to a sum.

## Dependency checks

Both environments use Python 3.12. The dense environment has NumPy 2.5.2,
Quimb 1.15.0, Cotengra 0.8.5.dev2+g6d7f7578b, Autoray 0.8.4, Torch
2.14.1+cu126 and JAX 0.11.2. The native symmetry environment has NumPy
2.5.5, Quimb 1.16.0, Cotengra 0.8.4, Autoray 0.11.0 and Symmray 0.5.0.

- **Adopt** the existing Quimb tensor split and D1BP normalization APIs.
  Checked `Tensor.split`, `TensorNetwork.contract`, `ContractionTree.contract`
  and the BP signatures in both environments. The [Quimb changelog](https://quimb.readthedocs.io/en/latest/changelog.html)
  and local normalization code informed the checks on the BP scale.
- **Compatibility shim** — reuse the existing capability check during
  reduced bond preparation. In Autoray 0.8.4 the NumPy and Torch string
  requests returned the same namespace object. In 0.11.0 they returned
  distinct objects. The [fresh-process test](../../../tests/test_bp_cluster_patches.py)
  primes NumPy before a Torch QR with gradients. See the
  [Autoray source](https://github.com/jcmgray/autoray).
- **Defer** optimizer and symmetry changes. The existing
  [Cotengra API](https://cotengra.readthedocs.io/en/latest/) and
  [changelog](https://cotengra.readthedocs.io/en/latest/changelog.html),
  [Symmray arrays](https://symmray.readthedocs.io/en/latest/abelian_arrays.html)
  and [source](https://github.com/jcmgray/symmray) were reviewed.

## Numerical evidence

- In the [rank-one regression](../../../tests/test_patch_contract.py),
  the two slices contribute one each. NumPy and Torch CUDA returned 2 in
  single and batched calls with amplitudes of magnitude $10^{-25}$ in
  complex64 and $10^{-200}$ in complex128. The complex64 CPU tests also
  passed on Torch and JAX.
- A separate NumPy batch of 24 examples with two factors sharing different
  subsets of the frontier agreed with explicit SVD cover selection to
  $4.4\times10^{-15}$ maximum error relative to the larger of one and the
  reference magnitude.
- The pruned three-site sum returned 22. The four-site full region returned
  114 with uniform, one-step, frozen and unconverged messages. Two overlapping
  triangles retained their negative singleton count and agreed with the
  unpruned sum to within $2\times10^{-14}$.
- All three isolated Torch CUDA patch-gate tests passed. The CPU
  fresh-process check passed with both Autoray versions.

## Suite results and limits

All **607 tests passed** across the patch, frontier, sliding PNE, BP and
backend suites with Torch CUDA and JAX CPU enabled. A process-local import
path supplied the native symmetry environment's Quimb, Cotengra, Autoray
and Symmray packages to the dense environment. The selection was
`tests/test_patch_contract.py tests/test_patch_frontier.py tests/test_frontier_optimizer.py tests/test_sliding_pne.py tests/test_bp_*.py tests/test_backends.py`.
Ruff and `git diff --check` passed.

The dense environment exposes an incomplete Symmray namespace. All 50
failures in `test_bp_symmray.py` also occurred on a clean export of
`f0ab27a0`. The native symmetry environment passed that module.
No installed packages were changed.

The full suite in the native symmetry environment stopped after 416 passes
and 329 skips at `test_density_fit_default_contraction_planner_uses_parallel_disk_cache`.
The same assertion failed on `f0ab27a0`. The expected call omits
`optlib="cmaes"`, which the planner supplies.
