# 2026-12-22 — Dense PEPS tVMC boundary compression

On `develop` at `1ec19c52`, the requested Pepsy integration, VMC skill
and documentation updates are in the working tree. Nothing was staged,
committed or published. Existing MPO DMT changes remain separate.

## Implementation

The [NetKet factory](../src/pepsy/vmc/netket.py) now routes an explicit
[`dm-jacobi` option](../docs/api/vmc.md#configuration-dependent-density-matrix-compression)
to the [projected boundary kernel](../src/pepsy/vmc/_jacobi_boundary.py).
This keeps existing defaults and separates the dense derivative from the
global SVD registry. The updated [skill](../.github/skills/pepsy-vmc/SKILL.md)
and catalog use the existing VMC bundle entry. The upload paths are unchanged.

## Validation

- The [98-spin benchmark](../docs/development/notes/2026-12-22-netket-jacobi-boundary.md)
  ran twice on an RTX A5000. A separate NumPy check verified the recorded
  stage energies, parameter updates, identical draws and final parameters.
  The local replay archive and outputs are under
  `pepsy_examples/DMT/store/netket_tvmc_98_20261222/adaptive/`.
- All eight focused tests passed with the GPU environment's JAX stack on CPU,
  including a native NetKet sampled midpoint using a truncated 6×6 PEPS.
  The native integration test exposed a sample-axis mismatch in the join.
  Contracting the first column to initialize the scan fixed it.
- The wider selection covered the Jacobi and Quimb boundary suites and
  four sampled TDVP tests. With Quimb 1.15.0 and Autoray 0.8.4, 26 passed
  and 15 existing compression tests failed. All 15 failures reproduced on
  the unchanged revision. With a process-local overlay of Quimb 1.16.0,
  Autoray 0.11.0, Cotengra 0.8.4 and Symmray 0.5.0, all 41 passed.
- All 57 public API and layout tests passed using the installed Pepsy
  environment. The GPU environment only sees the local checkout on
  `PYTHONPATH`, which an isolated interpreter ignores.
- Ruff, diff whitespace, skill metadata, catalog and new Markdown links
  were checked. The entire repository test suite was not run.

## Limits

The GPU experiment used a JAX version above the declared extra bound.
The specialized method requires an explicit GPU Jacobi selector, x64,
fixed rank and a supported layout. Accuracy at longer times and speed
on other devices remain open. Profiling connected amplitudes is the
highest-priority performance follow-up.
