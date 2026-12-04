# 2026-12-03 — Stabilizer compression on Torch CPU

The [initial Clifft audit](../../../history/2026-12-03-stabilizer-torch-clifft-audit.md)
identified a failure of the default MPS direct compressor on a 37-qubit,
473-event circuit with real-T color-code cultivation and distance 3 to 5
growth. The circuit includes a fixed X fault and a ZZ overrotation of
0.17 radians. Clifft 0.14.0 supplies joint measurement-record probabilities
and conditional Pauli expectations.

## Compatibility and numerical fixes

- Finite complex128 matrices rescaled by a power of two yielded finite native
  Torch QR and SVD factors in the captured failures. The first QR failure
  occurred during a direct measurement-localizing CNOT. A second QR failure
  and the SVD failure occurred during a direct warm start for DMRG2 measurement
  updates. The second QR input contains a minimum subnormal entry. Pepsy
  retries the native factorization when it returns nonfinite factors for a
  finite complex CPU input in a forward-only computation. Pepsy undoes the
  scale on R or the singular values, preserving truncation and fitting.
- Quimb's generic QR phase could return infinity for subnormal complex Torch
  pivots. The compatibility path rescales those pivots before computing the
  unit phase, and selects this implementation if the upstream phase fails a
  runtime probe.
- Quimb 1.15.0 lacks backend-native SRC warm starts. The stabilizer MPS now
  uses the same direct warm-start fallback as the ordinary MPS optimizer.
  The FIT diagnostics record the effective guess and the requested strategy.

The checks used Quimb 1.15.0, Clifft 0.14.0, and Torch 2.14.1+cu126 on CPU
with coefficient dtype complex128. The workstation environment contains
Autoray 0.8.4. Pepsy declares Autoray 0.9 or newer, so validation used
Autoray 0.11.0 from an isolated install.

## Exact comparisons

The 8-qubit stress circuit exercises nonlocal non-Clifford gates, an entangled
reset, and feed-forward. It has 8 visible records and 16 pure branches. The
DMRG comparisons used a finite bond cap of 16. The 37-qubit cultivation
circuit has 64 records. Every retained coefficient tensor was checked for
Torch CPU complex128 storage.

| Circuit | Simulator and mode | Max probability error | Max conditional Pauli error |
| --- | --- | ---: | ---: |
| 37-qubit cultivation | MPS default `direct` | 3.053e-16 | 6.217e-15 |
| 37-qubit cultivation | MPS `dmrg2` with automatic SRC fallback | 4.510e-17 | 7.772e-16 |
| 37-qubit cultivation | MPS `dmrg2` with explicit `guess-zipup` | 4.163e-17 | 1.443e-15 |
| 37-qubit cultivation | Tree `dmrg2` | 4.163e-17 | 3.220e-15 |
| 8-qubit stress | MPS `direct` | 3.608e-16 | 2.109e-15 |
| 8-qubit stress | MPS `zipup` | 2.220e-16 | 3.997e-15 |
| 8-qubit stress | MPS `dm` | 2.498e-16 | 1.610e-15 |
| 8-qubit stress | MPS `dmrg` | 1.249e-16 | 8.882e-16 |
| 8-qubit stress | MPS `dmrg1` | 1.388e-16 | 1.332e-15 |
| 8-qubit stress | MPS `dmrg2` | 1.110e-16 | 1.665e-15 |
| 8-qubit stress | MPS `dmrg3` | 1.388e-16 | 8.882e-16 |
| 8-qubit stress | Tree `dmrg` | 1.665e-16 | 1.443e-15 |
| 8-qubit stress | Tree `dmrg2` | 1.110e-16 | 1.138e-15 |
| 8-qubit stress | Tree `dmrg3` | 1.388e-16 | 1.901e-15 |

Three captured matrix regressions check the QR and SVD reconstructions through
Quimb. The phase test covers Torch complex64 and complex128. Four FIT
regressions force the legacy SRC capability and check the effective warm
start, bond cap, tensor placement, and state fidelity against direct. The
Torch vectorization tests exercise native QR and SVD through `torch.vmap`.

Three NumPy parity tests fail with the installed Quimb build in both the
patched code and an isolated baseline. The SRC test forwards an unsupported
seed through to Cotengra, and the two zip-up oversampling tests require the
`cutoff_mode_oversample` option from a newer Quimb build. With those three
baseline failures excluded, the targeted stabilizer, backend, QR, trajectory,
and API suites passed 952 tests with two skips. Ruff and the Git whitespace
check passed.
