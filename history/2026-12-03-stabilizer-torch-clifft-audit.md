# 2026-12-03 — Torch CPU comparison with Clifft

- Scope was validation of StabilizerMpsSimulator and StabilizerTreeSimulator
  for cultivation. The audit used the existing working tree on `develop`
  at `1e7e3d1`, including the measurement-branch replay changes.
- Torch used CPU complex128 with one thread. Each saved coefficient tensor
  was checked for dtype, device, and backend. Both simulators used their
  usual compression defaults unless a different mode is named below.

## Comparison

Clifft 0.14.0 supplied exact joint record probabilities. Its sampled records
identified the query set, and the exact weights covered unit probability in
each circuit. Hidden reset outcomes were marginalized. Appending a final
Pauli-product measurement gave each conditional expectation. The reference
queries used separate subprocesses and the same annotated gate stream.

| Circuit | Visible records | MPS maximum errors in probability and expectation | Tree maximum errors in probability and expectation |
| --- | ---: | --- | --- |
| 8-qubit long-range non-Clifford circuit with feedback and an entangled reset | 8 | `3.608e-16`, `2.109e-15` | `1.665e-16`, `2.665e-15` |
| 37-qubit real-T color-code cultivation and clean `3→5` growth | 16 | `4.857e-16`, `5.329e-15` | `4.857e-17`, `7.327e-15` |
| Same growth with a fixed X and a 0.17-radian ZZ overrotation inside cultivation | 64 | `zipup` mode: `4.337e-16`, `2.887e-15` | `1.041e-17`, `2.776e-15` |

## Environment and failure

- Autoray 0.8.4 in the development environment returned the same cached
  explicit namespace for NumPy and Torch. A two-tensor contraction reproduced
  a NumPy conversion of Torch inputs. The old environment also required
  explicit Torch stop-gradient registration. Autoray 0.11.0, loaded from an
  isolated wheel install, resolved both behaviors. The regular environment
  retains its installed dependencies.
- With Autoray 0.11.0, 23 existing tests selected for Torch simulation,
  gradients, and trajectory probabilities passed. The isolated simulations
  used Quimb 1.15.0 and Torch 2.14.1+cu126.
- For the faulted circuit the MPS measurement-localizing CNOT at growth
  measurement index 445 drove the direct compressor into an SVD with
  nonfinite input. Instrumentation traced the first nonfinite output to
  `torch.linalg.qr` on a finite complex128 `4×4` matrix. Its largest entry
  had magnitude `0.5` and the smallest nonzero entry was `5.79e-218`.
  NumPy and SciPy both factored the captured matrix and reconstructed it.
  Retrying a single failed QR with SciPy did not resolve the full circuit.
  The existing MPS `zipup` mode and the default tree mode finished all 64
  branches and matched Clifft.
