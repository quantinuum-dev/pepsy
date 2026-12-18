# 2026-12-18 — Fermionic PEPS alignment with Symmray

- Branch and baseline — `develop` at `75d4b83`.
- Changes are in the working tree.

## Corrections

The existing [charge and density correction](2026-12-18-native-fermion-charge-and-density.md)
uses native Symmray charge order and the graded phase on two-site diagonal
gates. PEPS product preparation now sets the selected Fock vector within
each charge block and produces unit norm. This distinguishes the spin
states that share a U(1) or Z₂ sector.

Simple update fills structural zero blocks in flat gates before fusion.
Flat fermionic fixed-size splits retain flat arrays at `cutoff=0`. A reduced
charge axis or a numerical cutoff selects native sparse storage for the
working tensors, gates, and gauges. Both layouts support
`strip_exponent=True`. [Gate API](../docs/api/operators/gates.md#gauge-scale-extraction).

D2BP uses charge-map padding only on sparse messages. Flat messages retain
their uniform native blocks, and warm-start validation checks their index
sizes and duality. Plain and relay patch contraction use the same
layout-aware residual. [Patch API](../docs/api/boundary/sweeps.md#native-fermionic-networks).

## Validation

- The related suite passed 509 tests with 33 optional skips on Symmray
  0.5.0, Quimb 1.16.0, Autoray 0.11.0, and Cotengra 0.8.4. The final
  focused check passed 12 cases. Ruff and `git diff --check` passed.
- The full suite stopped at the density-fit planner cache assertion after
  416 passes and 328 skips. The same assertion failed on the unmodified
  baseline because the optimizer call includes `optlib="cmaes"`.
- Spinful product occupations, unit norm, and charge labels were checked
  for U(1), U(1)×U(1), Z₂ and Z₂×Z₂. The two-site density gate matched the
  graded operator exponential in real and imaginary time for these
  symmetries. The density parameter gradient matched the analytic result
  under Torch and JAX.
- The stock 3×3 flux quench matched the previous graded-gate workaround
  at all five measured times. Its fidelity against independent exact
  diagonalization was 0.999142 at time 0.64.
- A 16-step Z₂ pairing quench started from a flat bond-one product state.
  Simple update converted it to native sparse storage, and the exact
  patch norm agreed with direct contraction within 1.2e-15 relative error.
  On a fully populated flat state, fixed-size flat and cutoff-based
  sparse updates agreed in the tested small norm comparison.
- Cold and warm relay kept flat native messages. Relay converged on the
  4×4 square and 3×3×2 cube with residuals of 7.1e-12 and 3.4e-12.

The real-time checks and raw measurements are in
`/tmp/pepsy-peps-symmray-alignment-20261218/`.
