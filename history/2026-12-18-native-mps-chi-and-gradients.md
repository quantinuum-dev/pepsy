# 2026-12-18 — Native fermion MPS replay, bond dimension, and gradients

- Scope of review is native forward replay and end-to-end observable gradients.
- Branch and baseline are `develop` and `75d4b83`.
- This working-tree entry records the review.

Reviewed Pepsy `MpsOptimizer` against independent Jordan–Wigner evolution
with the same ordered Strang gates. The CPU fixtures used complex128, five
steps of 0.14, and nonzero Peierls phases. The open 2×3 Hubbard circuit used
spin-dependent hopping and a checkerboard spin product state. The periodic
eight-site spinless circuit used a checkerboard occupation and a nearest-neighbor
density interaction.

`batch-exact` resolves to `exact-batch`. Both invoke graded exact replay for
native Symmray arrays. Changing `chi` from 1 to 64 gave identical answers
on these fixtures. Their full-Fock vectors agreed with the independent
reference within $1.7\times10^{-15}$ after phase alignment.

| Model and output cutoff | Mode | `chi` | Normalized vector error |
| --- | --- | ---: | ---: |
| 2×3 Hubbard U(1)×U(1), $10^{-13}$ | `direct` | 32 | 0.245 |
| 2×3 Hubbard U(1)×U(1), $10^{-13}$ | `dmrg2` | 32 | 0.210 |
| 2×3 Hubbard U(1)×U(1), $10^{-18}$ | `direct` | 64 | $1.03\times10^{-9}$ |
| 2×3 Hubbard U(1)×U(1), $10^{-18}$ | `dmrg2` | 64 | $9.86\times10^{-10}$ |
| Eight-site spinless U(1), $10^{-18}$ | `direct` | 16 | $5.75\times10^{-13}$ |
| Eight-site spinless U(1), $10^{-18}$ | `dmrg2` | 16 | $9.78\times10^{-10}$ |

At cutoff $10^{-13}$ and `chi=32`, the Hubbard infidelities were 0.0589 for
direct and 0.0436 for DMRG2. At `chi=64` they dropped to
$5.02\times10^{-13}$ for direct and $1.60\times10^{-13}$ for DMRG2.
The high-rank U(1) Hubbard run at cutoff $10^{-18}$ gave the same vector
errors as the U(1)×U(1) run.
For a separate Gaugy SU(2) Hubbard ansatz, `mps_trotter_step` selected the
native U(1)×U(1) Pepsy reference. At `chi=64` and cutoff $10^{-18}$,
the four-step `batch-exact` vector equalled `exact`; the direct and DMRG2
vector errors relative to that exact replay were $7.10\times10^{-10}$ and
$2.03\times10^{-14}$, respectively.

## Observable gradients

On a four-site Hubbard and a five-site spinless circuit, differentiated a
normalized sum of number and bond-current observables with respect to step
time and hopping scale. The Jordan–Wigner oracle propagated both tangents
along with the state through the ordered matrix exponentials.

- Torch `batch-exact` at `chi=1` agreed with the independent gradients within
  $5.35\times10^{-11}$ for Hubbard and $8.9\times10^{-16}$ for spinless.
- Torch `direct` at `chi=16` with
  `TorchLinalgConfig(mode="complex", stabilized=True)` and cutoff $10^{-18}$
  agreed within the same tolerances. The native complex SVD raised a
  singular-vector phase error on the spinless circuit even at high rank.
  At `chi=2` the stabilized spinless gradient matched finite differences of
  its own compressed trajectory within $3.0\times10^{-10}$ and differed from
  the exact derivative by 0.267.
- Torch `dmrg2` at every tested `chi` failed on deep copies of non-leaf
  tensors. The default native SRC initializer copies the live target.
  `fit_init_strategy="guess-direct"` reaches a working-state copy.
  `fit_init_strategy="direct"` with `fit_mpo_guess=False` reaches a rollback
  copy. Stabilized SVD leaves these failures in place. Numerical
  differentiation of the NumPy DMRG2 replay at `chi=16` and cutoff
  $10^{-13}$ agreed with the independent derivative within $1.5\times10^{-9}$
  for Hubbard and $1.6\times10^{-9}$ for spinless.
- With JAX, live hopping in the full `strang_gate_stream` reaches a NumPy
  assignment in Symmray's Hamiltonian metadata construction under eager
  autodiff. A gate-only stream avoids that step and reaches Pepsy's
  traced-device signature check. Outer JIT reaches Symmray's
  data-dependent sparse block test. All three modes hit these checkpoints.

The native checks use Pepsy replay. Gaugy's `MPSEngine` capability report
rejects native fermionic factors, and its constructor currently raises an
attribute error when handed the native ansatz. Gaugy's
`mps_trotter_step` path uses Pepsy directly.

The numerical probes ran as standalone programs in
`/tmp/pepsy-native-mps-replay-review.GGgxl1`. The focused exact-batch and
native MPS regression selection passed 84 existing cases.

## Follow-up at exactly zero cutoff

| Model and bond cap | Direct vector error | DMRG2 vector error |
| --- | ---: | ---: |
| 2×3 Hubbard U(1)×U(1), `chi=64` | $4.02\times10^{-14}$ | $2.13\times10^{-14}$ |
| Eight-site spinless U(1), `chi=16` | $1.92\times10^{-14}$ | $2.95\times10^{-14}$ |

At `cutoff=0`, the four-site Torch Hubbard test gave the independent
gradient to $5.35\times10^{-11}$ with `batch-exact` or stabilized `direct`.
Native `dmrg2` with constant Torch inputs gave the same observable value.
With live Torch inputs, it raised during the copy of the native SRC target,
before backward. The implicit option at zero cutoff reached the dense Torch
requirement. The existing dense Torch `dmrg2` implicit-gradient regression
passed. Gaugy's separate global JAX direct regression for a Pauli circuit
at zero cutoff also passed.

On a three-site spinless CPU JAX fixture the default eager `dmrg2` guess
reported that native SRC supports NumPy and Torch. Setting
`fit_init_strategy="direct"` and `fit_mpo_guess=False` gave the exact eager
forward value. For eager autodiff, `fit_rtol="auto"` attempted to transfer the
traced FIT norm to NumPy. Setting `fit_rtol=None` fixed the sweep count and
gave −0.0482552510906 for the gradient of the fixed-block phase, matching the
independent reference. Both direct and DMRG2, with gates prebuilt before JIT, failed
in Symmray's conversion of the number of retained singular values to a
Python integer. Pepsy's native auto-swap path converts zero cutoff into an
absolute cutoff at the smallest positive real number in the block dtype.
This prunes exact structural zeros and retains the data-dependent sparse
rank selection. The bond cap still applies.

The public live gate factory under JIT also hits Symmray's traced zero-block
test. A controlled gate with prebuilt charge blocks and a live phase passed
JIT and gradient in `batch-exact` when measuring a raw observable. Eager
`direct` differentiated that same gate. Both gradients agreed with the
independent derivative of −0.04825525109 to $6.7\times10^{-13}$. The default
normalized observable uses a Python zero-norm branch, which failed even in
the frozen-gate exact JIT check. The raw and normalized observables
coincide for this unit-norm example.
