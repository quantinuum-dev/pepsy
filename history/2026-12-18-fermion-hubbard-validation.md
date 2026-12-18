# 2026-12-18 — Native Fermi–Hubbard replay and patch validation

- Scope: native fermionic `MpsOptimizer` replay, targeted pytest, and
  coordinated native PatchContract and D2BP validation.
- Branch and baseline: `develop`, `75d4b83`.
- Commit status: working-tree changes.

Fixed native SRCMPS charge allocation at bonds that exceed `chi`. The
charge weights come from graded left and right norm environments of the
exact target window. The sketch reserves a connected path through occupied
sectors, then distributes the remaining dimensions in order of sector
weight. The projectors still use graded QR. See the
[MPS API](../docs/api/optimizers/mps.md).

The periodic 3×4 spinful U(1)×U(1) regression at `chi=16` previously
reduced the represented norm to \(5.65\times10^{-9}\). The corrected
one-site DMRG replay finished with norm 0.9999854 and fidelity 0.9999750
against the native direct-compression reference. All nine `dmrg`,
`dmrg2` and `dmrg3` cases on that lattice passed across U(1), U(1)×U(1)
and Z₂.

A six-site extended Hubbard model used three up and two down fermions,
spin-dependent hopping, complex Peierls phases, reversed and long bonds,
site-dependent \(U\), spin-dependent chemical potentials, \(V\), and a
staggered spin field. The independent 300-state Jordan–Wigner reference
evaluated both the ordered Strang gates and continuous evolution.

- At `chi=64`, real-time exact, exact-batch, direct, swap, perm, DMRG,
  DMRG2, DMRG3 and mix had maximum phase-aligned vector error
  \(7.0\times10^{-14}\) versus the Strang product. Measured density,
  doublons, spin currents and energy agreed to within \(6\times10^{-14}\).
- Halving the real-time step from 0.09 to 0.045 lowered the continuous
  infidelity from \(1.53\times10^{-5}\) to \(9.50\times10^{-7}\).
- Imaginary-time replay at time 0.29 reproduced the reference norm
  0.52514464769277 and the normalized amplitudes within
  \(5.2\times10^{-14}\), including compressed use of `normalize_every`.
- At `chi=8`, the tested compressed modes gave fidelities from 0.8433
  to 0.9527. The corrected default one-site DMRG norm was 0.9916 compared
  with 0.0575 before the fix. Lazy permutation maintained the eight-bond
  cap during replay and expanded to 36 on exact logical reordering.
- A separate two-site \(\chi=1\) probe retained the dominant spin-resolved
  occupation for both edge orientations in U(1), U(1)×U(1), Z₂ and
  Z₂×Z₂. The six-site Z₂×Z₂ real-time exact, direct and DMRG2 checks
  matched the ordered product to \(5.7\times10^{-14}\) in vector norm.

The spinless Z₂ pairing and Majorana operators now use the same graded
monomial order as their gates. Reversing the odd factors in the pairing
adjoint restores the Hermitian generator used by `Fermion.hamiltonian`.
The existing qMERA test now checks Hermiticity after graded fusion and
compares the native gates to exponentiation of the public operators.
A seven-site periodic spinless pairing probe used complex pairing, reversed
and non-neighbor bonds and an independent 64-state Jordan–Wigner reference.
Exact, direct, and DMRG2 replay matched the second- and fourth-order
products within \(2.4\times10^{-13}\) in vector norm. Native pairing
expectations matched within \(1.1\times10^{-14}\). The basis conversion
accounts for reversing occupied mode order across different particle-number
sectors. All four two-site Majorana component pairs and both edge
orientations matched independent Jordan–Wigner operators and real-time
gates on every local Fock state within \(2.8\times10^{-17}\).

The full native fermion, Jordan–Wigner, gate-cache and symmetric-state
selection passed 440 tests, with 51 optional skips, including the slow
MPS cases. The Torch CPU selection
passed 36 with one skip. The default smoke suite passed 114. The qMERA,
symmetry, and public API selection passed 346 with 41 skips, and the
optional JAX pairing backend case passed. The broad
MPS/MPO optimizer selection passed 271 tests with 24 skips and one dense
sub-MPO option-forwarding assertion that also failed on clean `75d4b83`.
The repository-wide first-failure run stopped at the existing
`test_density_fit_default_contraction_planner_uses_parallel_disk_cache`
after 416 passes and 328 skips.
Ruff and `git diff --check` passed.

The tested MPS constructor and replay use native sparse Symmray arrays.
A manually flattened spinful Z₂ MPS hit backend signature validation on
the array-valued `blocks` property. Bypassing that check in a scratch
probe reached Symmray reshaping failures during graded contraction or
canonicalization. The supported sparse MPS and the separately validated
flat PEPS workflows ran with Symmray 0.5.0.

The [PatchContract review](2026-12-18-patch-contract-review.md) records
the disconnected-network fix, the native PEPS D2BP quench, and dense
CPU batching measurements. MPS scripts and logs are in
`/tmp/pepsy-mps-fermion-validation-20261218/`.
