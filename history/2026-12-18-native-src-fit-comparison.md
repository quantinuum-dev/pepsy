# 2026-12-18 — Native SRCMPS initialization versus direct and two-site FIT

- Scope: compare native `dmrg` with explicit `guess-src`, `direct`, and
  `dmrg2` with explicit `guess-src` under the same bond cap.
- Branch and baseline: `develop`, `75d4b83`, with the working-tree native
  fermion and SRCMPS fixes.
- Commit status: validation only.

The NumPy complex128 benchmark used the independent six-site Jordan–Wigner
extended Hubbard fixture. It has three up and two down fermions,
spin-dependent hopping, Peierls phases, reversed and non-neighbor bonds,
site-dependent Hubbard and chemical-potential terms, density interactions,
and a staggered spin field. Real time used four Strang steps of 0.09.
Imaginary time used five steps of 0.058. Every method used output and
target cutoffs of zero and the variational methods used four sweeps per
gate. Each normalized state was compared to the same ordered gate product.

The trace confirmed that the actual native SRCMPS guess enters the FIT
solver and that the active sketch bonds respect `chi`. At real-time
`chi=8`, one-site FIT preserved every one of the 208 charge-resolved
bond-rank maps across its active windows. Two-site FIT introduced at least
one sector in 64 bond updates.

## U(1)×U(1) real-time fidelity

| `chi` | `direct` | `dmrg` + SRCMPS | `dmrg2` + SRCMPS |
| ---: | ---: | ---: | ---: |
| 4 | 0.682088 | 0.760318 | 0.854041 |
| 8 | 0.909693 | 0.843303 | 0.931982 |
| 16 | 0.986957 | 0.979216 | 0.995313 |
| 32 | 0.999999978 | 0.999511665 | 0.999999992 |
| 64 | 1.000000000 | 1.000000000 | 1.000000000 |

At `chi=8`, one-site SRCMPS/FIT spread the middle bond across seven
physical prefix-charge sectors. Its rank allocation alone limits
fidelity to 0.863303 even for the best possible approximation at that cut.
This bound sums the weights of the leading reference Schmidt values
within each retained charge sector, up to the measured ranks. Only 0.36%
of the exact probability at that cut belonged to completely omitted
sectors. The larger error came from retaining too few directions within
the occupied sectors. With a direct-compressed initializer, the same
one-site FIT gave fidelity 0.946010. For SRCMPS seeds 0, 1, 7, and 23,
one-site fidelity at this cap ranged from 0.840059 to 0.856086 and
two-site fidelity ranged from 0.930422 to 0.931982.

At `chi=32`, all occupied middle-bond sectors survived one-site FIT.
The allocation across those sectors still limits fidelity to 0.9996453,
compared with 0.999999992 for the best unrestricted rank-32 approximation
at the same bond. At `chi=64`, all three methods agreed with the
Jordan–Wigner amplitudes within \(3.5\times10^{-14}\) across the tested
symmetries and time directions.

At imaginary-time `chi=8`, fidelity was 0.962802 for direct, 0.868458
for one-site FIT, and 0.950858 for two-site FIT. The corresponding
represented norms were 0.500198, 0.457215, and 0.499729 against 0.525145.

The total U(1) symmetry uses a 792-state fixed-particle-number reference
space for the comparison. At real-time `chi=4`, one-site SRCMPS/FIT put
1.12% of the probability outside the initial spin-population sector and
two-site SRCMPS/FIT put 0.275% outside it. The total particle number
remained five. U(1)×U(1) retained both spin populations.

The focused native pytest run passed 20 tests and skipped 16 optional
backends. The Torch CPU SRCMPS selection passed 16 tests. The tests
explicitly guard the native initializer against SVD and densification.
Scripts and per-case measurements are in
`/tmp/pepsy-native-src-fit-audit-20261218/`.
