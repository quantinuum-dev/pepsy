# 2026-12-18 — Native fermion charge and density replay

- Scope: verify native spinful U1U1 MPS replay against U1 and independent Jordan–Wigner evolution, including relative phases, spin currents, and reversed and nonneighbor bonds.
- Branch and baseline: `develop`, `75d4b83`.
- Commit status: working-tree changes. The pre-existing boundary and BP changes were left in place.

`Fermion.local_fock_state` now translates a physical `(n_up, n_down)`
occupation into the existing Symmray charge order `(n_down, n_up)`. The
fermion-aware state constructors use this translation when they derive
charges. Explicit `site_charge` overrides and native operator charges use
the Symmray order. `Fermion.total_charge` keeps its native-charge sum by
default and accepts physical pairs with `spin_occupations=True`.
[Public basis and charge conventions](../docs/api/tensors/symmetric.md)

The two-site density gate now applies the grouped-leg phase for two odd
output legs. A zero-time density gate previously multiplied every odd–odd
occupation by −1. That altered the relative phase of the periodic spinless
Strang trajectory even when its occupation probabilities agreed.

The NumPy standalone oracle built independent sparse Jordan–Wigner
matrices. For a four-site Hubbard trajectory with unequal hopping by spin,
complex Peierls phases and reversed/nonneighbor bonds, exact native U1U1
replay agreed with the oracle up to global phase within `1.2e-15` in vector
norm. Across direct, swap, DMRG and DMRG2, the maximum spin-current and
density errors were `7.2e-9` and `5.0e-10` at cutoff `1e-13`. A separate
eight-site periodic spinless comparison against the matched Strang product
gave `2.91e-9` current error in direct and swap, and `4.2e-16` in exact
replay. The earlier spinless trajectory's dt `0.05` probe reads
`−0.24115135807134533`, agreeing with the saved exact Strang value
`−0.24115136`.

The standalone metadata check covered physical up/down preparation, native
site and total charges, raw overrides, and both orientations of a zero- and
nonzero-time density gate. The following scripts ran with the local Pepsy
source and the `py312-pepsy` environment:

```text
/tmp/pepsy-u1u1-audit.4l4OgY/verify_physical.py
/tmp/pepsy-u1u1-audit.4l4OgY/check_conventions.py
```

The non-slow symmetric-tensor and native fermionic MPS modules passed 208
and 172 cases respectively. The tree and fermionic boundary selection passed
15 cases. Existing constructor and parity assertions now use native charge
labels for raw blocks and physical occupations for preparation. The density
sign and its gradient also matched the analytic result in Torch CPU and eager
JAX CPU. An outer JAX JIT still encounters Symmray's data-dependent zero-block
check during sparse gate construction on clean `75d4b83`. Ruff and whitespace
checks passed.
