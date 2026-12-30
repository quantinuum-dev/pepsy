# Blocked fermionic MPS

Use `FermionicMpsSimulator` for a spinful Hubbard quench, or
[`blocked_fermion_mps`](#replay-a-hubbard-circuit) for a custom gate stream.
Both group adjacent sites into disjoint blocks. Each block keeps its full
Fock space. The virtual bonds of one open MPS carry entanglement between
blocks and act as finite quantum baths.

## Evolve a Hubbard product state

```python
from pepsy.optimizers import FermionicMpsSimulator

sim = FermionicMpsSimulator(
    [(0, 1), (1, 0), (0, 1), (0, 0), (0, 1), (1, 0)],
    blocks=((0, 1), (2, 3), (4, 5)), chi=16, symmetry="U1U1",
    t=1, U=-2, formula="mirrored",
)
rows = sim.run_trajectory(0.2, steps=6, read_steps=[0, 3, 6])
print(rows[6].double_occupancy, rows[6].diagnostics())
print(rows[6].info["bond_sizes"], rows[6].info["charge"])
```

Use at least two physical sites. The input, ordered circuit, optional
`mapper` and result axes follow [fermionic coherent cores](fermionic_ccs.md).
Block positions count from zero in the resolved site order. `run(dt, steps=...)`
returns the final result. Each call starts from the supplied Fock state.
`sim.optimizer.p` holds the grouped state at the last requested readout
after a successful run. `sim.hubbard_gates(dt, steps=...)` exports the
original physical gates.

Each readout uses the same normalized state for every mode pair,

$$
\langle n_p n_q\rangle =
\frac{\langle {\color{blue}\psi_\chi}|{\color{purple}n_p n_q}
|{\color{blue}\psi_\chi}\rangle}
{\langle\psi_\chi|\psi_\chi\rangle}.
$$

The code contracts right environments once and advances one left
environment per earlier mode. This avoids a full Fock vector and a fresh
chain contraction per pair. The output still takes quadratic space.
The method is a blocked MPS approximation. The overlapping region and
fixed-parent estimators use separate sector calculations.

- **Symmetry** defaults to `U1U1`, which protects both spin populations.
  `U1` protects total particle number, `Z2Z2` both spin parities and `Z2`
  total parity. The code checks the native charge at every readout.
  Two-component `info["charge"]` uses Symmray order (down, up).
  Physical occupations use (up, down). This solver uses NumPy complex128.
  `backend_info()` reports the local array backend before a run and
  the actual grouped MPS backend after a successful run.
- **Compression** occurs in graded SVD splits at block boundaries,
  including swaps for distant hops. Internal gates act on one MPS site.
  `cutoff` defaults to zero and uses relative discarded squared weight
  (`rsum2`). Symmray can keep a tied multiplet beyond the target `chi`.
  Inspect `bond_sizes` at each read and `peak_step_bond` across completed
  steps. Intermediate gate and workspace sizes can be larger.
- **Diagnostics** include `norm_squared` and `compression_survival`.
  The latter multiplies local retained weights and can be `None` before
  compression. Measure observable errors against a reference separately.
  See the [16-site and larger comparisons](../../development/notes/2026-12-30-fermionic-mps.md).

```bash
python -m examples.ccs_hubbard --case chain16 --block-size 2 --chi 16 --cutoff 1e-14 --output pairs.npz
```

The archive includes the execution backend, charge, norm, bond dimensions
and compression survival for checking a comparison. A missing survival
estimate is stored as `NaN`.

For a ground state from `SymDMRG2`, restore native grading with
`dmrg.fermionic_state(fermion=model)` before applying physical gates with
[`MpsOptimizer`](mps.md). The [dimer test](../../../tests/test_ccs_fermionic_mps.py)
checks this separate entangled-state workflow.

## Replay a Hubbard circuit

This example uses the spinful
[Fermion](../tensors/symmetric.md#unified-native-fermion-helper) interface,
the `U1U1` symmetry, and the same gates as the full coherent region.
`blocked_fermion_mps` returns a regular [MpsOptimizer](mps.md) ready for `run()`.

```python
import numpy as np
from pepsy.optimizers import (
    FermionicCoreSimulator, blocked_fermion_mps, blocked_fermion_operator,
)
from pepsy.tensors import Fermion, measure_obs, ps_to_mps

initial = [(1, 0), (0, 1), (0, 0), (1, 0)]
model = Fermion(spinful=True, symmetry="U1U1", dtype="complex128")
state = ps_to_mps(4, fermion=model, occupations=initial)
circuit = FermionicCoreSimulator(initial, core_size=4, t=1.0, U=8.0)
gates = circuit.hubbard_gates(0.15, steps=2, fermion=model)
blocks = ((0, 1), (2, 3))
optimizer = blocked_fermion_mps(state, gates, blocks, chi=16)
out = optimizer.run(cutoff=0, progbar=False)

op, where = blocked_fermion_operator(model.observable("doublon"), 1, blocks)
value = measure_obs(out, op, where, contraction_opt="greedy")
exact = circuit.run(0.15, steps=2).double_occupancy[1]
np.testing.assert_allclose(value, exact, atol=1e-12, rtol=0)
```

## Grouping and readout

- Supply an open product MPS with a common physical charge map and native
  Symmray fermionic gates. List every original site once in increasing
  order. Singleton and unequal blocks are allowed.
- The stream accepts charge-neutral one- and two-site operators, including
  reversed and nonadjacent hops. Symmray handles fermionic signs during
  fusion and replay. Use the same symmetry for state, gates and observables.
  Spinless sites support `U1` and `Z2`. Spinful sites also support
  `U1U1` and `Z2Z2`.
- `blocked_fermion_operator` takes **original** site labels. It supplies
  identities on spectator sites inside the touched blocks and returns a
  pair of the lifted operator and **block** labels. Use that pair for
  `measure_obs` or subsequent calls to `optimizer.set_gates`.
- In `mode="svd"`, the default, `chi` and the run's `cutoff` control the
  inter-block approximation. To validate small systems, use `mode="exact"`.
  The packed exact modes require opening the measured legs with
  [to_tensor_network](mps.md#packed-symmray-exact-replay).

## Size limit

A spinful block of $k$ sites has basis dimension $4^k$. Construction checks
the full matrix size of each block embedding and lifted operator separately.
For local dimension $d$ and the set $B$ of touched blocks, the bound is

$$
{\color{blue}d^{2\sum_{b\in B}|b|}}
\le {\color{purple}\texttt{max\_elements}}.
$$

The default $2^{20}$ permits a hop between two spinful pairs ($4^8=65,536$
entries) and rejects a hop between two spinful triples. Actual storage uses
charge blocks. The limit excludes total stream storage and replay workspace.
The [Ising block simulator](blocked_mps.md) has a separate spin basis and
compression policy.
