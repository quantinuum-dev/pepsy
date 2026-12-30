# Blocked fermionic MPS

Use `blocked_fermion_mps` to group contiguous sites of a fermionic product
MPS before replay. A gate inside one block acts on a single physical leg.
A gate between blocks can grow entanglement and trigger a bond truncation.
The function returns a regular [MpsOptimizer](mps.md) ready for `run()`.

## Replay a Hubbard circuit

This example uses the spinful
[Fermion](../tensors/symmetric.md#unified-native-fermion-helper) interface,
the `U1U1` symmetry, and the same gates as the full coherent region.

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
