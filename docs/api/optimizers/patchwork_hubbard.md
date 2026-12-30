# Fermi–Hubbard with Patchwork Propagation

[Patchwork Propagation](https://arxiv.org/pdf/2612.06180#page=3) supports
spinful fermions. Its [Julia implementation](https://github.com/MSRudolph/PatchworkPropagation.jl/blob/76e7478b0185927100c1669420b7f8a27ffb67b3/README.md#fermions)
evolves Dirac moments directly. `PatchworkDiracSum` represents states
conserving each spin population. `PatchworkMajoranaSum` supports even
Majorana strings in either picture without separate number conservation.
These external Julia types use their own moment storage. Pepsy uses
[Symmray fermionic tensors](../tensors/symmetric.md#unified-native-fermion-helper).

## Run the four-site check

The [Julia example](../../../examples/patchwork_hubbard.jl) compares connected
Dirac patches of two, three and four sites with an independent 256-amplitude
occupation-basis calculation. Run from the Pepsy root with Julia 1.11 or newer.

```sh
pwp=$(mktemp -d)
git clone https://github.com/MSRudolph/PatchworkPropagation.jl.git "$pwp"
git -C "$pwp" checkout 76e7478b0185927100c1669420b7f8a27ffb67b3
julia --project="$pwp" -e 'using Pkg; Pkg.instantiate()'
julia --project="$pwp" examples/patchwork_hubbard.jl "$pwp" /tmp/patchwork_hubbard.csv
```

Number the square in row-major order starting at 1. Prepare
$(↑,↓,0,↑)$, then repeat four steps of $\Delta t=0.15$.
Each step applies both spin hops together on bonds $(1,2),(3,4),(1,3),(2,4)$
in order, then applies the onsite interactions. The hopping amplitudes
$(1,1,1,-1)$ give $\pi$ flux and $U=8$.

$$
H = {\color{blue}-\sum_{(i,j),\sigma}t_{ij}
(c^\dagger_{i\sigma}c_{j\sigma}+c^\dagger_{j\sigma}c_{i\sigma})}
+ {\color{purple}U\sum_i n_{i↑} n_{i↓}}.
$$

The CSV gives both occupations and double occupancy at each step and site.
The exact reference includes the Jordan–Wigner sign of every hop, including
the vertical bonds. The script checks both spin totals at every patch size
and requires the four-site maximum absolute error to stay below $10^{-11}$.
This checks the specified gate sequence. The larger lattices and evolution
in [the CCS comparison](https://arxiv.org/pdf/2612.29058#page=7) require
separate benchmarks.

## Replay the same circuit with Pepsy

With Symmray installed, compare the CSV to [packed MPS replay](mps.md#packed-symmray-exact-replay).
Pepsy site labels start at zero. Occupation pairs use the physical order
$(n_↑,n_↓)$, while Symmray stores native `U1U1` charges in reverse order.

```python
import csv
import numpy as np
from pepsy.optimizers import MpsOptimizer
from pepsy.tensors import Fermion, measure_obs, ps_to_mps

model = Fermion(spinful=True, symmetry="U1U1", dtype="complex128")
initial = [(1, 0), (0, 1), (0, 0), (1, 0)]
state = ps_to_mps(4, fermion=model, occupations=initial)
bonds = [(0, 1), (2, 3), (0, 2), (1, 3)]
step = [(model.hopping_gate(0.15, t=t), edge)
        for edge, t in zip(bonds, (1, 1, 1, -1))]
step.extend((model.interaction_gate(0.15, U=8), (i,)) for i in range(4))
optimizer = MpsOptimizer(state, step, chi=1, mode="exact-batch-charge")
with open("/tmp/patchwork_hubbard.csv", newline="") as stream:
    rows = [r for r in csv.DictReader(stream) if r["ell"] == "4"]
assert len(rows) == 20
for t in range(1, 5):
    packed = optimizer.run(progbar=False)
    for row in rows[4*t:4*t + 4]:
        i = int(row["site"]) - 1
        local = packed.to_tensor_network((packed.site_ind(i),))
        actual = [measure_obs(local, model.observable(name), (i,),
                              ind_id="k{}", contraction_opt="greedy")
                  for name in ("number_up", "number_down", "doublon")]
        exact = [float(row[key]) for key in ("exact_up", "exact_down", "exact_double")]
        np.testing.assert_allclose(actual, exact, rtol=0, atol=1e-11)
```
