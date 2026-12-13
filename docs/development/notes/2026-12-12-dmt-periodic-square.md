# Four-thread CPU DMT on a periodic 4×4 square

This check uses the spin-½ Heisenberg model and the initial spin perturbation
from Anand et al. Section SM1. The 4×4 test wraps both axes and uses a
second-order gate circuit with a timestep of 0.4. The perturbation starts
at $(0,0)$, with all other sites maximally mixed.
[Anand et al., supplemental Section SM1](https://arxiv.org/pdf/2610.40776#page=11)

The folded snake maps the 16 sites to an open-chain MPO. The calculation
visits all 32 physical edges, including eight wraparound bonds, and checks
all 96 connected triples. Every run uses double-precision, real Pauli
cores on Torch CPU, four Torch and BLAS threads, zero cutoff, and strict
protected constraints. The exact transfer MPO for each gate has identity
actions on intermediate sites. Recombining the transfer factors reproduced
the local Heisenberg superoperator to $1.4\times10^{-15}$ in Frobenius norm.

`truncation=None` resolves to `"optimized"` when the caller supplies a
region inventory, including the 2D helper. Default chain triples resolve
to `"paper"`. The 4×4 runs use the same gate order and compare each split
with its immediate input target in the canonical basis.

For every bond split the JSON report records the gate and bond, protected
ranks, method, retained rank, the largest triple RDM Frobenius change,
and the sum of squared RDM changes. The global split cost is
$2^{-16}\|O_{\rm after}-O_{\rm before}\|_F^2$. In a canonical Pauli train
this equals the squared difference of the two active bond tensors after
contracting their shared index. The relative cost divides by the squared
norm of the split target. For the trace-one state
$\rho=(I+O)/2^{16}$, the squared density-MPO error is another factor of
$2^{-16}$ smaller than the reported global cost. Aggregating these costs
compares the errors at the targets each method saw during the circuit.

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
    python examples/dmt_heisenberg_pbc.py --length 4 --chi 64 --threads 4 \
    --dt .4 --steps 1 --output /tmp/pepsy-pbc4-default64.json
```

The CLI also accepts `--truncation paper`, `--selection min_cover`,
`--selection rank_aware`, and `--sweeps 0` for direct comparisons.

The installed stack was Torch 2.14.1, Quimb 1.15.0, Autoray 0.8.4,
Cotengra 0.8.5.dev2+g6d7f7578b, Cotengrust 0.2.1, and Symmray
0.5.1.dev5+g2105c828f. The default dispatch and periodic geometry use
existing tensor factorization and backend APIs.

## Results at $t=0.4$

The optimized default at bond cap 64 completed all 63 gates and 239 bond
splits. Its peak triple RDM change was $2.41\times10^{-13}$ and the total
spin drift was $4.88\times10^{-15}$. At cap 48, `smallest`, `min_cover` and
`rank_aware` stopped at gate 20 on storage bond 7, which reported a
protected construction budget of 50. `min_cover` completed at cap 50.

| Truncation and region selection | Cap | Status | Peak RDM change | Peak global split cost | Sum of global split costs |
| --- | ---: | --- | ---: | ---: | ---: |
| Paper, smallest | 64 | 239 splits | $3.48\times10^{-15}$ | $3.26\times10^{-5}$ | $2.74\times10^{-4}$ |
| Optimized, smallest | 64 | 239 splits | $2.41\times10^{-13}$ | $1.89\times10^{-5}$ | $9.15\times10^{-5}$ |
| Optimized, min_cover | 64 | 239 splits | $9.16\times10^{-14}$ | $6.46\times10^{-6}$ | $7.62\times10^{-5}$ |
| Optimized, min_cover, zero alternating sweeps | 64 | 239 splits | $9.88\times10^{-15}$ | $3.26\times10^{-5}$ | $2.74\times10^{-4}$ |
| Optimized, min_cover | 50 | 239 splits | $4.25\times10^{-13}$ | $2.61\times10^{-5}$ | $2.47\times10^{-4}$ |

The first lossy split was gate 7, bond 5, in both runs. At this split the
cost was $8.87\times10^{-9}$ for paper and $1.98\times10^{-9}$ for optimized
with `smallest`. The final spin profiles for those two runs and the
optimized `min_cover` run with alternating sweeps had fourfold rotation
discrepancies of $1.82\times10^{-3}$ at the stated timestep. The cap-64
`min_cover` run with alternating sweeps had the lowest aggregate split
cost. Its SVD-only comparison was close to the paper cost.

The per-split CSV has 1,468 rows, including successful splits from the
three cap-48 runs. It also records the mean squared RDM error and the
global cost in density-MPO units.
