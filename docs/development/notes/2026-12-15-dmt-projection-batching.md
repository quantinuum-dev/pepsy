# DMT projection batching

`MpoOptimizer.apply_mpo_sandwich` builds the local protection vectors on each
cut of a full sweep. The protected strings often share a physical projection
at the same site. Grouping those vectors into one matrix multiplication reduces
dispatch and parallel work for each projection. Each row retains its own scaled
normalization, and each sweep builds vectors from the current cores. The cache
holds only the physical string plan. See the [shared DMT kernel](../../../src/pepsy/operators/_pauli_dmt.py).

The benchmark used the saved period-2 checkpoint of the periodic 5×6 CPU run,
with $\chi=128$, 570 connected four-site regions, complex128, zero cutoff, zero
ALS sweeps, and the density norm guard. The 30 one-site rotations for period 3
prepared the same input for both test gates. Each test gate was applied
independently to that input. The table reports the median of two runs per
implementation with each pair pinned to the same cores.

| ZZ sites | Torch CPU threads | Split | Original wall time | Batched wall time | MPO Frobenius difference |
| --- | ---: | --- | ---: | ---: | ---: |
| `(0, 1)` | 4 | Optimized | 2.22 s | 1.04 s | $2.1\times10^{-15}$ |
| `(9, 19)` | 12 | Optimized | 5.93 s | 3.90 s | $5.2\times10^{-14}$ |
| `(9, 19)` | 12 | Protected SVD | 6.22 s | 3.94 s | $5.2\times10^{-14}$ |

The long optimized gate spent 2.61 s constructing protection vectors before
the change and 0.83 s afterward. The four collective moments agreed within
$2.1\times10^{-15}$ across implementations. These timings use isolated CPU
sets and cover individual gates. A complete trajectory with the change remains
unmeasured.

## Cut retries and interval replay

A follow-up shares the Schmidt decomposition, projected vectors, and bases
between attempts on the same cut. It also computes the final bond diagnostic
in the original basis once. With batching already enabled, the protected-SVD
gate at `(9, 19)` went from 4.16 s to 3.81 s at 12 threads. Optimized runs took
3.51–4.89 s before this change and 3.39–3.53 s afterward. Both modes agreed
with their earlier MPOs to $1.7\times10^{-15}$ in Frobenius norm.

At four threads, three successive short-span gates at `(0, 1)`, `(3, 4)`, and
`(1, 3)` took 2.82 s with full MPO sandwiches and 0.28 s with interval
transfers. The resulting MPOs differed by $7.6\times10^{-15}$ in Frobenius
norm. For the single `(9, 19)` gate, the corresponding timings were 4.63 s
and 4.19 s. The interval calls used the existing transfer API. The full
sandwich used its per-cut density norm guard. See the
[options for both operations](../../api/optimizers/mpo.md#exact-interval-transfer-maps).

The environment used Torch 2.14.1+cu126, Quimb 1.15.0, Autoray 0.8.4, Cotengra
0.8.5.dev2+g6d7f7578b, NumPy 2.5.2, and SciPy 1.17.1. The environment lacked a
usable Symmray installation. The change uses existing Autoray operations and
keeps the current decomposition
drivers. Upstream checks covered [Quimb releases](https://quimb.readthedocs.io/en/latest/changelog.html),
[Autoray dispatch](https://github.com/jcmgray/autoray), [Cotengra](https://cotengra.readthedocs.io/en/latest/),
its [release notes](https://cotengra.readthedocs.io/en/latest/changelog.html),
and the [Symmray array contract](https://symmray.readthedocs.io/en/latest/abelian_arrays.html)
and [source repository](https://github.com/jcmgray/symmray).
