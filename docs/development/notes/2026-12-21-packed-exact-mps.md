# Packed exact MPS replay

Pepsy fuses neighboring physical indices while contracting the initial native
MPS. A balanced tree records the fused groups. Before a gate window, the
optimizer opens its paths in the tree and leaves unrelated groups fused.
Symmray owns the charge-block contractions and fermionic signs. The exact
state is stored under one fused index between replays. `exact-batch-charge`
reuses the paths shared by successive gate supports and refolds obsolete
branches before the next contraction. See the
[public API](../../api/optimizers/mps.md#packed-symmray-exact-replay).

The [upstream block layout guide](https://symmray.readthedocs.io/en/latest/abelian_arrays.html)
documents charge fusion and index orientations. The implementation was checked
with Symmray 0.5.0 and uses native `fuse`, `unfuse`, and gate contractions.
Flat and packed input layouts use Symmray's `to_blocksparse` conversion.

## CPU replay pilot

The measurements below used the original four-site batched windows at
`48d6f09f`.

The input is a U1 spin-$1/2$ Néel state on a ring. Two even–odd rounds
apply complex128 exchange gates, including the seam, using one
BLAS/OpenMP thread. The angle for layer $j$ is $0.17+0.03j$. Time includes
initial contraction and gate replay. These are short single-run timings.

| Sites | Method | Gates | Live blocks | Stored amplitudes | Replay time |
| ---: | --- | ---: | ---: | ---: | ---: |
| 16 | Native exact-batch fallback | 32 | 12,862 | 12,862 | 1.74 s |
| 16 | Packed exact | 32 | 1 | 12,870 | 0.085 s |
| 16 | Packed exact-batch | 32 | 1 | 12,870 | 0.095 s |
| 24 | Packed exact-batch | 48 | 1 | 2,703,866 | 2.08 s |
| 28 | Packed exact-batch | 56 | 1 | 40,099,644 | 30.46 s |

Packing can include structural zeros inside a retained charge block. At
16 sites both packed modes agree with native replay to $1.57\times10^{-16}$
in state norm. At 24 sites the packed energy $-5.970033710349$ agrees with
an independent fixed-magnetization and two-site translation sector calculation
within $1.28\times10^{-12}$. The 28-site run used 3.06 GiB process peak RSS,
including Python, imported libraries, and replay workspace, and drifted by
$9.34\times10^{-13}$ in state norm. The pilot does not measure a long ramp.
