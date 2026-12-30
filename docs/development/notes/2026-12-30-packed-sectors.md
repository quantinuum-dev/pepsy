# Packed fermionic sectors, 2026-12-30

[FermionicCoreSimulator](../../api/optimizers/fermionic_ccs.md) accepts
`storage="scaled-fp16"` or `storage="int12"` for either regional expansion.
Both use `complex64` arithmetic and normalized `float64` moments.
The default remains [native double precision](2026-12-30-fermion-precision.md).

## Storage and rounding

[Appendix B](https://arxiv.org/pdf/2612.29058#page=18) reports scaled
half precision for the width-18 chain and signed INT12 with a shared
scale for 32 or 256 complex entries. The scale formula, layout and
rounding order below are Pepsy choices.

Within each row, group consecutive columns into blocks of `block_size`
entries (32 or 256, default 256). Leave the last block unpadded. For
each block take $m$ as the largest absolute real or imaginary component.
A zero block has scale zero. Otherwise compute one `float32` scale,

$$
s=\max\left({\color{blue}m/L},\,2^{-126}\right),\qquad
\widehat{x}={\color{purple}s\,Q(x/s)}.
$$

For each real component $x$, scaled FP16 uses $L=32768$ and binary16
rounding. INT12 uses $L=2047$ and rounds to the nearest integer with ties
to even. Three little-endian bytes hold the signed real component in the
low twelve bits and the signed imaginary component in the high twelve.

Each spin hopping gate writes packed values before the next gate. The
commuting on-site terms form one diagonal gate. Transposing the two spin
spaces changes the groups sharing a scale. The public simulator picks a
canonical spin ordering before evolving a region and restores the physical
ordering at readout. This also keeps independently evaluated parents
consistent with reused overlapping regions.

## Memory bounds

For $R$ rows, $C$ columns and block length $B$, `statevector_bytes` counts
the payload ($p=4$ or $3$ bytes per complex value) and the scales,

$$
M_{\rm ket}={\color{blue}pRC}+{\color{purple}4R\lceil C/B\rceil}.
$$

A half-filled width-18 interval has 48,620 determinants per spin and
2,363,904,400 amplitudes. These are calculated ket sizes. The default
`max_sector_size` guard will reject this interval.

| Storage | Bytes with 32 entries per block | Bytes with 256 entries per block |
| --- | ---: | ---: |
| Scaled FP16 | 9,751,227,200 | 9,492,568,800 |
| INT12 | 7,387,322,800 | 7,128,664,400 |

The [CPU solver](../../../src/pepsy/optimizers/ccs/_fermion_packed.py)
decodes at most 65,536 amplitudes per work tile (512 KiB at `complex64`).
Row hops require two input tiles. For a column hop spanning tiles, a
snapshot of one compressed row keeps the original partners available.
Phases and probabilities are temporary tiles. Readout accumulates
marginals and joint moments in double precision before dividing by the
ket norm. Basis tables, determinant pairs, work tiles and array-library
temporaries require additional memory.

## CUDA implementation

**Adopt** CuPy 14.1.1 [RawKernel](https://docs.cupy.dev/en/stable/reference/generated/cupy.RawKernel.html)
for the [CUDA solver](../../../src/pepsy/optimizers/ccs/_fermion_packed_cuda.py).
An entire scale group belongs to one thread block. The kernels use
64-bit ket offsets and contiguous row slices. Up-spin hops update
disjoint rows in place. Down-spin hops read both source columns before
copying a completed slab back. On-site phases use the population count
of the intersecting determinant masks for uniform $U$. Nonuniform
phases sum the individual site angles in double precision. At width
18 the hopping scratch and double-precision probability slabs use at
most 32 and 64 MiB respectively, in addition to metadata and library
workspace. Masks support up to 32 sites per region.

The [CUDA checks](../../../tests/test_ccs_fermion_packed_cuda.py) use
an 11-site ring with unequal spin counts and nonuniform interactions.
After three symmetric steps the maximum INT12 joint error was about
0.00173 against double precision. At first bath order the two-site
parent error was 0.00115. CPU INT12 reproduced both effects. Requiring
0.001 accuracy for every entry failed on this example. We separately
check the CUDA moments against the CPU implementation of the same
packing rule to within 0.0001 for the ring and 0.000002 for the parent.
See the [60-site study](2026-12-30-fermionic-convergence.md) for
thirty-step comparisons at widths 16 and 18.

## CPU validation

The [tests](../../../tests/test_ccs_fermion_packed.py) compare each
gate against a separately rounded small dense matrix, including a ring
with a complex hopping phase. A 32-entry work limit forces cross-tile
hops on a 56 by 70 sector. Other checks cover signed byte encodings,
partial blocks, spin exchange, bath expansion and width-18 byte accounting.

For a full 12-site chain initialized with alternating down and up spins,
use `formula="mirrored"`, hopping 1, $U=-2$, zero phase and step size 0.2.
The table compares steps 1 through 3 with CPU `complex128`. Joint errors
include every entry of each 24 by 24 matrix. Each RMSE pools all entries
and readouts for its observable.

| Format | Occupation RMSE | Joint RMSE | Maximum absolute joint error | Doublon RMSE |
| --- | ---: | ---: | ---: | ---: |
| Scaled FP16 / 32 | 3.08e-5 | 2.47e-5 | 1.29e-4 | 2.33e-5 |
| Scaled FP16 / 256 | 3.85e-5 | 3.13e-5 | 1.42e-4 | 2.65e-5 |
| INT12 / 32 | 4.10e-5 | 3.38e-5 | 1.37e-4 | 4.07e-5 |
| INT12 / 256 | 6.87e-5 | 5.56e-5 | 1.82e-4 | 3.24e-5 |

Both spin totals stayed within 3.6e-15 of six. Checks used NumPy 2.5.5
with one BLAS thread. This measures storage error for one short circuit.
Longer evolutions and signed bath sums may amplify errors, as discussed
in [Appendix C](https://arxiv.org/pdf/2612.29058#page=20).
