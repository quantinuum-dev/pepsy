# Fixed-parent Hubbard benchmarks on 4×4

For eleven-site cores with third-order corrections we measure staggered
spin RMSE **9.40548e−6** against the full FP32 circuit. The
[paper](https://arxiv.org/pdf/2612.29058#page=6) reports 9.42e−6.
Only the four sites of each measurement tile contribute to the spatial
readout from its parent. Mixing all overlapping parent estimates would
change the observable.

## Reproduce the sweep

Use the original [Hubbard PDF](https://arxiv.org/pdf/2612.29058) for
optional offline comparisons. The [driver](../../../examples/ccs_hubbard_bath.py)
stores spin and doublon densities by site, one row per time in
`times.csv` and pooled errors in `summary.csv`. With pypdf available the
second command generates `markers.csv` without evolving the system.

```bash
python -m examples.ccs_hubbard_bath bath --device cuda
python -m examples.ccs_hubbard_bath bath --compare-only paper.pdf
python -m examples.ccs_hubbard_bath spin --device cuda --repack spin
```

The [Appendix B](https://arxiv.org/pdf/2612.29058#page=19) rule starts
from four disjoint 2×2 tiles. Rank sites by minimum Manhattan distance
to the tile, sum of distances and finally $x+4y$. For each target time,
reset to the staggered product with a vacancy at $(1,1)$. Use three
symmetric steps at $U/J=8$ with π flux and the square gate sequence.
At bath order $h$, combine all exterior subsets of size at most $h$
by inclusion and exclusion. Disconnected contributions cancel.
The signed observable sum is the raw `run_parent` result.

## Increasing the bath order

For [Figure 2(d)](https://arxiv.org/pdf/2612.29058#page=6) use twenty
times $Jt=0.06,0.12,\ldots,1.2$. Both the full circuit and the parent
calculations use complex64 evolution and normalized double readout.
Compute each spatial mean before squaring its error. Local RMSEs pool
all 320 site and time combinations. Evolutions count the nonzero
weighted subsystems across the four parents at one time.

| Order | Evolutions | Staggered spin | Mean doublon | Local spin | Local doublon | Wall s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 4 | 5.26179e-3 | 2.33659e-3 | 1.08797e-2 | 2.80020e-3 | 1.42 |
| 1 | 20 | 2.37311e-3 | 6.61760e-4 | 5.02187e-3 | 8.43257e-4 | 8.58 |
| 2 | 52 | 5.11733e-5 | 3.18309e-5 | 3.91553e-4 | 1.14582e-4 | 35.98 |
| 3 | 88 | 9.40548e-6 | 5.68561e-6 | 2.39043e-5 | 1.66365e-5 | 122.09 |

The maximum absolute difference in the plotted **errors** is 3.76e−8
over all sixteen Figure 2(d) markers. It is 3.37e−7 over sixty
[Figure 13(a)](https://arxiv.org/pdf/2612.29058#page=20) markers.
On the common grid $Jt=0.3,0.6,0.9,1.2$, isolated ten-, eleven- and
twelve-site parents give staggered errors 0.0120374, 0.00738703 and
0.00634874. All twelve Figure 2(c) errors agree within 2.55e−8.

## Precision and rounding frequency

Compare with the same full FP32 circuit on those four common times.
The paper column gives RMS values from the log-axis marker heights
in Figure 13(b). The last two columns use Pepsy's own scale grouping
and rounding schedules. Values are staggered spin RMSEs.

| Sites | Order | Storage | Paper | Gate rounding | Spin rounding | Largest ket MB |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 11 | 3 | FP32 | 1.71345e-5 | 1.70972e-5 | — | 82.45 |
| 12 | 2 | FP32 | 2.91032e-5 | 2.91617e-5 | — | 82.45 |
| 12 | 2 | INT12 / 32 | 1.21640e-4 | 6.68699e-4 | 6.17017e-5 | 32.22 |
| 12 | 2 | INT12 / 256 | 1.84019e-4 | 1.58466e-3 | 6.19261e-5 | 31.09 |

The FP32 per-time errors differ from the plot by at most 1.14e−7.
**Neither INT12 schedule reproduces the paper's curve.** Rounding
after every spin hopping gate introduces particularly large errors at
$Jt=0.3$. Signed weights can amplify regional errors.

For `repack="spin"` the two spin species commute within each hopping
half step. In chronological order, process the first up-spin hops,
then the first down-spin hops, interaction and last down-spin hops,
and finally the last up-spin hops. Each pass decodes a strip into
complex64, executes every gate in its original order within that spin,
then rounds the output once. Column strips align to whole scale groups.
Row strips span all down-spin determinants. No hop moves past the
interaction. The [reference tests](../../../tests/test_ccs_fermion_packed.py)
compare the strips with independent rounding of a complete matrix.

The ket column includes scales and excludes scratch. On the shared RTX
A5000, the default four-time FP32 order-two solve took 10.20 seconds.
The two INT12 solves took 18.29 and 12.61 seconds. With spin rounding
they took 13.19 and 12.75 seconds on a separate run. All uncompressed
local observables matched exactly between runs. Times include device
synchronization and readout, excluding construction and file writes.
The entire default sweep took 268 seconds with peak host RSS 1.23 GB.
The full-sector reference dominated device memory. Live CuPy pool
allocations reached 11.79 GB, including any allocations carried across
the sweep. Use the [separate-process runs](2026-12-30-hubbard-dynamics.md#execution-costs)
for comparisons of peak memory across methods. Timings vary with load.

### Does the reduction carry over to 60 sites?

Yes for compression error in all twelve comparisons below. Use the
mirrored 60-site chain at $U/J=-2$ and compare each storage choice
to **uncompressed complex64 at the same width**. The entries are joint
occupation RMSEs over 30 positive times through $Jt=6$ and all 7,140
distinct mode pairs. Each cell gives **gate rounding → spin rounding**.
The width-18 gate runs and [uncompressed control](2026-12-30-fermionic-convergence.md#width-18-control-without-quantization)
come from the earlier study. All other runs are new.

| Storage and block size | Width 14 | Width 16 | Width 18 |
| --- | ---: | ---: | ---: |
| Scaled FP16 / 32 | 1.941e-5 → 7.788e-6 | 1.336e-5 → 7.423e-6 | 1.627e-5 → 7.420e-6 |
| Scaled FP16 / 256 | 1.568e-5 → 8.790e-6 | 1.566e-5 → 9.443e-6 | 1.196e-5 → 1.005e-5 |
| INT12 / 32 | 6.690e-5 → 2.106e-5 | 4.497e-5 → 1.842e-5 | 7.640e-5 → 1.889e-5 |
| INT12 / 256 | 1.183e-4 → 5.219e-5 | 1.136e-4 → 3.735e-5 | 6.780e-5 → 1.702e-5 |

Against the [independent TDVP reference](2026-12-30-fermionic-mps.md#table-iii-against-the-public-tdvp-data),
use only steps 1–26. Uncompressed RMSE decreased from 0.006821
to 0.006294 to 0.005730 with increasing width. The largest absolute
change in this score from any packing choice was 2.87e−5 or less.
At width 18 the INT12 / 32 TDVP error rose slightly, from 0.005726
to 0.005730, even as compression error fell fourfold. Width and
time discretization errors remain in a comparison with TDVP.

To repeat one width-16 comparison, use a GPU with room for the
uncompressed workspace. The standard uncompressed solver at width
18 needs more than 24 GB on this problem.

```bash
python -m examples.ccs_hubbard --case chain60 --core-size 16 --device cuda --max-sector-size 268435456 --dtype complex64 --output control.npz
for choice in gate spin
do
  python -m examples.ccs_hubbard --case chain60 --core-size 16 --device cuda --max-sector-size 268435456 --storage int12 --scale-block 32 --repack "$choice" --output "$choice.npz"
done
python -m examples.ccs_hubbard_table Archive.zip control.npz gate.npz spin.npz
```

```python
import numpy as np

def pairs(path):
    with np.load(path) as data:
        i, j = np.triu_indices(120, 1)
        return data["joint_occupations"][1:, i, j]

for choice in ("gate", "spin"):
    difference = pairs(choice + ".npz") - pairs("control.npz")
    print(choice, np.sqrt(np.mean(difference**2)))
```

## Independent FP64 controls

On the different grid $Jt=0.4,0.8,1.0,1.2$, F2 versus full evolution
gives staggered RMSE 1.03658e−5, matching Appendix C's 1.04e−5.
The eight positive times in [Table II](https://arxiv.org/pdf/2612.29058#page=13)
give 1.07891e−4 over all 496 distinct occupation pairs against the
full sector, matching 1.08e−4. The width-14 chain replay also repeated
all seven [Table III errors](2026-12-30-fermionic-mps.md#table-iii-against-the-public-tdvp-data)
to the printed precision against continuous-time TDVP.

We repeated [Table I](https://arxiv.org/pdf/2612.29058#page=7) at
$Jt=1.2$ on a Xeon W-3375. Use one process per case with one thread
per numerical library. CPU seconds sum user and system times. The
Linux process high-water mark includes imports and runtime compilation.
These costs reflect this implementation and host.

| Family | Absolute staggered error | CPU s | Wall s | Peak RSS MiB |
| --- | ---: | ---: | ---: | ---: |
| F0 | 2.99075e-4 | 5.88 | 5.98 | 766 |
| F1 | 9.56000e-5 | 6.33 | 6.56 | 766 |
| F2 | 7.80040e-6 | 13.47 | 13.52 | 805 |
| F3 | 1.19373e-5 | 44.23 | 44.27 | 1094 |
| F4 | 2.55407e-7 | 134.97 | 135.03 | 2262 |
| F4 plus perimeters | 1.66632e-7 | 132.85 | 133.75 | 2261 |
| Full | 0 | 104.57 | 104.69 | 6300 |

F4 and [F4 plus perimeters](2026-12-30-hubbard-perimeters.md) ran
separately. Both include all the F4 work. One observation per case
cannot resolve the small difference in their times.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for family in F0 F1 F2 F3 F4
do
  /usr/bin/time -v python -m examples.ccs_hubbard --case square4 --time 1.2 --family "$family" --max-sector-size 268435456 --output "$family.npz"
done
/usr/bin/time -v python -m examples.ccs_hubbard --case square4 --time 1.2 --core-size 16 --max-sector-size 268435456 --output full.npz
/usr/bin/time -v python -m examples.ccs_hubbard_loops --side 4 --time 1.2
```

## Dependency decisions

Reviewed Quimb 1.16.0, Autoray 0.11.0, Cotengra 0.8.4, Symmray 0.5.0,
NumPy 2.5.5 and CuPy 14.1.1. **Adopt** the existing determinant
rotation on NumPy arrays and its CuPy kernel on contiguous strips
and their transposes. The new CuPy transfer kernel only encodes and
decodes aligned scale groups. Measure live allocations with the
[CuPy memory hook](https://docs.cupy.dev/en/stable/reference/generated/cupy.cuda.MemoryHook.html).
The MPS check reuses the existing symmetry-resolved trajectory.
No registration changes or compatibility shims were needed.
