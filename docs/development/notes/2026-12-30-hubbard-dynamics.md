# Hubbard vacancy and square trajectories, 2026-12-30

The [FP64 replay](../../../examples/ccs_hubbard_dynamics.py) agrees with all
186 CCS points in [Figure 5](https://arxiv.org/pdf/2612.29058#page=9)
within $2.09\times10^{-7}$ and all 72 in
[Figure 7](https://arxiv.org/pdf/2612.29058#page=11) within
$3.60\times10^{-8}$. These are differences against figure coordinates.
The larger deviations from the devices measure a separate effect.

## Reproduction

Save the original [paper PDF](https://arxiv.org/pdf/2612.29058) as
`paper.pdf`. The optional scorer checks its SHA-256 before reading the
drawing. We used pypdf 6.14.2 and Matplotlib 3.11.2. The simulator works
without either library. The [sector guide](../../api/optimizers/fermionic_ccs.md)
describes CPU and CuPy execution.

```bash
for case in chain60-hole square4-F2 square6-F0 square6-F1 square6-F2 square6-F3 square6-F4
do
  python -m examples.ccs_hubbard_dynamics "$case" --device cuda --paper paper.pdf --output "$case.npz" > "$case.json"
done
python -m examples.ccs_hubbard_dynamics square6-F3 --archive square6-F3.npz --paper paper.pdf
python -m examples.ccs_hubbard_dynamics chain60 --device cuda --output chain60.npz
python -m examples.ccs_hubbard_dynamics square4-full --device cuda --output square4-full.npz
```

The archives store raw single and joint occupations in site order, up
then down. No covariance projection or hybrid estimator enters the
comparison. The scorer checks the case, grid, ordering, initial product
when present, spin totals, symmetry and diagonal before replay. Two
additional resource controls, `chain60` and `square4-full`, run without
`--paper`. Pass the former to the
[Table III scorer](../../../examples/ccs_hubbard_table.py).

## Vacancy on 60 sites

With the up fermion removed from site 29, width 14 needs 29 distinct
circuits for 93 weighted intervals. Each runs all 30 mirrored steps
with $J\tau=0.2$. Over both spins on sites 20, 29 and 40 and all 30
positive times, the RMSE against the IBM markers is **0.0101455**.

All 5,580 rendered colors of the spin, holon and doublon densities match
[Figure 16](https://arxiv.org/pdf/2612.29058#page=23) at the cell centers.
The upper time is $Jt=6$. The color scales are $[-1,1]$, $[0,1]$ and
$[0,0.35]$. Agreement to the plotting resolution leaves numerical values
within each bin unresolved. Appendix H provides no independent device
reference for these full spatial fields.

## Square lattices

At each positive time use a fresh three-step quench at $U/J=8$ and
$\pi$ flux with the central vacancy of Appendix A. The nine times are
$Jt=0,0.2,0.3,0.4,0.6,0.8,0.9,1.0,1.2$. Evaluate the product at zero
analytically. The root-mean-square holon distance uses the unnormalized
sum in Eq. 4. The spin second moment includes the diagonal in Eq. 5.

The table compares with Figure 7. Each maximum covers nine points. Each
RMSE uses the eight positive times, matched directly to the denser
references. TDVP evolves the continuous Hamiltonian. The full 4×4 line
evolves the same discrete circuit.

| Lattice and family | Comparison | Mean doublon | Holon distance | Staggered spin | Spin second moment |
| --- | --- | ---: | ---: | ---: | ---: |
| 4×4 F2 | CCS max absolute | 2.89e-10 | 1.86e-8 | 1.46e-9 | 2.52e-9 |
| 4×4 F2 | Plotted full circuit RMSE | 2.936e-5 | 2.407e-4 | 8.928e-6 | 2.460e-5 |
| 4×4 F2 | Pepsy full circuit RMSE | 2.936e-5 | 2.407e-4 | 8.929e-6 | 2.459e-5 |
| 4×4 F2 | Willow RMSE | 0.009305 | 0.083000 | 0.092654 | 0.062453 |
| 4×4 F2 | TDVP RMSE | 0.026532 | 0.357578 | 0.228312 | 0.168867 |
| 6×6 F3 | CCS max absolute | 8.51e-10 | 3.60e-8 | 6.32e-9 | 5.00e-9 |
| 6×6 F3 | Willow RMSE | 0.068181 | 1.753110 | 0.445311 | 0.175684 |
| 6×6 F3 | TDVP RMSE | 0.025635 | 0.923085 | 0.273685 | 0.243786 |

The staggered-spin RMSE against the PwP markers is 0.000153 on 4×4
and 0.002003 on 6×6. The 6×6 F3 staggered spin rises from 0.580286 at
$Jt=0.6$ to 0.687271 at $Jt=1.2$. The corresponding Willow markers
fall from 0.229410 to −0.014181. Direct access to the
[Phasecraft data](https://zenodo.org/records/17881822) returned HTTP 403
during these checks. The device and TDVP comparisons use the plotted
values, including the triangle centers for TDVP.

### Spatial comparison

After averaging each prediction with its diagonal reflection, all
180 sites, 300 nearest-neighbor bonds and 180 local doublon deviations
match the CCS colors of [Figure 15](https://arxiv.org/pdf/2612.29058#page=23).
At $Jt=1.2$ the CCS spin product lies below the observed Willow interval
on **56 of 60 bonds**. Both interval endpoints give the same count.

For [Figure 12](https://arxiv.org/pdf/2612.29058#page=15), combine
the Willow doublon deviations in Figure 15 with its spatial mean
from Figure 7(e). Invert each RGB value to the union of its matching
adjacent color bins. Allow saturation at either endpoint. At all four
times, the intervals for 144 staggered spin differences and 144
doublon differences overlap their respective Figure 12 bins.

### Differences between the published curves

[Figure 6](https://arxiv.org/pdf/2612.29058#page=10) samples staggered
spin every 0.2 through 1.2. Only the inset shows F4. The signed inset
difference below is Pepsy minus the plotted value at 1.2.

| Family | Pepsy at 1.2 | Maximum absolute difference | Inset difference |
| --- | ---: | ---: | ---: |
| F0 | 0.691472200 | 1.15e-5 | −1.06e-5 |
| F1 | 0.689817190 | 1.08e-5 | −9.96e-6 |
| F2 | 0.687838894 | 1.40e-5 | −1.40e-5 |
| F3 | 0.687270530 | 1.71e-5 | −1.02e-5 |
| F4 | 0.681637783 | — | −1.23e-5 |

At $Jt=0.2$ the F3 marker in Figure 6 is approximately 0.780612,
while Figure 7(g) and Pepsy give 0.780629. The two plotted series thus
differ even for the same nominal family. Their precise numerical
settings remain unverified. This is separate from the
[Appendix D support calculation](2026-12-30-hubbard-perimeters.md).

Repeating F3 at $Jt=0.2$ in complex64 with normalized moments still
gave a difference of $1.72\times10^{-5}$ against Figure 6. An
exploratory readout without normalization reduced the difference
to $1.13\times10^{-5}$. Neither reproduced that marker. We keep the
normalized estimator for all reported trajectories.

## Execution costs

Each row used a fresh process on a shared RTX A5000 with CuPy 14.1.1.
Wall time includes simulator construction, readouts, synchronization and
the compressed archive write. Imports, initial CUDA context creation
and scoring are outside the timer. Memory is in decimal GB. The CuPy
peak counts live pool allocations. Reserved memory includes cached
blocks at return. Host peak is the Linux process high-water mark
before scoring. Processes shared the device, so wall times are
single observations and hardware speed ratios remain unverified.

| Case | Distinct circuits | Evolutions | Wall seconds | CuPy peak | Reserved | Host peak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Chain 60 | 2 | 2 | 2.19 | 0.661 | 0.755 | 0.927 |
| Vacancy 60 | 29 | 29 | 25.59 | 1.051 | 1.250 | 0.945 |
| 4×4 F2 | 21 | 168 | 5.42 | 0.195 | 0.212 | 0.926 |
| 4×4 full | 1 | 8 | 26.46 | 14.146 | 15.317 | 0.948 |
| 6×6 F0 | 123 | 738 | 14.36 | 0.083 | 0.106 | 0.937 |
| 6×6 F1 | 186 | 1116 | 16.89 | 0.083 | 0.106 | 0.936 |
| 6×6 F2 | 248 | 1488 | 37.58 | 0.200 | 0.243 | 0.938 |
| 6×6 F3 | 186 | 1488 | 110.56 | 0.695 | 1.197 | 0.942 |
| 6×6 F4 | 265 | 265 | 75.08 | 2.355 | 2.374 | 0.940 |

The 6×6 F3 cover has 223 weighted regions as in
[Table II](https://arxiv.org/pdf/2612.29058#page=13). Reuse across
equivalent restricted circuits, including spin exchange, leaves 186
distinct solves per positive time in Pepsy.
