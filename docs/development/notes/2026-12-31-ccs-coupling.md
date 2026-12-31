# Self-consistent Hubbard coupling, 31 December 2026

The [embedded MPS experiments](2026-12-31-ccs-embedding.md#why-the-60-site-gain-disappears)
found a gain in spin means which the hybrid subsequently discarded.
This follow-up evolves and measures **one state**. The new
[variational method](../../api/optimizers/fermionic_blocks.md#fit-the-core-and-its-quantum-environment-together)
is experimental. It can improve connected correlations at a fixed
output rank. The larger temporary state and repeated sweeps cost time.

## Evolution and error measures

For each step form a temporary target $|T\rangle$ by applying the
ordered circuit to the previously fitted state with twice the requested
ranks. Use separate caps for exterior bonds, left and right interfaces
and internal core bonds. Reverse the initialization sweep on even steps.
Keep a target already within the output caps. Otherwise initialize by
a sequence of Schmidt projections. Alternate one-site fits with the
overlap environments of all other sites until the terminal norm changes
by at most $10^{-6}$ relatively or the sweep budget is exhausted.

The local objective for the shared state $|\psi\rangle$ is

$$
F = \frac{|{\color{blue}\langle T|}{\color{purple}\psi\rangle}|^2}
{\langle T|T\rangle \langle\psi|\psi\rangle}.
$$

Restoring the previous working norm after recording $F$ keeps numerical
scaling separate from loss. The next step consumes the fitted result.
No overlap-solver densities, reference moments or exact fallbacks enter
this trajectory. The target itself may be truncated. The sweep tolerance
tests only local optimization. Fixed-rank one-site sweeps cannot add
missing charge sectors to a truncated virtual space.

We measure $s_i=n_{i\uparrow}-n_{i\downarrow}$ and the connected pair
$C_{ij}=\langle s_i s_j\rangle-\langle s_i\rangle\langle s_j\rangle$.
**Far** is RMSE on $C$ at distance at least eight. **Across** is RMSE
on $C$ over pairs with exactly one endpoint in the central interval,
at every distance. **Joint** uses the unconnected spin product on
the far pairs. **Peak** uses all five channels in
[`compare`](../../api/optimizers/fermionic_ccs.md#compare-two-readouts).
Every pair is counted once per positive readout.

## Results

Use the mirrored $U/J=-2$ open chain, alternating down and up,
$J\Delta t=0.2$ and single-site blocks. The 16-site circuit has a
six-site center, 30 time points and a full-sector reference. The
60-site circuit has an eight-site center, 26 time points and a
[finite-rank continuous TDVP reference](../../api/optimizers/fermionic_ccs.md#score-a-60-site-quench).
The latter includes reference and time-discretization uncertainty.
Use U1U1, NumPy complex128 and relative squared cutoff $10^{-14}$.
Timings are single observations on a shared CPU with one BLAS thread
per process. They include all moment readouts and exclude reference
generation and scoring. The ranks list bath, each interface and core.
Direct uses ordinary sequential truncation. Fit uses up to six sweeps.

| Sites | Ranks | Method | Far | Across | Joint | Peak | Seconds |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 16 | 64 / 64 / 256 | Direct | 0.013889 | 0.020326 | 0.014572 | 0.2558 | 32.4 |
| 16 | 64 / 64 / 256 | Fit | 0.013109 | 0.020408 | 0.015892 | 0.2733 | 56.2 |
| 16 | 64 / 128 / 256 | Direct | 0.012194 | 0.016368 | 0.015430 | 0.3105 | 35.3 |
| 16 | 64 / 128 / 256 | Fit | 0.012748 | 0.016513 | 0.017418 | 0.3286 | 66.2 |
| 16 | 128 / 256 / 512 | Direct | 0.007992 | 0.009853 | 0.009153 | 0.2823 | 64.1 |
| 16 | 128 / 256 / 512 | Fit | 0.007831 | 0.009648 | 0.009007 | 0.3083 | 134.9 |
| 16 | 256 / 512 / 1024 | Direct | 0.005968 | 0.006644 | 0.005569 | 0.1152 | 163.0 |
| 60 | 32 / 32 / 128 | Direct | 0.004111 | 0.006095 | 0.041030 | 0.4029 | 165.1 |
| 60 | 32 / 32 / 128 | Fit | 0.004019 | 0.006179 | 0.037089 | 0.3942 | 241.0 |
| 60 | 32 / 64 / 128 | Direct | 0.004147 | 0.004759 | 0.040494 | 0.4029 | 170.2 |
| 60 | 32 / 64 / 128 | Fit | 0.004093 | 0.004892 | 0.036495 | 0.3976 | 243.8 |
| 60 | 64 / 128 / 256 | Direct | 0.002746 | 0.003942 | 0.012068 | 0.2963 | 218.5 |

The 16-site 128 / 256 / 512 fit improved far connected RMSE by 2.0%
over direct evolution at the same output ranks. It took 2.1 times as
long. The all-channel peak grew. At 60 sites, doubling only the direct
interface rank reduced across-boundary error by 21.9% and slightly
increased long-range connected error. Direct evolution at the larger
temporary ranks was both faster and more accurate on the 60-site
measurements. Increasing the interface rank and optimizing the overlap
are distinct interventions. Neither guarantees lower observable error.
The scalable $10^{-3}$ long-time target remains open.

### Convergence check

The six-sweep budget was exhausted at step 18 for the 16-site
64 / 128 / 256 run. On 60 sites this occurred at steps 19 and 25
with interface rank 32, and at 13, 18 and 25 with rank 64. Repeating
each trajectory from the initial state with `--max-sweeps 16` met the
same tolerance at every step. This is the default budget. Use
`--max-sweeps 6` to reproduce the first table.

| Sites | Ranks | Most sweeps per step | Far | Across | Joint | Peak | Seconds |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 64 / 128 / 256 | 16 | 0.012761 | 0.016532 | 0.017422 | 0.3286 | 67.1 |
| 60 | 32 / 32 / 128 | 15 | 0.004019 | 0.006179 | 0.037088 | 0.3942 | 242.2 |
| 60 | 32 / 64 / 128 | 10 | 0.004093 | 0.004890 | 0.036494 | 0.3976 | 246.7 |

For the 60-site 32 / 64 / 128 setting the converged fit lowered
joint spin error by 9.9% against direct evolution at the same output
ranks. The corresponding long-range connected improvement was only
1.3%, and the across-boundary error grew. The gains primarily came
from more accurate spin means. As a separate readout check, applying
the earlier hybrid with saved overlap moments changed its far joint
error from 0.003699 to 0.003695. Both remained above the earlier
paired-layout hybrid at 0.003613. The hybrid is a separate estimate
with independent densities.

### Grouped core and vacancy

As a separate check, group the central four sites of a 12-site chain
into one untruncated physical block and leave eight single-site bath
blocks. Set $U/J=4$ with a vacancy at position 6, bath rank 32 and
interface ranks 64. Over 30 exact-reference readouts at separations
of six or more, far connected RMSE fell from 0.013416 to 0.012650
and joint spin RMSE fell from 0.017873 to 0.016390. The peak fell
from 0.23431 to 0.20561. Time rose from 24.6 to 36.1 s. All fits
met the tolerance within six sweeps.

## Reproduction

Use the [embedding driver](../../../examples/ccs_hubbard_embedding.py)
with the exact NPZ and TDVP archive described in the
[earlier commands](2026-12-31-ccs-embedding.md#reproduction).
For controls use `embedded` and select the row at the requested
core rank. The driver also reports a uniform-center control. Supply
two numbers to `--interface-chi` for different left and right caps.
`crossing_rmse` and `far_connected_rmse` report the two connected
metrics. `unconverged` counts the steps that missed the sweep tolerance.

~~~bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m examples.ccs_hubbard_embedding coupled --length 16 --width 6 --chi 128 \
    --interface-chi 256 --core-chi 512 --reference exact16.npz --separation 8
python -m examples.ccs_hubbard_embedding coupled --length 60 --width 8 --chi 32 \
    --interface-chi 64 --core-chi 128 --tdvp Archive.zip --steps 26 --separation 8
python -m examples.ccs_hubbard_embedding coupled --length 12 --width 4 --chi 32 \
    --interface-chi 64 --core-chi 32 --sizes 1 1 1 1 4 1 1 1 1 --interaction 4 --hole 6 --separation 6
~~~

## Validation

The [upstream audit](2026-12-31-ccs-embedding.md#reproduction) still
applies. Rechecked installed versions and the one-site FIT, canonical
center, compression, overlap and split interfaces. **Adopt** native
Pepsy FIT and Quimb Schmidt sweeps with Symmray charge blocks.
**Prototype** the feedback policy in CCS. A fixed-rank fit may omit
an unoccupied charge from an edge site. Restore the target physical
index before the next gate while leaving its amplitudes zero.

[Feedback tests](../../../tests/test_ccs_feedback.py) check full
Fock-space overlap in both sweep directions, unchanged targets,
sparse readouts, convergence flags, grouped cores, asymmetric
interfaces and connected moments. The small untruncated case agrees
with sector evolution within $2\times10^{-12}$.

On a clean copy of `develop` at `5ab2a6b6` plus the isolated CCS
patch, all 105 new-feature, layout and public API checks passed.
The default smoke suite passed 117 tests. The groups overlap. Torch
CPU and CUDA passed the active fit comparison in both complex64 and
complex128. The grouped test passed for U1U1, U1, Z2Z2 and Z2.
All 15 rows of the two main tables were checked against saved
predictions and per-step scores for 422 time points. Ruff and local
link checks passed. No full repository nightly run was performed.

An earlier combined regression command ended with signal 15. In
separate runs, 880 CCS, coherent core, layout and API tests passed.
One optional PDF check skipped for missing pypdf, then passed in a
separate environment alongside all eight other Hubbard dynamics tests.
The MPS and FIT selection outside the 3×4 stress cases passed 212 tests.
All 30 periodic 3×4 cases also passed across the stress checks.
The three selections cover 1,122 passes and the one optional skip.

~~~bash
python -m pytest -q -o addopts='' tests/test_ccs_feedback.py tests/test_ccs_embedding.py \
    tests/test_ccs_scaling.py tests/test_public_api.py tests/test_package_layout.py
python -m pytest -q
python -m ruff check src tests examples/ccs_*.py
python -m pytest -q -o addopts='' tests/test_ccs*.py tests/test_coherent_core.py \
    tests/test_public_api.py tests/test_package_layout.py
python -m pytest -q -o addopts='' tests/test_mps_fermions.py tests/test_fit_gate_schedules.py -k 'not 3x4'
python -m pytest -q -o addopts='' tests/test_mps_fermions.py -k 3x4
~~~
