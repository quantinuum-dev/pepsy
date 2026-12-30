# Fermionic sector precision and CUDA, 2026-12-30

[FermionicCoreSimulator](../../api/optimizers/fermionic_ccs.md) now offers
single-precision propagation and optional CUDA execution for overlapping
regions and fixed parents. CPU `complex128` remains the default.

## Numerical contract

`dtype="complex64"` stores the ket, interaction phases and hopping
coefficients in single precision. For the two spin determinants $a,b$,
the mixed-precision path computes probabilities in double precision,

$$
p_{ab} =
\frac{{\color{blue}|\psi_{ab}|^2}}
     {{\color{purple}\sum_{cd}|\psi_{cd}|^2}}.
$$

This removes norm drift at readout while leaving the propagated ket
unchanged. Invalid norms raise an error. The solver computes moments
before applying signed weights. Negative reconstructed pair probabilities
remain visible. With `complex128` the solver retains the original
unnormalized squared modulus.

`device="cuda"` captures the current CuPy device at construction.
`device="cuda:N"` selects a visible ordinal. Missing CuPy, an unavailable
CUDA runtime or an invalid ordinal raises an error. The host builds
determinant pairs and signs. The selected device evolves the ket and
reduces first and second moments. NumPy `float64` arrays carry these
moments into the signed reconstruction. `statevector_bytes` measures
only one largest ket. Phase tables, readout buffers, compilation and
allocator workspaces also consume memory.

## Evidence

The [focused tests](../../../tests/test_ccs_fermion_precision.py) exercise
both spin axes, a nonlocal complex hop, empty and filled sectors, a
non-default CUDA stream, bath orders, signed overlaps and failure paths.
The [reference tests](../../../tests/test_ccs_fermionic.py) compare CPU
double precision with independent Jordan–Wigner evolution.

For full mirrored chains at $t=1$, $U=-2$, phase 0.3 and time step 0.2,
the table gives the largest absolute joint occupation difference from CPU
`complex128` across steps 0 through 5. Occupations alternate down then up,
with the final site vacant for length three.

| Sites | CPU `complex64` | CUDA `complex64` | CUDA `complex128` |
| ---: | ---: | ---: | ---: |
| 3 | 1.37e-7 | 7.63e-8 | 4.44e-16 |
| 6 | 9.95e-8 | 5.86e-8 | 2.22e-16 |

Both spin totals agreed with the input within 9e-16. A separate check
compared the default CPU sector moments to commit `43b78b43` through
step two. Arrays matched exactly for these parameters on 3, 4 and 6 sites
with mirrored, symmetric and first-order layers and on 12 sites with
mirrored layers.

The publication review also exercised a 12-site mirrored chain with
five up and six down fermions, a vacancy at the last site, phase 0.31
and two steps of 0.2. The 792 × 924 sector crosses the CPU in-place
rotation threshold. Both CPU precisions agreed with vectorized double
precision within their test tolerances. The largest joint occupation
differences from CPU double were $2.84\times10^{-8}$ for CUDA complex64
and $7.77\times10^{-16}$ for CUDA complex128.

## Compatibility and limits

**Adopt** the public CuPy [raw argument indexing](https://docs.cupy.dev/en/stable/user_guide/kernel.html#raw-argument-specifiers)
for a disjoint pair per thread, including strided spin views. The installed
CuPy 14.1.1 supports `ElementwiseKernel` and blocking `asnumpy`.
Checks used one RTX A5000, NumPy 2.5.5, Numba 0.68.1 and SciPy 1.18.1.
The shared upstream audit covered Quimb 1.16.0, Autoray 0.11.0,
Cotengra 0.8.4 and Symmray 0.5.0. Their dispatch paths are unchanged.

**Defer** automatic placement and precision thresholds. These small
checks establish agreement for the tested parameters. Larger CUDA sectors,
other GPUs, peak memory and speed remain unverified.
