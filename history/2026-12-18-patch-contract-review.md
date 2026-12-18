# 2026-12-18 — Patch contraction review

Reviewed `PatchContract` on `develop` at `75d4b83`. Changes are in the working
tree. The [patch API guide](../docs/api/boundary/sweeps.md) and
[regressions](../tests/test_patch_contract.py) cover graded exact sweeps,
scalar batches, PEPS norms and native dense batching.

## Positive random grids and PEPS norms

Used open lattices, float64, physical dimension two for PEPS, and seeds 17,
42, and 83. Entries are log-normal with Gaussian width 0.7 and are scaled
per tensor. The scalar grids have one tensor per site and no physical leg.
The PEPS approximation uses fused on-site norm tensors with virtual
dimension \(D^2\). The exact norm contracts the original ket and bra network
with a separate Cotengra tree. The table entries are median relative error
and median warm wall time in milliseconds. BP patch timings reuse a
converged message set. The solve costs 53–162 ms for the norms and 62–119 ms
for the scalar grids. Relative error is measured against the exact value.

| PEPS norm | \(D\) | Exact ms | BP \(L=1\) error | Connected \(L=4\), error / ms | Sliding window, error / ms |
| --- | ---: | ---: | ---: | ---: | --- |
| 4×5 | 2 | 0.70 | 2.22e-3 | 7.18e-5 / 406 | 4×4, 4.07e-8 / 4.88 |
| 4×5 | 3 | 2.25 | 1.34e-3 | 5.83e-5 / 426 | 4×4, 5.01e-9 / 43.9 |
| 4×3×2 | 2 | 3.67 | 3.34e-3 | 3.77e-5 / 1340 | 2×2×2, 1.61e-5 / 24.6 |
| 4×3×2 | 3 | 299 | 3.39e-4 | 9.90e-6 / 1510 | 2×2×2, 4.98e-6 / 31.9 |
| 3×3×3 | 2 | 641 | 2.64e-3 | 4.92e-5 / 2000 | 2×2×2, 1.05e-5 / 50.7 |
| 3×3×3 | 3 | 159400 | 4.84e-4 | 3.98e-6 / 2370 | 2×2×2, 1.34e-5 / 75.5 |

The 3×3×3, \(D=3\) exact norm used 128 slices, eight BLAS threads and a
Cotengra per-slice peak estimate of 455 MiB. Other timings used one BLAS
thread. The table omits exact path search time. For the five smaller norms,
the search took 0.26–0.68 s and the same exact tree run through a one-patch
sweep returned the same reference.

| Scalar grid | \(D\) | Exact sweep ms | Connected \(L=4\), error / ms | Sliding window, error / ms | CMI overlap cap 4, error / ms |
| --- | ---: | ---: | ---: | --- | ---: |
| 4×5 | 2 | 1.01 | 2.33e-5 / 354 | 4×4, 7.07e-8 / 4.44 | 7.24e-5 / 1.97 |
| 4×5 | 3 | 1.17 | 1.21e-4 / 376 | 4×4, 5.86e-8 / 4.72 | 2.86e-5 / 2.09 |
| 4×3×2 | 2 | 1.16 | 1.29e-4 / 1180 | 3×3×2, 7.68e-7 / 5.89 | 7.94e-5 / 2.10 |
| 4×3×2 | 3 | 1.48 | 2.26e-5 / 1310 | 3×3×2, 5.20e-7 / 6.49 | 1.72e-6 / 2.59 |
| 3×3×3 | 2 | 1.41 | 7.95e-5 / 1790 | 2×2×2, 3.67e-5 / 46.5 | 1.21e-4 / 2.28 |
| 3×3×3 | 3 | 23.4 | 2.53e-5 / 1820 | 3×3×2, 1.54e-5 / 7.88 | 2.20e-5 / 4.60 |

- \(L=1\) and \(L=3\) agree to roundoff because connected supports of up to
  three sites are trees on these grids. The first surviving loops are the
  elementary squares at \(L=4\). Sliding 2×2 windows in two dimensions give
  the same correction using 35 region jobs instead of 370.
- For 4×5 PEPS norms, \(L=6\) gave median errors of 1.40e-5 and 1.41e-6 at
  \(D=2\) and \(D=3\), with 3,343 region jobs and 4.9–5.2 s warm time.
  A 3×3×3, \(D=3\) scalar run at seed 17 with `autoreduce=True` gave 2.13e-5
  error and 73 ms at \(L=4\), then 4.92e-6 and 3.83 s at \(L=6\).
- Scalar exact sweeps agreed with direct contraction to float64 roundoff.
  The CMI measurements use the automatically generated covers with caps
  0, 2 and 4. Increasing the cap could raise or lower the scalar error.

## Torch and JAX batching

On CPU, used eight aligned float64 scalar networks per exact batch, a
four-lane cap, and synchronized outputs. The cached JAX path ran 1.6–4.0×
faster than individual sweeps and took 0.57–1.20 s on the first call. Torch
ran 2.0–2.2× faster in five cases. On the 3×3×3, \(D=3\) grid Torch took
190 ms batched and 149 ms individually. BP region batching reduced dispatches
from 15–35 to 3–7 and improved warm runtime by 8–14%. Both backends agreed
with exact scalar references within 4.5e-16 and with serial BP region
contraction within 6.7e-16.

## Native fermionic arrays

Sparse U(1) exact amplitudes matched direct graded contraction on all six
shape and bond-dimension combinations. The open-output tests keep native
U(1) sparse and Z₂ flat tensors. The new scalar batch path performs
individual graded sweeps and stacks their scalar results. CMI requires
dense nonnegative real tensors. The scalar D1BP path rejects native fermionic
tensors because its Symmray adapter converts them to dense arrays.

Pepsy already supports native fermionic D2BP. The test uses two overlapping
2×2 patches on a 2×3 PEPS, checks the inclusion–exclusion product and then
checks the full-region norm against exact contraction. The sparse U(1)
case uses the relay runner to align changing charge support. Flat Z₂ uses
the plain runner. On the tested versions, the plain U(1) case fails when
charge blocks differ and the flat Z₂ relay hits a `FlatIndex.chargemap`
assumption. Use the original PEPS with `loop_cluster_expand` and
`norm="2norm"`. [Symmray graded arrays](https://symmray.readthedocs.io/en/latest/fermionic_arrays.html).

## Validation

The benchmark used Quimb 1.15.0, Cotengra 0.8.5.dev2, Autoray 0.8.4, NumPy
2.5.2, Torch 2.14.1 and JAX 0.11.2 on an Intel Xeon W-3375. The native
Symmray check used Quimb 1.16.0, Cotengra 0.8.4, Autoray 0.11.0, and
Symmray 0.5.0. The scoped suites passed 165 tests with 21 skips in the
Symmray environment and 84 with 10 skips in the Torch/JAX environment.
Ruff and `git diff --check` passed. The scripts, reference slice results
and per-seed measurements are in `/tmp/pepsy-patch-review-20261218/`.

## Follow-up on native fermionic graphs

Exact ordered patches reproduced open amplitudes and closed norms on a
seven-site MPS and a six-site irregular graph with two triangles for sparse
U(1) and flat Z₂. The largest relative error was 2.6e-16. Small hopping PEPOs
in U(1)×U(1), U(1) and Z₂ also matched direct graded contractions.

Quimb's structured MPS contraction could leave untagged D2BP messages in
the cluster, returning a network to the scalar reduction. The Pepsy D2BP
adapter now requests `tags=all` with Quimb's public contraction interface.
This applies to both the initial cover and subsequent `result.expand`
calls. The connected three-site cover reproduces the exact MPS squared
norm. On the irregular graph, the three-site cover reduced relative error
from 10.49% to 4.24% for sparse U(1) and from 26.67% to 12.10% for flat Z₂.
A full-region contraction matched the exact norm for both. Native D2BP
Frobenius norm estimates for the three hopping PEPOs also matched exact
results on their tested covers.
[Quimb contraction API](https://quimb.readthedocs.io/en/latest/autoapi/quimb/tensor/tensor_core/index.html#quimb.tensor.tensor_core.TensorNetwork.contract).

The focused native suite passed 94 tests with 18 optional skips using
Quimb 1.16.0 and Symmray 0.5.0. The patch regressions cover both new graph
types and both Symmray layouts. The shared CPU suite passed 94 tests with
23 skips on Quimb 1.15.0, and a dense MPS norm probe matched direct
contraction on that version. A standalone Torch reduced-update check hit
the same dispatch failure on the unmodified baseline. The ordered CPU
suite initialized dense dispatch through the patch tests and passed.

## Disconnected fermionic sweeps and Hubbard PEPS replay

A closed component returns a scalar on its numerical backend. The next
exact patch now retains the input Symmray backend for graded products. The
new regression checks scalar and open results on disconnected pairs of PEPS
networks with sparse U(1) and flat Z₂. The patch, native BP and relay suites
passed 107 tests with 11 optional skips. The dense Torch/JAX CPU selection
passed 28 tests. Ruff and `git diff --check` passed.

The independent 300-state Jordan–Wigner diagonalization used a 2×3 spinful
U(1)×U(1) PEPS with three up and two down fermions, complex hopping, reversed
edge directions, \(U=3.8\), and bond cap 8. Eight second-order steps of
\(\Delta t=0.04\) gave fidelities of 0.999900, 0.999942 and 0.999812 against
the exact dynamics for \(V=-0.7,0,1.5\). The exact patch norm reproduced
direct graded contraction within \(4.5\times10^{-16}\) relative error.
The native and Jordan–Wigner evaluations of the spin-up current on the same
PEPS agreed within the \(2\times10^{-10}\) test tolerance. Plain and warm
relay D2BP converged below \(10^{-10}\) residual at all measured times.
At time 0.32, overlapping 2×2 patches lowered relative norm errors from
0.35–0.50% to 0.012–0.015%. A full region recovered the exact norm. The
2×2 current estimates differed from the exact PEPS current by up to
\(9.4\times10^{-4}\).

Fresh dense seed-103 tests used the original three geometries and both bond
dimensions. Exact scalar sweeps matched direct signed references within
\(9\times10^{-16}\) relative error. On the positive scalar networks, CMI
overlap cap 4 gave relative errors from \(10^{-6}\) to \(4.9\times10^{-5}\)
with warm times of 2.0–5.5 ms. Scalar CMI rejected signed inputs. For CPU
float64 exact batches of eight, JAX ran 1.19–4.05× faster after compilation.
Torch ran 1.72–2.29× faster on five dense cases and took 206 ms versus
156 ms for individual sweeps on 3×3×3, \(D=3\). Exact batches differed from
the scalar reference by at most \(4.5\times10^{-16}\). The fresh positive
3×3×3 PEPS norm at \(D=3\) took 153 s using the saved 128-slice tree and
eight BLAS threads. A 2×2×2 window contraction took 62 ms with warm
messages and had \(8.8\times10^{-6}\) relative error. BP setup took 112 ms
and its uncorrected relative error was \(3.3\times10^{-4}\).

Complex native flat Z₂ PEPS at \(D=2\) converged under both plain and warm
relay D2BP on 4×5, 4×3×2 and 3×3×3. The respective norm errors went from
4.87% to 1.60%, 19.47% to 2.22%, and 15.03% to 4.58% with width-two
windows. The approximate norm errors depend on the state even with a small
BP residual. The installed Symmray flat constructor requires equal block
shapes and cannot build the unequal 2+1 split of a Z₂ bond of size three.
The native \(D=3\) amplitude regressions use sparse U(1) storage.
Disconnected native scalar batches also preserved the analytic scaling
gradient on CPU Torch and JAX, with errors at most \(2.3\times10^{-16}\)
for sparse U(1) and flat Z₂.

The new scripts, raw per-case timings and trajectory results are in
`/tmp/pepsy-patch-completion-20261218/`.
