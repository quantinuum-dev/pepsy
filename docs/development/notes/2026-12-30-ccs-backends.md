# CCS replay and backend checks, 30 December 2026

The review baseline was `cd9da0d6`. These are small-circuit correctness
and placement checks. The [adaptive Hubbard comparison](2026-12-30-ccs-adaptive.md)
records the separate long-time approximation limits. No paper-scale
simulation or benchmark rescore was part of this change.

## MPO replay

At time 0.35, three spinless hops on (0, 2), (0, 1) and (1, 2)
previously gave trace 0.977108 − 0.035868i at `chi=4`. Materializing
only the endpoints left direct bonds across the intervening site.
The native SVD path now applies both layers through the complete span
without a rank cap or cutoff, then compresses the chain at the requested
settings. The intermediate memory requirement can grow.

The [regressions](../../../tests/test_ccs_mpo_replay.py) compare trace
and occupations against a one-particle calculation and a full spinful
sector. At sufficient rank the errors are below 2 × 10⁻¹². They also
check reversed endpoints, one-sided updates, rank-one truncation and the
absence of a direct endpoint bond. Native fermionic DMT remains a
NumPy-block control.

Three exported RZZ gates on a mapped square formerly triggered a Torch
shape error in the norm calculation. The Gram test now accounts for gate
precision and dimension. An amplitude multiplier of 0.9999 still takes
the nonunitary path. A layered target uses a full norm contraction.
Both cases pass direct density comparisons on Torch CPU and CUDA.

## Measured backend agreement

Maximum absolute errors against a full NumPy complex128 sector, measured
on an RTX A5000 and CPU. The triangle uses symmetric hopping with flux
at step size 0.25. The four-site grouped MPS uses a mirrored quench
with two pairs, `chi=16` and three steps of 0.2.

| Calculation | Torch CPU complex128 | CUDA complex128 | Torch CPU complex64 | CUDA complex64 |
| --- | ---: | ---: | ---: | ---: |
| Triangle MPO occupations | 1.37 × 10⁻¹⁵ | 2.13 × 10⁻¹⁵ | 1.57 × 10⁻⁶ | 2.19 × 10⁻⁶ |
| Grouped MPS readout | 3.33 × 10⁻¹⁶ | 9.99 × 10⁻¹⁶ | 1.84 × 10⁻⁷ | 1.01 × 10⁻⁷ |

[Hubbard MPS tests](../../../tests/test_ccs_fermionic_mps.py) check
the state, gates, graded conversion and host moments. The sector solver
retains independent NumPy/CuPy controls. A twelve-site, four-step check
gave CPU/CUDA differences of 1.33 × 10⁻¹⁵ for native complex128 and
2.58 × 10⁻⁸ for complex64. Per-gate INT12 differed by 1.33 × 10⁻⁵
between devices and up to 3.58 × 10⁻⁴ from the double reference.
The published INT12 rounding discrepancy remains open.

## Response and scrambling

- [OTOC tests](../../../tests/test_ccs_otoc.py) compare fused and
  separate product phases with and without SWAP, including complex64.
  They preserve the same contact record and test resolvable weak
  entangling phases. Log-space accumulation selects sites 3 and 4
  after 1,800 repeated contacts, including with strict NumPy errors.
  A 2,000-contact case adds a path of exponentially smaller weight.
- [XY tests](../../../tests/test_ccs_xy.py) check both QR directions,
  preservation of the dense state on center moves, isometries, norm
  and equality at the tail bound. **Adopt** the shared host Schmidt
  tail calculation. **Defer** replacing the XY sweep. Its per-cut
  caps, directional absorption and inclusive bound differ from the
  strict star policy and the preparation sweep has its own rank.

## Compatibility

Python 3.12, NumPy 2.5.2, SciPy 1.17.1, Torch 2.14.1+cu126,
CuPy 14.1.1, Quimb 1.16.0, Autoray 0.11.0, Symmray 0.5.0 and
Cotengra 0.8.5.dev2+g6d7f7578b were used for the CPU/CUDA checks.

**Adopt** installed Quimb canonicalization and `left_compress`, existing
Pepsy nonlocal gate routing, Symmray `get_any_array` and Autoray `like`
allocation. The readout buffer stayed on the Torch block device. Existing
Cotengra contraction dispatch sufficed. No dependency change or
compatibility shim was needed. The dispatch review covered the installed
signatures and the [Quimb changelog](https://quimb.readthedocs.io/en/latest/changelog.html),
[Autoray source](https://github.com/jcmgray/autoray),
[Cotengra guide](https://cotengra.readthedocs.io/en/latest/) and
[changelog](https://cotengra.readthedocs.io/en/latest/changelog.html),
[Symmray arrays](https://symmray.readthedocs.io/en/latest/abelian_arrays.html)
and [source](https://github.com/jcmgray/symmray).

## Validation

Run the focused suite in an environment with the optional array backends.

```bash
python -m pytest -q -o addopts='' tests/test_coherent_core.py tests/test_ccs_*.py \
    tests/test_package_layout.py tests/test_public_api.py tests/test_mpo_dmt_replay.py \
    tests/test_mpo_fermion_dmt.py tests/test_mps_gate_precision.py tests/test_mps_gpu_backend.py \
    tests/test_mps_replay_metadata.py tests/test_mps_traced_backend.py \
    tests/test_mps_trajectory_gate_batch.py tests/test_optimize_mpo.py \
    tests/test_mpo_physical_trace.py tests/test_mpo_alignment.py tests/test_mpo_cluster_compression.py
```

- CPU/CUDA gave **1,307 passed, 2 skipped**. The PDF extraction case
  passed in a separate run with pypdf. Apple Metal was unavailable.
  All 12 original review reproducers passed independently.
- A second checkout combining the candidate with concurrent working
  changes passed 163 targeted tests. None of the concurrent changes
  are part of the CCS patch.
- The full lightweight CPU run across 371 test files during development
  gave 8,100 passed, 3,566 skipped, one expected failure and 127 failures.
  All 127 failing node IDs failed on the unmodified review baseline.
  Most involved missing optional dependencies, including Torch, JAX and
  Stim. Other failures included Gibbs MPS normalization and pytest
  comparisons. The focused rerun above includes the last regression cases.
- A supplementary CPU run with Torch, JAX and NetKet required separate
  process reruns. One worker aborted in LLVM during Pauli DMT after
  multiple earlier modules. The affected group completed in a fresh
  process. The qMERA module and the selected NetKet cases also passed
  separately. The order-four cluster MPO gradient stayed in CPU JIT
  compilation for over 13 minutes. All 13 cluster gradient cases passed
  with CUDA available. This does not establish a clean full-suite run.
- The completed supplemental groups reported 38 failures that also
  occurred on `cd9da0d6`. These included three Gibbs MPS normalization
  tests, PEPS gauge, layer, patch and strip checks, twelve tests needing
  NLopt, a NetKet mesh failure after another NetKet import, and a CuPy
  test with CUDA hidden. Fifteen tree compression cases detected host
  scalar reads or profiling calls. Their outcome depended on test
  order, which also affected the baseline. All twelve NLopt cases passed with NLopt
  installed. The mesh case passed alone and all 15 trajectory importance
  tests passed with CUDA enabled.
- The adaptive CLI saved Torch complex64 on CUDA and NumPy complex128 on
  CPU for the two sources. For six sites, widths 4 and 5, ranks 4, 8 and
  16 and one step of 0.2, the hybrid maximum error against the full
  sector was 2.91 × 10⁻⁸.
