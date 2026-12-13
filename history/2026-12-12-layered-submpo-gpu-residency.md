# 2026-12-12 — Layered sub-MPO GPU residency

- Scope — Audit GPU transfers in BCH5 replay and remove the redundant layered-target canonicality scan.
- Branch and baseline — `develop` at `54268a4`.
- Status — Working-tree edits.

The [layered sub-MPO target builder](../src/pepsy/optimizers/mps/optimizer.py)
reuses the exterior gauges prepared by its replay caller. Making a copy of
the MPS preserves those gauges. The earlier Torch trace recorded 36 one-byte
device-to-host transfers from Quimb's `allclose` checks in each profiled
factor, plus the scalar norm validation at the replay boundary.

CuPy now establishes its canonical center by explicit sweeps, including
after bond expansion. Nsight captured one patched `complex64` step on each
backend after setup and before readout. Each transferred four one-byte norm
flags to the host. CUDA recorded zero uploads in either interval. Torch
reproduced all 36 reference cores bitwise. CuPy's explicit gauge changed the
core representation and gave normalized state infidelity
\(1.8\times10^{-10}\) relative to its original result.

The [regression](../tests/test_mps_fit_performance.py) rejects a second
canonicality scan and checks the exact operator action on full-chain and
interior windows. Both cases failed at the redundant scan before the fix.
The patched selection passed 159 focused cases and 114 smoke cases. Both
CUDA rank-growth regressions passed. Ruff and Git whitespace checks passed.
Two direct-MPO cases also failed with the
baseline source exported from Git and explicitly imported in the same
runtime. These were `test_mps_optimizer_submpo_method_and_optimize_are_forwarded`
and `test_mps_optimizer_compression_timing_separates_norm_stages[mpo]`.

The 6×6 BCH5 precision benchmark used Quimb 1.16.0, Autoray 0.11.0,
Cotengra 0.8.5.dev2, CuPy 14.1.1 and Torch 2.14.1 on the RTX A5000.
At χ=512 with two right-then-left FIT sweeps, the CuPy `complex64` and
`complex128` full-step evolution times were 25.33 s and 708.24 s. The
one-step CuPy state infidelity with matched random sketches was
\(9.9\times10^{-10}\). Ten CuPy `complex64` steps stayed finite with a
maximum squared-norm error of \(5.9\times10^{-6}\). The fixed `1e-12`/`abs`
and auto `1e-6`/`rsum2` CuPy `complex64` arms produced bitwise-identical
cores at the matched readout.

The examples workspace stores the benchmark and transfer recordings under
`DMT/store/ising_6x6_reference/cupy_bch5_chi512_dt025.OZtvug/`.
