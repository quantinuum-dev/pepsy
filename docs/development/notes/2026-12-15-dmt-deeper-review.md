# DMT deeper correctness and speed review

Fixed complex subnormal normalization and measured the final observable path:
whole compressions improve, while short cached updates expose preparation cost.
Baseline: `develop` at `8c1a4494` plus the existing uncommitted DMT repairs.

## Confirmed defect and repair

Finite complex observable cores of order `1e-310` (complex128) or `1e-40`
(complex64) failed with nonfinite normalization data, including when an
external MPO exponent restored finite physical units. A complex division can
overflow its intermediate reciprocal even when its component quotients fit.
Real-valued controls passed. The first two new regressions failed before repair.

For real nonzero scale s, use

$$
{\color{blue}z/s}
=\frac{\operatorname{Re}z}{s}
+{\color{purple}i}\frac{\operatorname{Im}z}{s}.
$$

Use this native operation for peak normalization, virtual-channel balancing
and protected-vector normalization. The final norm divisor is order one and
does not need the special operation. Eight NumPy/Torch CPU regressions pass
for one-site and genuinely lossy six-site compression, both complex precisions,
finite physical observable scales and finite reports. Backend subnormal
representability remains a working-precision constraint.

Classification: **adopt** native component division, matching the rationale
already used by Pepsy's Torch QR phase normalization. No dependency change or
installed-library edit. Installed versions/signatures were rechecked and match
the [earlier audit](../../../history/2026-12-15-mpo-dmt-review.md): Quimb 1.15.0,
Autoray 0.11.0, Cotengra 0.8.4, Symmray 0.5.1.dev5+g2105c828f, NumPy 2.5.2,
Torch 2.9.1 and JAX 0.8.2. The same-active-task official upstream audit was reused.

## Complete compression timings

Local CPU medians of six alternating samples after one warmup per variant;
NumPy/Torch complex128, one BLAS/OpenMP/Torch thread. Input is
`tests.test_mpo_dmt_replay.mixture(12, rank=64, seed=321)`, chi=32, zero
cutoff/refinement, `regions=()`, `protected-svd`, full-region checks off,
reports on. Protect normalized collective Z-squared, optionally plus six
ZZ pairs `(i, i+6)`.

The A/B comparison restores only observable preparation, environments and
automatic side selection from `8c1a4494`. Shared splitting, reports and gate
code stay current. An intermediate variant combines original preparation
with current native environments and side selection, omitting the later
balancing/precision checks. These are matched complete-operation comparisons,
not timings of a different checkout or of isolated contractions.

| Backend | Observables | Baseline ms | Intermediate ms | Final ms | Baseline/final |
| --- | --- | --- | --- | --- | --- |
| NumPy | 1 | 39.863 | 33.891 | 34.565 | 1.15× |
| NumPy | 7 | 110.669 | 67.103 | 71.952 | 1.54× |
| Torch CPU | 1 | 42.563 | 40.811 | 41.757 | 1.02× |
| Torch CPU | 7 | 116.904 | 99.042 | 106.470 | 1.10× |

Safety preparation adds about 2–7.5% relative to the intermediate variant.
Independent MPO expectation contractions found maximum protected defects of
5.71e-16. QR-canonicalized difference MPOs gave baseline/final physical
Hilbert–Schmidt differences at most 6.49e-17. Core-array equality was not used.
The small Torch one-observable gain should not be treated as universal.

## Replay timings and remaining cost

Same CPU controls and warmed alternating samples. Start from a freshly
prepared 12-site `mixture(..., rank=32)` capped at chi=16, protecting normalized
collective Z-squared. Preparation is outside the timer; each public call still
refreshes its observable inputs. Apply `exp(-0.13j Z Z)` at sites `(4,5)` for
the adjacent call, `(4,7)` for full nonlocal replay, or its exact rank-four
four-site matrix-unit transfer with `absorb="right"` for the interval call.
Reports are on; cutoff/refinement, full-region checks and fidelity samples
are zero/off. Both variants use the same canonical-cache settings.

| Route | NumPy baseline ms | NumPy final ms | Torch baseline ms | Torch final ms |
| --- | --- | --- | --- | --- |
| Cached adjacent | 5.194 | 5.872 | 6.919 | 7.680 |
| Full nonlocal | 84.821 | 80.819 | 95.089 | 97.816 |
| Explicit interval | 16.975 | 16.906 | 21.050 | 21.099 |

Cached adjacent calls are about 13%/11% slower on NumPy/Torch in this small
probe; the absolute increase is about 0.7–0.8 ms. Full nonlocal replay is
4.78×/4.64× slower than the explicit interval API. The two schedules need not
produce identical compressed states; this is not an accuracy-equivalence
claim or an automatic-routing change. All outputs obey chi=16; independent
protected expectation defects are below 1.82e-16. No GPU speed claim is made.

Potential follow-ups remain **proposals**: profile a guarded fast path for
well-scaled preparation, and evaluate automatic interval targets separately
from the current full-target reference. Neither is required for this repair.

## Follow-up normalization prototype

**Prototype:** `_normalize` first bounds entries by their maximum magnitude,
then `_norm` repeats a maximum/rescaling operation before the L2 norm.
Using native `linalg.norm` directly after the first scaling removes that
redundant work while retaining complex component division, zero handling,
logarithmic units and all preparation/preservation guards.

Eight alternating samples after one warmup, with the same CPU/thread/backend
settings above. Full compression again uses 12 sites, rank 64, chi=32; cached
adjacent replay uses rank 32, chi=16 and one observable.

| Backend | Operation | Observables | Current ms | Prototype ms | Time reduction |
| --- | --- | --- | --- | --- | --- |
| NumPy | Compression | 1 | 34.364 | 34.268 | 0.3% |
| NumPy | Compression | 7 | 70.701 | 69.033 | 2.4% |
| Torch CPU | Compression | 1 | 42.020 | 41.184 | 2.0% |
| Torch CPU | Compression | 7 | 110.334 | 106.368 | 3.6% |
| NumPy | Cached adjacent | 1 | 5.842 | 5.647 | 3.3% |
| Torch CPU | Cached adjacent | 1 | 7.844 | 7.555 | 3.7% |

The NumPy one-observable result is within ordinary timing variability.
Complete-compression physical differences are below 2.4e-17 HS and protected
report defects below 4.7e-16. Forty selected extreme-exponent, subnormal,
native-backend, environment and Torch-gradient regressions passed with the
prototype substituted inside a separate process. The repository numerical
implementation remains unchanged; this is not a full adoption validation.
Temporary evidence: `/tmp/pepsy_dmt_normalize_prototype.*` and
`/tmp/pepsy_dmt_normalize_prototype_tests.log`.

Prioritize this small change and observable preparation next. An explicit
prepared-observable snapshot could reuse immutable normalized weights across
calls while refreshing state-dependent environments and ranks. Ordinary list
inputs must continue detecting raw NumPy edits on each call. Batch finite
checks and balancing scores to reduce device-to-host synchronization; GPU
benefit is unmeasured. The larger interval-route opportunity retains the
separate compression-schedule qualification above.

The normalization and prepared-observable proposals were subsequently
[implemented and benchmarked](2026-12-15-dmt-observable-preparation-speedups.md).

## Stress checks and validation

The randomized gauge probe covers twenty seeds per precision, both split
methods, ordinary/Pauli MPOs, and independent physical readout. Gauges vary
on every bond with base-ten logarithms in ±18 for float32 or ±140 for float64;
each case performs lossy chi=8 compression of a six-site rank-24 mixture.

The mixed-gate probe covers NumPy/Torch, both split methods and five seeds:
160 updates combining adjacent/nonlocal/reversed supports, one-site gates,
rank-four gate payloads, nonunitary and one-sided actions, and complex
non-Hermitian observables. Each comparison uses the current exact post-gate
target, with independent dense embeddings, trace readout and bond-cap checks.
It does not compare a complete compressed trajectory to exact evolution.

Final results are recorded in the
[session handoff](../../../history/2026-12-15-dmt-deeper-review.md).
Temporary scripts/results are `/tmp/pepsy_dmt_{speed,stress,replay_stress}_review.*`;
the settings and important measurements are retained here because temporary
files may disappear.
