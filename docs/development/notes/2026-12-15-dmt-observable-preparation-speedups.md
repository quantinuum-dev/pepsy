# DMT normalization and prepared-observable speedups

Implemented redundant-normalization removal, batched planning checks and
explicit fixed-observable snapshots, preserving the existing compression
schedule and protected constraints.

## Implementation and ownership

After scaling entries by their largest magnitude, compute the native L2 norm
directly instead of repeating the maximum/rescaling operation:

$$
s=\max_i |z_i|,\quad
{\color{blue}v}=z/s,\quad
\max_i |v_i|\le1,\qquad
{\color{purple}\widehat z}=v/\|v\|_2.
$$

Zero inputs use safe unit denominators. Complex component division still
handles subnormal scales; logarithmic units and precision guards are retained.
Finiteness checks reduce stacked native flags once per phase. Cut-balancing
scores are sorted on NumPy/Torch/JAX, followed by one small integer planning
read instead of one floating scalar synchronization per bond. Stable sorting
preserves the previous descending-bond tie rule. Other dense backends retain
their established scalar planning route.

`pepsy.operators.prepare_dmt_observables` copies fixed MPO inputs into opaque
snapshots. The first compatible use compiles normalized weights. A bounded
four-entry LRU separates backend, dtype/device, length/local dimension,
matrix-unit/Pauli coordinates and Torch inference mode. Prepared objects hold
no evolving state arrays, numerical protection directions or ranks.

The owning workspace can reuse observable-environment prefixes/suffixes when
the compiled weights/logarithm and actual cores-list owner match. Its existing
changed-range invalidation still runs after every tensor write and gauge move.
Unrelated states get fresh environments. Raw inputs always refresh, preserving
raw NumPy mutation behavior. Source edits never alter prepared snapshots.

Custom physical bases compile afresh; JAX tracers are never retained in the
cache. Trainable Torch observables and tracer-dependent observables must use
ordinary inputs instead of fixed snapshots. State autodiff keeps its existing
policy. Inference-mode weights are separated so they cannot poison later
Torch backward passes. Numerical snapshots drop unused construction histories.

Classification: **adopt** native operations and explicit immutable-input
reuse. No upstream shim, dependency change, installed-library edit or replay
routing change. Installed versions match the same-active-task
[upstream audit](../../../history/2026-12-15-mpo-dmt-review.md).

## Matched complete-operation CPU measurements

Eight alternating samples after one warmup for each variant, one
BLAS/OpenMP/Torch thread, NumPy/Torch complex128. Observables are ordinary MPO
representations of normalized collective Z-squared and optionally six ZZ pairs
`(i,i+6)`. Use zero cutoff/refinement, strict protected SVD, `regions=()`, full
region checks off, reports on and optional RDM/global distances off.

- **Before:** observable preparation and environment normalization saved
  immediately before these speedups; the rest of the split/replay code stays
  current. An adapter ignores the new internal previous-environment argument.
- **Raw:** updated code with ordinary MPO inputs, refreshing preparation on
  every public call.
- **Prepared:** updated code with warmed fixed-observable snapshots. Snapshot
  creation and first compilation are outside the measured samples.

Complete compression uses `mixture(12, rank=64, seed=321)` at chi=32. Cached
adjacent replay uses rank=32 at chi=16; preparation is outside the timer and
each measured call runs one `exp(-0.13j ZZ)` gate at `(4,5)`. Each variant
starts from the same input and settings. The preparation benefit is especially
relevant to repeated public calls; a single long adjacent-gate queue already
amortized ordinary observable preparation within that call.

| Backend | Operation | Observables | Before ms | Raw ms | Prepared ms | Before/prepared |
| --- | --- | --- | --- | --- | --- | --- |
| NumPy | Compression | 1 | 52.989 | 52.395 | 50.318 | 1.05× |
| NumPy | Compression | 7 | 104.478 | 101.036 | 88.644 | 1.18× |
| Torch CPU | Compression | 1 | 63.294 | 61.463 | 58.558 | 1.08× |
| Torch CPU | Compression | 7 | 158.783 | 152.105 | 129.993 | 1.22× |
| NumPy | Cached adjacent | 1 | 9.002 | 8.864 | 6.766 | 1.33× |
| NumPy | Cached adjacent | 7 | 25.663 | 24.202 | 11.023 | 2.33× |
| Torch CPU | Cached adjacent | 1 | 11.825 | 12.025 | 8.009 | 1.48× |
| Torch CPU | Cached adjacent | 7 | 42.409 | 39.021 | 14.795 | 2.87× |

Raw-input changes give modest, variable gains; the one-observable Torch
adjacent case was 1.7% slower in this run. Prepared snapshots provide the
larger repeated-call benefit. These local CPU timings do not predict GPU or
full-trajectory speedups.

Independent MPO expectation contractions found maximum protected defects of
4.67e-16. QR-canonicalized difference MPOs gave physical output differences
below 5.8e-17 HS against the pre-speedup path, including cached replay. The
compression schedule is unchanged. Temporary raw samples, benchmark script
and numerical readouts: `/tmp/pepsy_dmt_speedups_benchmark.*`.

## Validation

The new prepared-observable tests cover source mutation isolation, continued
raw-input refresh, coordinate/dtype/backend separation, cache bounds, fresh
state targets, warm environment reuse, nonlocal targets, independent backward
passes, inference-mode transitions, custom Hermitian seeds, transactional
replacement and failed-replay rollback/retry.

Expanded regressions exercise prepared/raw inputs across ordinary compression,
sandwich, interval and replay with opposite ±400 exponents. Combined Torch/JAX
tests block floating tensor-to-NumPy conversion and host matrix factorizations
while checking connected regions, two observable MPOs, optional error accuracy
and warm canonical reuse. Integer planning reads and scalar reporting remain
allowed host control operations.

Twenty-seed gauge probes passed 160 raw and 160 prepared cases across both
precisions, split methods and coordinate systems, with no rejections or failed
physical readouts. Maximum defects were 8.19e-6 in float32 and 4.00e-14 in
float64. Final suite results and collection scope are in the
[handoff](../../../history/2026-12-15-dmt-observable-preparation-speedups.md).
The [user guide](../../api/operators/dmt_protection.md#prepared-fixed-measurements)
documents snapshot lifetime and reuse.
