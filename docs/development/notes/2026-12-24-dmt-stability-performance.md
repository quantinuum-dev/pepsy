# Pauli DMT accuracy, positivity and diagnostic cost

Use overlap tracking on each split and sample a protected region plus
a larger unprotected region. Keep negative eigenvalues visible throughout
the run. The measurements below used the working tree on `develop` at
`d361b020` after the [numerical fixes](2026-12-24-dmt-numerical-fixes.md).
This review leaves the solver and its acceptance rules unchanged.

## What the diagnostics tell us

- **Preservation** compares protected RDMs to the current post-gate target.
  A failed promised constraint deserves investigation even if the result
  has a positive spectrum.
- **Accuracy** compares the evolving result to a reference. For small
  systems use the same gate sequence without truncation. At scale compare
  observables and RDMs across bond caps at matched times.
- **Positivity** is a separate property. Record the first sampled loss,
  its location, severity and frequency. Purity above one or a negative
  local eigenvalue flags a problem for Hermitian trace-one states.
  Passing both tests leaves global positivity unknown.

### Eight sites and 56 gates

The [driver](../../api/optimizers/pauli_dmt.md) used ordinary real Pauli
coefficients, default contiguous triples, zero cutoff and a pure product
of positive Y eigenstates. The code below specifies the exact gate order.
A separate dense calculation evolved the initial matrix and the immediate
target of each gate. It checked the split distance, triple errors, minimum
triple eigenvalue and purity within 1e−10. Over all 280 compressions the
largest triple preservation error was 8.4e−15 and trace drift was at most
2.6e−14.

The two error columns compare the final result to the exact trajectory.
Both use Frobenius norms. The local column takes the worst contiguous
triple. The last three columns give the first gate with a minimum eigenvalue
below −1e−9. The four-site test used sites 2–5. A dash means no crossing
in the observed gates.

| χ | Global error | Triple error | Final purity | Global loss | Four-site loss | Triple loss |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 0.9662 | 0.2868 | 0.0973 | 5 | 6 | 8 |
| 12 | 0.7380 | 0.0947 | 0.4543 | 5 | 6 | 8 |
| 16 | 0.5349 | 0.0472 | 0.7477 | 9 | 12 | 13 |
| 32 | 0.2123 | 0.0114 | 0.9597 | 9 | 13 | — |
| 64 | 0.0334 | 0.000893 | 0.9987 | 20 | 34 | — |

At χ = 32, all triples passed the eigenvalue threshold throughout, while
the four-site region crossed it at 34 of 56 gates. At χ = 64 that region
crossed twice and finished positive. Checking only the final state would
miss both events. The global minimum at the end was −0.0166 at χ = 64.
This is a small deterministic circuit, with no claim of universal scaling.

## Record a trajectory without changing the update

Read the existing reports as they arrive. This helper performs no tensor
contractions. Its threshold is an example for double precision and affects
only the labels. Raw values remain available for other tolerances.

```python
from dataclasses import asdict

def record(report, tol=1e-9):
    """Read run.report once after each adjacent gate or transfer."""
    samples = []
    for s in report.rdm_samples:
        samples.append({
            **asdict(s),
            "negative_regions": [r for r, v in zip(s.regions, s.min_eigenvalues)
                                 if v < -tol],
            "purity_above_one": s.purity > 1 + tol,
        })
    return {
        "preservation_errors": report.preservation_errors,
        "max_trace_defect": report.max_relative_trace_error,
        "pauli_weight": report.pauli_weight,
        "hs_error_sum": report.hs_error_sum,
        "splits": [
            (b.bond, b.global_hs_error, b.squared_hs_overlap, b.protection_tier)
            for b in report.bond_reports
        ],
        "samples": samples,
    }
```

The following example deliberately samples every gate. For production,
start with a few regions and `rdm_check_every=10`. Stream rows to a file
for long runs. Sparse sampling can miss short events.

```python
import numpy as np
from pepsy.operators import PauliMPO
from pepsy.optimizers import PauliDMT
from scipy.linalg import expm

X = np.array([[0., 1.], [1., 0.]])
Z = np.diag([1., -1.])
h = .75 * X + .4 * Z
H = np.kron(Z, Z) + np.kron(h, np.eye(2)) + np.kron(np.eye(2), h)
gate = expm(-.27j * H)
core = np.array([.5, 0., .5, 0.])[None, None]
rho = PauliMPO.from_pauli_cores([core] * 8)
triples = [(i, i + 1, i + 2) for i in range(6)]
run = PauliDMT(rho, max_bond=32, track_overlap=True, rdm_check_every=1,
               diagnostic_regions=triples + [(2, 3, 4, 5)])
history = []
for j in [0, 2, 4, 6, 1, 3, 5] * 8:
    run.apply_gate(gate, (j, j + 1))
    history.append(record(run.report))

samples = [s for row in history for s in row["samples"]]
loss = [s for s in samples if s["negative_regions"]]
print(len(loss), next((s["gate"] for s in loss), None), history[-1]["hs_error_sum"])
```

The example prints 34 detected samples, first at gate 13, and an error
sum of 0.517802. Each split tuple contains the bond, global split error,
squared overlap and tier. The sum bounds the final error for this
unweighted unitary sequence up to roundoff. The actual final error was
0.2123. Reweighting changes the split metric. Physical samples undo the
weights. Missing measurements stay absent or `None`.

For transfers, call `record(run.apply_transfer_mpo(start, cores))`.
For `evolve`, collect each timestep with `steps=1` to keep its split
reports and sampled checkpoints. The driver retains only the last step.
Positivity flags never alter the update. The separate
`preservation_check="warn"` option allows a finite preservation defect
to be recorded while continuing. Keep strict verification for audits.

## Diagnostic cost on CPU

Timings are medians in milliseconds for eight warmed runs per mode,
interleaved in forward and reverse order, on one pinned CPU with one
BLAS thread. NumPy 2.5.2, Quimb 1.15.0 and Autoray 0.11.0 ran in
double precision. The timers exclude the Python recorder above.
Within each workload, the final cores compared exactly across modes.

| Measurement | 16-site evolution | 5×6 single gate |
| --- | ---: | ---: |
| Default checks | 122.3 | 144.9 |
| Add split overlap and distance | 132.4 | 146.7 |
| Overlap and two RDMs every tenth gate | 139.5 | — |
| Overlap and two RDMs every gate | 200.7 | 156.6 |
| Overlap and full `measure_errors=True` | 333.2 | 188.4 |

- The chain uses the [benchmark](../../../examples/pauli_dmt_benchmark.py)
  `1d-evolve` float64 case, including setup, two steps, 46 gates, χ = 12.
  Sample sites 6–8 and 6–9.
- The lattice uses the same seed-321 product mixture generator with 30 sites
  and rank 80. Use snake-row-major triples, optional connected fours,
  `min_cover`, χ = 80, 20% reserve and automatic cutoff. Time only the
  first gate on sites 14–15, generated by XX with angle 0.3. Sample
  sites 13–15 and 13–16. Their immediate errors were 1.17e−15 and 0.00227.
  The mandatory tier cost 16, leaving 64 directions. The optional tier
  needed 101. A separate trial with `tier_string_limit=64` skipped 128
  strings and cut time from 144.6 to 124.7 ms on this cut with identical
  output. This filter can also skip a tier whose numerical rank fits.

### Cost of the current numerical fixes

The four [benchmark workloads](../../../examples/pauli_dmt_benchmark.py)
used two batches of five timed repetitions per version in working tree,
commit, commit, working tree order. Medians below include setup. Bond
and trace checks passed. Compression also matched independent marginals
within 1.8e−14. Evolution has no independent accuracy check in this timing.

| Workload | float64 commit → working tree (ms) | complex128 commit → working tree (ms) |
| --- | ---: | ---: |
| 1D compression | 154.1 → 172.3 | 241.3 → 279.9 |
| 2D compression | 353.2 → 378.0 | 644.4 → 722.9 |
| 1D evolution | 97.8 → 110.5 | 133.6 → 167.5 |
| 2D evolution | 193.5 → 204.4 | 368.1 → 405.3 |

**Prototype only.** Isolating the [division helper](../../../src/pepsy/operators/pauli_mpo.py)
in the Pauli kernel reduced median time by 6.8–13.3% across these eight
cases relative to the working tree. A temporary NumPy-only function used
`dtype.kind` and wrote the real and imaginary quotients directly into one
output array. Eight warmed runs per mode alternated in pairs. All eight
workloads returned the same core values and dtypes as the working tree.
Before adoption, test scalar promotion, broadcasting, strided arrays and
subnormals. Keep backend-native differentiation intact. GPU performance
and the cost on other backends remain unmeasured.

## Stability and approximation quality

1. **Precision during initialization.** Repeat the
   [132-site test](../../../tests/test_pauli_dmt_tiers.py) at 150 sites
   with `complex64` and weight 0.2. The weighted center peaks at 1.3e−44.
   Direct double-precision contractions of the returned physical cores
   gave trace 0.964901 before the first gate and after an identity transfer.
   The sampled normalized purity was 1.23714, the minimum two-site
   eigenvalue −0.05864 and the immediate RDM change zero. The exact
   product has trace and purity one. Starting in `complex128` recovered
   both within 3e−14. Monitor the initial trace separately. An explicit
   scale during [center transport](../../../src/pepsy/operators/_pauli_dmt.py)
   could avoid losing precision before the first measurement.
2. **Feasible compression quality.** Use the
   [four-site fixture](../../../history/2026-12-24-dmt-review-b.md)
   with added strings `XbbI` and `IbbX` at 0.0005/16 for each b in IXY.
   Both triples stayed protected. With zero reserve the dense errors at
   χ = 6, 7, 8 were 0.02264, 0.02333, 0.02171. With 20% reserve they were
   0.02264, 0.02108, 0.01950. At χ = 7 a rank-seven completion with the
   same triples therefore improved the result by 9.7%. The
   [fallback](../../../src/pepsy/operators/_dmt_refine.py) tries a partial
   completion only when the zero-filled border exceeds the budget. Compare
   feasible candidates by actual split error on ambiguous pivots and
   measure the additional cost. The heuristic gives no monotonicity guarantee.
3. **Large error despite preserved triples.** In the original four-site
   fixture replace 1e−10 by 1e−7 and add only `XZZI` and `IZZX` at 0.01/16.
   The input minimum eigenvalue was +0.05119. At χ = 4 with zero reserve
   both versions preserved trace and both triples within 1.6e−14, yet the
   small pivot produced a split error of 249.99, purity 62,500.06 and
   global minimum −62.44. Both triples had positive spectra. At χ = 4
   a 20% reserve dropped the optional triples, giving triple error 0.00395.
   At χ = 5 both triples fit with either setting and the global minimum
   was +0.05912. Monitor the magnitude of the correction and the physical
   samples together. A reserve alone cannot guarantee positivity.
