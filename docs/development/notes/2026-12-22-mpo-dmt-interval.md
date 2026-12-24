# Joint interval replay for diagonal MPO gates

Ordinary MPO DMT now applies a supported distant diagonal gate through one
ket/bra transfer by default. See the [replay contract](../../api/optimizers/mpo.md#dmt-gate-stream-replay)
for the available schedules and preservation checks.

## Implementation and checks

Construct the transfer from the promoted MPO's physical dimension and array
backend. This also works when the queue opens with a diagonal gate. Exact
canonicalization prepares the source before the action. An oversized input
can require a subsequent sweep to cap spectator bonds. On failure the full
retry starts from the last committed MPO, even if scratch arrays changed.

The [replay tests](../../../tests/test_mpo_dmt_replay.py) compare reversed
diagonal gates with dense evolution on NumPy and Torch, test protected
marginals after actual loss, and inject a late failure to detect double
application. They also exercise explicit canonical routing and one-sided
nonunitary gates. The physical gate is unchanged. Unprotected moments can
depend on compression order.

## Horizontal-wall benchmark

Two sequential RTX A5000 processes loaded separate copies of the same
98-spin step-12 checkpoint. Each ran one Strang step from 0.60 to 0.65
with bond dimension 64, 474 protected triples, protected SVD, zero refinement
sweeps and Torch complex128. These are synchronized evolution times with a
warm workspace. They exclude setup, readout and checkpointing.

| Measurement | Joint default | Split sides |
| --- | ---: | ---: |
| Full step, 372 gates | 148.80 s | 199.09 s |
| 80 distant RZZ gates within the step | 133.49 s | 166.82 s |
| Isolated RZZ on sites 41 and 56, median of three warm trials | 2.47 s | 3.12 s |

The joint method completed all 80 distant intervals without retries.
The split method compressed the bra and ket separately for all 176 RZZs.
The earlier canonical run averaged 721.27 seconds over steps 4 through 11.
It used different states, so the historical ratio is approximate.

The input already had negative collective Z² and a negative one-site
eigenvalue. Both outputs still had negative one-site eigenvalues. Timing
does not establish late-time accuracy. A fresh 14-spin control through
three steps gave maximum absolute errors in Z² of 1.61e−9 for joint and
5.16e−9 for split against the exact same circuit.

## Dependency review

**Adopt** the existing dense transfer and protected split. No new backend
adapter or dependency upgrade was needed. The environment used Quimb 1.15.0,
Autoray 0.8.4, Cotengra 0.8.5.dev2+g6d7f7578b, NumPy 2.5.2 and Torch
2.14.1+cu126. The signature check covered Quimb's `from_dense` and
`contract_backend`, Autoray's `do` and Cotengra's `array_contract`. Native
NumPy and Torch dispatch passed the diagonal and finite checks. Reviewed
the [Quimb changelog](https://quimb.readthedocs.io/en/latest/changelog.html),
[Autoray dispatch](https://github.com/jcmgray/autoray),
[Cotengra API](https://cotengra.readthedocs.io/en/latest/) and
[Cotengra changelog](https://cotengra.readthedocs.io/en/latest/changelog.html).

**Defer** symmetric-array support. Ordinary MPO DMT retains its existing
dense-array guard. See the [Symmray array API](https://symmray.readthedocs.io/en/latest/abelian_arrays.html)
and [repository](https://github.com/jcmgray/symmray). Symmray 0.5.0 was
exposed only to the optional regression tests through an isolated import
path. No installed library was changed.

The timing environment's Autoray 0.8.4 is below the project's minimum
of 0.9.1. The Torch compression gradient test returned NaN on both the
baseline and working tree there. With only Autoray switched to 0.11.0
through a temporary import path, that test passed. With Quimb 1.16.0 and
Autoray 0.11.0, the 14 focused replay cases, the gradient check and the
native sandwich check all passed. The timings above use the original
production environment.

## CuPy, precision and window follow-up

CuPy 14.1.1 passed the same first and repeated reversed diagonal tests.
The interval path now accepts dense CuPy arrays. The driver comparison
used the existing Autoray 0.11.0 source through a temporary path, with
the rest of the timing environment unchanged. Each row is the median
of three warmed complex128 applications of the same isolated RZZ to the
98-spin input. The maximum error compares all 474 three-site reduced
operators with the exact joint action on this input, in Frobenius norm.

| Backend and driver | Update | Seconds | Maximum error |
| --- | --- | ---: | ---: |
| Torch gesvd | Joint | 2.428 | 2.65e−10 |
| CuPy native | Joint | 2.674 | 1.97e−10 |
| Torch gesvda, approximate | Joint | 9.182 | 2.23e−10 |
| Torch gesvdj | Joint | 24.975 | 2.89e−10 |
| Torch auto | Joint | 25.229 | 2.89e−10 |
| Torch gesvd | Split | 3.276 | 0.0187 |
| CuPy native | Split | 3.801 | 0.0187 |

Both backends rejected the complex64 checkpoint at the density trace
guard with and without warm-up. Fresh 14-spin circuits passed two steps
in both precisions. Peak nearest-neighbor reduced operator errors were
3.55e−8 (Torch) and 3.48e−8 (CuPy) in complex128, and 3.12e−5 (Torch)
and 4.49e−6 (CuPy) in complex64 with automatic cutoffs.

All 474 triples fit inside sliding 3×3 windows. Those windows cover
1,211 of 1,347 connected four-site regions. Each rectangular orientation
alone covers 1,279, and the union of 3×4 and 4×3 covers all 1,347.
On this gate the default split for all four-site regions failed at bond
41 with a budget of 134 for a cap of 64. Larger caps through 240 also
failed at other cuts. Full rectangular reduced operators likewise failed
at 64. A single isolated gate fit untruncated at 256 with cutoff zero
for all four-site regions and all tested full windows. The input cap was
64, so that result does not establish later feasibility at 256.

Large windows now defer physical string enumeration until an active cut
needs it. [Window regressions](../../../tests/test_dmt_window_scaling.py)
cover exact splits and strict failures. No physical constraints or
trace guards were relaxed.
