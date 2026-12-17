# 2026-12-16 — DMT planner audit

The audit used seeded open-chain states at the configured fixed bond
profile. The lattice determined gate supports and RDM patches. The mixed
streams interleaved RZZ, RX and CNOT events. The 36-site MPO was the
identity padded to the requested bond profile. These are CPU preflights.

## Contraction search and budgets

The no-disk profile used Cotengra CMA-ES, `combo-64`,
`max_time="rate:7e8"`, `max_repeats=256`, `parallel="auto"`,
`progbar=False`, `directory=None`, `hash_method="b"`, `overwrite=False`,
and `on_trial_error="ignore"`. Slicing and both reconfiguration options
were explicitly `None`. Pepsy's `directory=False` corresponds to
Cotengra's `directory=None`.

Cotengra checks the elapsed search time against the best trial's raw FLOPs
divided by the supplied rate after each completed trial. The combo score
also weights cumulative tensor writes. Pepsy checks the selected tree
using Cotengra's dtype-specific FLOP convention and its peak live element
count scaled by the working dtype size.
[Cotengra search settings](https://cotengra.readthedocs.io/en/main/advanced.html#termination)

| Lattice | χ | ℓ / patch | Gates / RDMs | Scope | Limits log₁₀ / log₂ | Order / batches | Max log₁₀ FLOPs | Max log₂ bytes | Cold / repeat s |
| --- | ---: | --- | ---: | --- | --- | --- | ---: | ---: | ---: |
| 4×4 OBC | 4 | 2 / 2×3 | 31 / 6 | Fit | 9 / 26 | chain / 6 | 8.606 | 25.001 | 4.25 / 0.025 |
| 5×6 PBC | 16 | 3 / 3×3 | 60 / 30 | Gates | 8 / 25 | lattice / 8 | 7.946 | 22.222 | 12.99 / 0.056 |
| 6×6 PBC MPO | 4 | 2 / 2×3 | 85 / 36 | Gates | 9 / 27 | chain / 11 | 8.644 | 24.172 | 2.60 / 0.078 |
| 8×8 PBC | 8 | 4 / 4×4 | 128 / 64 | Gates | 8 / 25 | input / 12 | 7.997 | 22.633 | 53.00 / 0.108 |
| 10×10 OBC | 16 | 4 / 4×4 | 211 / 49 | Gates | 9 / 27 | chain / 14 | 8.952 | 23.831 | 8.84 / 0.187 |

All rows used the no-disk profile and explicit fast order screening.
Cold means a fresh optimizer. Repeat means the same optimizer and stream
in the same process. A repeat still avoids path searches with the disk
cache disabled.

The following additional cases used the same rate and trial cap with an
on-disk path cache and `parallel=True`.

| Lattice | χ | ℓ / patch | Gates / RDMs | Limits log₁₀ / log₂ | Order / batches | Max log₁₀ FLOPs | Max log₂ bytes | Cold / repeat s |
| --- | ---: | --- | ---: | --- | --- | ---: | ---: | ---: |
| 8×8 OBC | 16 | 3 / 3×4 | 112 / 30 | 8 / 25 | chain / 6 | 7.949 | 20.718 | 30.62 / 0.110 |
| 8×8 PBC | 16 | 4 / 4×4 | 128 / 64 | 8 / 25 | chain / 28 | 7.923 | 21.502 | 25.67 / 0.102 |

These rows used the gate budget. The periodic cases illustrate the
variation in cold path-search effort and path quality. The measurements
are single runs of a stochastic search. A 5×6 full-fit preflight with
30 scalar 3×3 patches exceeded 150 seconds cold. A warmed six-gate block
at χ=8 reported log₁₀ FLOPs 10.076 and log₂ peak bytes 26.325 under the
fit scope. The target RDM terms accounted for 4.69 of its 11.91 GFLOPs.
These estimates cover tensor contractions. Solver iterations, JAX
compilation, and device allocator peaks have their own costs.

## Accuracy and search quality

- Rebuilding the saved overlap paths confirmed the reported FLOPs and
  peak bytes for 60 batches across 5×6, periodic 8×8 at χ=8 and χ=16,
  and mixed 10×10 schedules.
- The reordered circuits differed from the original mixed circuits by
  at most 1.72 × 10⁻¹⁶ in the small dense state comparison.
  All 180 dense patch comparisons, including adjoints, were within
  3.89 × 10⁻¹⁶. Ten additional patch comparisons on 30- and
  64-qubit MPSs agreed with independently evolved swap-and-split MPS
  references within 1.23 × 10⁻¹⁵.
- An exhaustive partition oracle checked 240 budget, stream, χ and cost
  scope combinations. The fast search matched the full score in 215,
  missed a cheaper equal-count partition in 24 and used an extra fit
  in one. `batch_search="exact"` matched all 240 oracle scores. That
  guarantee applies to the estimated costs for the tested gate orders.
- A cold 5×6 CMA-ES candidate-norm search had reported 151.5 million
  FLOPs at χ=16. The deterministic open-chain norm costs 1.50 million
  FLOPs on that bond profile. CMA-ES still searches the layered
  overlap and RDM paths.
- A periodic 8×8 warm repeat fell from 4.20 seconds with cache eviction
  to 0.051 seconds with the schedule retained, using the disk-cache
  profile. Fast validation now retains feasible screened widths.

The 8×8 OBC stress case with a short CMA-ES search and fixed lattice
order returned the requested limits of log₁₀ FLOPs 8.5 and log₂ peak
bytes 26. Its blocking single-gate estimate was 9.986 and 25.600 at
ordered offset 82. The same geometry yielded a feasible schedule with
the longer search and automatic order selection.

The DMT optimizer, DMT patching, and light-cone backend suites reported
180 passed and one skipped. A separate focused run of nine cases covered
the final search, precision, and budget-diagnostic regressions.

## Budget-aware overlap retries

A three-gate χ=8 test primed the ordinary path cache with a 3.57-million
FLOP overlap and a 589,824-byte peak. A feasibility-first retry took
0.26 seconds for 30 trials and produced a batch at 440,400 FLOPs and
59,200 peak bytes. Reusing the schedule took 0.007 seconds. The overlap
was replayed from its saved path, and the ordinary cached path remained
available for unconstrained callers.

The 112-gate open 8×8 χ=16 stress case used the same fixed lattice order
and log budgets of 8.5 and 26. With the retry disabled and the ordinary
path cache warm, it failed the same single-gate check in 0.45 seconds.
With the bounded retry, it found 22 batches in 31.49 seconds and reused
the schedule in 0.051 seconds. The peak log scores were 8.359 for FLOPs
and 24.075 for tensor bytes. The timing includes ordinary path searches
for batch layouts reached after the earlier failure point.

The retry subtracts the other estimated fit work from the available
overlap work. It preserves the configured optimizer on an affordable
path. Fast planning limits wider-prefix retries and gives the blocked
single-gate case a longer attempt. An exact partition search can retry
every interval against its own remaining budgets.

The broadened DMT, patching, and light-cone run passed 185 cases with one
skip. The final optimizer suite passed 73 cases, and a follow-up checked
the fit-inclusive retry and saved-path cost independently.
