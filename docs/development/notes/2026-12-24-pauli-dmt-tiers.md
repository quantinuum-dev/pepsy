# Pauli DMT sampling, region caching and strict tiers

24 December 2026 · Working tree on `develop` at `b64217c6`

The [API guide](../../api/optimizers/pauli_dmt.md#sample-physical-density-matrices)
describes the new driver options. This implements the sampling, support grouping
and projection-cache proposals in the [earlier review](2026-12-24-real-pauli-dmt-review.md).
The [upstream audit](2026-12-24-real-pauli-dmt-review.md#validation-scope)
and CPU environment are unchanged. No backend dispatch or dependency changes
were needed. The diagonal SVD shortcut from the review remains deferred.

## Implementation

- **Physical diagnostics.** `track_overlap` performs the inexpensive per-split
  comparison at the common center. `rdm_check_every` samples successful gates.
  A transfer with many splits gets one comparison with its exact post-transfer
  target. `diagnostic_regions` is independent of protection. In weighted storage
  the physical sample corrects each nonidentity leg. The physical purity
  contraction rescales both the center and double-layer environments. A
  protected physical observable uses the inverse weight as a covector.
- **Structural plans.** A nonempty support $S$ represents
  $(d-1)^{|S|}$ strings for a local alphabet of size $d$.
  Identical neighbors make selection of all or none optimal for a support.
  Use this multiplicity as the vertex capacity. A crossing edge costs one more
  than the cheaper whole side. Reconstruct only selected strings in the
  previous order, including ties and nonzero identity labels. Check sparse
  flow capacity before conversion. A single crossing uses the smaller side
  directly. Large multi-region inventories can still be exponential.
- **Projection cache.** Each workspace retains the latest immutable plan for
  each boundary, side and level. Actual patterns must match on reuse. Cores,
  numerical bases and trace environments follow their own invalidation rules.
- **Priority.** The mandatory inventory remains strict. Additional groups
  accumulate in order. A rank-budget exception retries the unchanged target
  at the next lower level. The active QR/LQ and lazy SVD can be reused across
  attempts. The projected bases depend on the selected group. The optional
  `tier_string_limit` uses the precomputed endpoint count to bypass oversized
  optional groups. It deliberately ignores numerical dependencies.
  A region protected at one cut can change at another cut.

## Checks and limitations

The [regressions](../../../tests/test_pauli_dmt_tiers.py) include dense
partial traces on a 2 × 3 lattice, weighted gates and observables, interval
rollback, one-site gates, nonpositive marginals, a tiny center, SVD reuse,
bounded projection caches and comparison with an exhaustive cover search.

The grouped solver matched ordered outputs of the earlier expanded graph for
600 randomized cases and every cut of five square-lattice cases. Four paired
builds of all 99 cuts of a 10 × 10 square with connected fours averaged 4.40 s
before and 0.277 s after grouping. A simulated warm traversal had 198 misses in
1,980 lookups with the 128-entry LRU and zero with workspace plans.
These are structural microbenchmarks. Gate evolution still pays for numerical
projections and matrix decompositions.

The 5 × 6 horizontal-wall comparison was stopped for later evaluation.
Two-step controls reproduced the saved observables at all three bond caps
within $10^{-15}$. An early version of the uncapped hierarchy at $\chi=48$
had trace-normalized purity 6.83 at step 30, confirmed by an independent
right-to-left QR contraction. The original strict triples had purity 0.785 at
that checkpoint. This is a warning against increasing protection solely
because the rank fits. No full-trajectory ranking follows from the pilot.
A paired replay from step 10 eliminated 206 SVD calls at $\chi=48$ and
returned bitwise-identical cores. Performance across complete trajectories
remains unverified.

## Follow-up review

With `region_selection="rank_aware"` the candidate cache used one slot per
bond across all protection levels. Falling back to a smaller inventory
evicted the plan that the next gate needed first. The workspace now keeps
candidate indices and projection plans separately for each level. A failed
budget check also precedes the per-split diagnostic QR and marginal scans.
The exact target is still available because tensor writeback happens last.

On the 2 × 3 regression, three adjacent gates at $\chi=10$ each tried
connected fours, triples and pairs. Plan construction dropped from nine
calls to three. All nine numerical projections still ran. Only the three
accepted pair splits required before-and-after verification scans.

On a separate weighted gate at $\alpha=0.375$, the accepted cores matched
bitwise with monitoring on and off. Sampled four-site errors agreed with
independent dense marginal differences within $2\times10^{-17}$. These
checks exercise local behavior. They do not rank the long trajectories.
