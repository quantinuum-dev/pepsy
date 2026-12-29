# Persistent Pauli DMT on an open MPO

Use [`PauliDMT`](../../../../docs/api/optimizers/pauli_dmt.md) for repeated
one- and two-qubit gates or precompiled transfers. The options below belong
to this driver. Check the corresponding adapter before proposing them for
ordinary MPO replay or standalone compression.

## Choose the measurement

| Question | Control and evidence | Cost and scope |
| --- | --- | --- |
| How much did this split change the target? | `track_overlap=True` gives `squared_hs_overlap` and `global_hs_error` on each bond | Canonical center and returned factors only |
| What did the entire interval compression change? | `measure_errors=True` gives the complete `global_hs_error` plus peak and RMS protected RDM errors | Additional contractions against the post-transfer target |
| Did compression change an unprotected region? | `rdm_check_every=k` with `diagnostic_regions`, then `report.rdm_samples` | Trace-one physical RDM errors on the sampled gates |
| Is the result locally physical? | Inspect `sample.trace`, `sample.purity` and `sample.min_eigenvalues` | A resolved negative eigenvalue or purity above one flags a problem. Passing checks cannot certify positivity |
| Were protected constraints respected? | `check_regions=True` with `preservation_check="raise"` | Full checks for the selected regions. Keep the fast defaults for a cost comparison unless auditing |

An adjacent `apply_gate` returns a bond report. Single-site and distant
gates automatically compile in operand order and return a full report.
Reuse `compile_gate` results for repeated fixed maps or pass an ordered
[gate stream](../../../../docs/api/optimizers/pauli_dmt.md#replay-a-gate-stream)
to `PauliDMT` and call `run(steps=k)`. Check
[RZZ and the transfer rank](../../../../docs/api/optimizers/pauli_dmt.md#dense-gates-on-distant-sites)
separately from the state bond cap. `apply_transfer_mpo` returns
the full report and counts once, even for a one-site or multi-split transfer.
`evolve` counts each constituent gate and retains the final timestep.
Record samples as reports arrive. Pair each error and eigenvalue with
`sample.regions` in the returned order. Failed intervals roll back their
samples and overlap totals. A failed evolution can retain completed gates.

DMT can change the norm in either direction. Use the actual normalized
inner product at the canonical center. `hs_overlap_product` accumulates
squared compression overlaps. It does not give the final state fidelity.
`hs_error_sum` bounds the final HS distance only for the same initial state
and matching isometric evolution in the measured metric, up to roundoff.
An immediate compression error excludes earlier trajectory errors.

## Check the Pauli basis before interpreting numbers

- Leave `pauli_weight=1` for raw coefficients. Set `pauli_weight=alpha`
  only if the supplied state already contains a factor $\alpha$ on every
  nonidentity leg. `state` retains this representation. `physical_state`
  undoes it and loses the weighted gauge certificate.
- Supply ordinary unitaries, Hamiltonians and physical observables.
  Explicit transfer MPOs must already use the storage basis, with each
  local map transformed by $S T S^{-1}$ for $S=\mathrm{diag}(1,\alpha,\alpha,\alpha)$.
- Center overlap and `measure_errors` retain the storage metric. Density
  samples undo the weights. Weighted physical purity requires a double-layer
  sweep at each sampled gate. Use a few small diagnostic regions because
  eigendecomposition grows exponentially in region size.

## Protect and cache by cut

1. Map physical neighborhoods to the current MPO storage positions. Supply
   explicit regions for irregular graphs. The protection inventory does
   not define the physical gate stream.
2. Put essential constraints in `regions` and optional groups in
   `region_tiers` in decreasing priority. Use strict mode. A protected-rank
   failure retries the unchanged target with fewer groups. Propagate
   numerical failures and mandatory budget errors. Never silently relax.
3. Read `bond.protection_tier` as the number of included optional groups.
   Zero retains the mandatory group. `None` means tiers were disabled.
   For multi-split transfers the minimum retained level is common to all cuts.
   An interval with no splits has no tier decisions.
4. `tier_string_limit` counts both trace columns and applies only to
   preplanned optional `smallest` or `min_cover` groups. A conservative
   string count can exceed the numerical rank. Keep it separate from `max_bond`.
5. `tier_reserve_fraction` sets a ceiling on the rank charged to optional
   protection. Round the reserved capacity up. Leave the full bond cap
   available for compression. Schur counts the shared pivot once and charges
   both independent off-diagonal blocks. Protected SVD charges both bases.
   Report `tier_rejections` and any mandatory `reserve_shortfall`. An exact
   pass may have no measured rank cost.
6. Cache immutable plans by geometry, cut, side and tier. For `rank_aware`,
   cache candidate indices but recompute their projections and scores.
   Invalidate numerical environments on tensor or gauge changes. Reuse a
   target decomposition only inside retries of the same split.

## Compare 2D orders

Use `pepsy.operators.plan_dmt_layout` with logical regions, actual
`gate_supports` in order with repetitions, and `site_coords` for holes.
Compare `over_budget_splits` by level, `total_splits` and `peak_strings`.
The counts estimate static pressure. Check the live `protected_rank_cost`
and `residual_rank_budget` on representative gates. A cheaper layout can
still change approximation error.

Construct the initial state in `plan.site_order`. Keep directed gate
operands in order, rebuild transfer MPOs, and map measurements and
observables too. Never shuffle the cores of an entangled state. Verify the
inverse map with a nonsymmetric gate and a dense logical reference.

## Verify a change

Use a small lossy case before any requested large run. Compare independent
dense marginals after the exact gate and after compression. Exercise a
rejected tier, an accepted fallback, and a failed interval. Check that
monitoring leaves the accepted state unchanged. For cache edits count
both plan builds and live vector evaluations across repeated cuts.

```bash
python -m pytest -q -o addopts='' tests/test_pauli_dmt_overlap.py tests/test_pauli_dmt_tiers.py tests/test_dmt_planning_cache.py
python -m pytest -q -o addopts='' tests/test_pauli_dmt_reserve.py tests/test_pauli_dmt_layout.py
```

For trajectories, match gate order, storage mapping, weighting, cutoff,
bond cap and reference time window. Separate plan construction, evolution
and diagnostic cost. Report any physicality warnings alongside observables.
