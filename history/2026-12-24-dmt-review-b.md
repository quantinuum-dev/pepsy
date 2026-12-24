# 24 December 2026 — Second review of adaptive DMT

Reviewed the [unstaged changes](2026-12-24-dmt-review.md) on `develop`
at `d361b020`. This pass adds only this record. No implementation or
test changes, staging, commit or push. Both observations below reproduce
on the original commit and remain open.

## Unresolved pivot during tier selection

Construct a four-site `PauliMPO.from_terms` with strings `abba` for all
`a,b` in `IXYZ`, indexed by `i,j` from zero. Divide all coefficients by 16.
Before division use `[1, .004, .003, 1e-10][j]` for `i == 0` and
`.02 + .001 * (4*i + j)` otherwise. The minimum density eigenvalue is
0.0511875. Apply the identity on (1, 2) with `max_bond=6`, `min_cover`,
mandatory (0, 1) and both contiguous triples in a single optional tier.

The [Schur solver](../src/pepsy/operators/_dmt_refine.py) declines an
unresolved pivot. The conservative seed costs eight. With no seed the
[driver](../src/pepsy/operators/_pauli_dmt.py) records a budget rejection
of eight and drops the optional triples. Their Frobenius errors are
0.001768 each. Retaining just the four terms with `a == I` has rank four
at the cut and matches both triples within 2e−17 by direct partial trace.
With cap eight and a 25% reserve the rejection is instead labeled
`reserve`. Distinguish unresolved rank from a measured cost when no
validated seed is available. Keep the safe seed when it fits.

## Complex single-precision scaling

Repeat the `complex64` core `[.5, 0, 0, .1]` of shape (1, 1, 4) on
132 sites. Use `pauli_weight=.2`, `max_bond=8`, sample (0, 1) every gate
and apply one identity transfer core at site zero. On NumPy the center
is finite with norm 2.445e−39 in double precision. Complex division
by its maximum magnitude overflows in `_norm`. A temporary high-precision
norm probe then found the same division issue in `_region_trace_data`.
Float32 and complex128 finished the transfer. Check complex scaling in
the panel and [purity](../src/pepsy/operators/_pauli_dmt_sampling.py)
paths together.

## Checks

531 focused CPU tests passed for DMT, MPS and PEPS. An independent
augmenting-path matching check on 300 random inventories with seed 101
confirmed complete minimum covers for both tie directions in all 600
cases, using local dimensions two through five. This pass did not rerun
the full suite or test GPUs.
