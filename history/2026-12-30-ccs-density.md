# 30 December 2026 — Independent Hubbard density width

The [density experiment](../docs/development/notes/2026-12-30-ccs-density.md)
extends the [mobile bath](2026-12-30-ccs-spin-bath.md) on develop at
`36e993c65b8bc78d399ed311f922dc019740772d`. Work is uncommitted.
The incremental patch in `store/ccs-density-20261230/` follows the
reviewed CCS and mobile bath patches. It excludes concurrent work.

- Added optional `density_width` to the overlap, spin bath and fixed
  hybrid trajectory methods. The example accepts `--density-width`.
  The original cover and a wider one share identical circuits. Native
  density-only regions skip the pair contraction. The returned raw
  results retain intersite covariances and original on-site doublons.
- On 16 sites the local spin RMSE fell from 0.001554 to 0.000749.
  Both hybrids exceeded the maximum error goal at step 16. On 60 sites
  the wider means agreed better with the same circuit at width 18 and
  worse with continuous TDVP. No automatic width selection or full-chain
  fallback was added. The remaining exact-chain maximum comes from
  long-range spin correlations.
- The CCS, API and layout selection passed 509 tests with 285 optional
  skips on py312-pepsy and 793 with one skip on py312-tensy. Nine
  Hubbard dynamics tests passed with pypdf on py312. An isolated
  application of all three patches passed 229 focused CPU tests with
  16 optional skips. Ruff, whitespace, both API snippets and the
  documented hybrid CLI with width 13 passed. The archive contains
  scoring and replay scripts plus the benchmark inputs and results.
