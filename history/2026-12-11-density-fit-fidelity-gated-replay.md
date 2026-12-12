# 2026-12-11 — DensityFit fidelity-gated replay

- Scope covered the fidelity-triggered MPS-to-DensityFit switch, stable
  optimization layouts, and the 6×6 CUDA BCH3 benchmark. Branch `develop`
  started at `067267c`. Changes are in the working tree.
- A caller starts the fast path with `mps_cumulative_fidelity=1.0` and
  carries the result across applications. Bond-capped DMRG replay remains
  active above the cumulative fidelity floor of 0.9995 and at local
  fidelity 0.9999 or higher. A rejected trial is replayed by DensityFit
  from the last accepted state.
- The supplied-MPO path uses an SRC seed, three one-site DMRG sweeps,
  and normalized fidelity against the layered MPO target. Legacy Quimb
  builds use a NumPy SRC seed and move the seed back to the working device.
- The [benchmark runner](../examples/density_fit_adaptive_bch3.py) uses
  fixed bond profiles and tensor order. The first full application tried
  three gates at bond 16 before switching at gate index 44. The second
  and all subsequent RDM fits reused the first compiled layout. The
  A5000 run completed all 22 applications and 22 audits. The median warm
  runtime was 59.39 s per application excluding the audit.
- The CPU DensityFit suite passed 199 tests with three CUDA-only cases
  skipped. Thirty-two MPS sub-MPO regression cases passed. Supplied-MPO
  smoke checks passed with CUDA JAX and CPU Torch. See the
  [6×6 report](../docs/development/notes/2026-12-11-density-fit-adaptive-bch3-6x6.md).
