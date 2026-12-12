# 2026-12-11 — DensityFit Ising gate light cone

- Scope covered pruning the 4×4 RZZ circuit and validating exact local
  targets plus full gate replay. Branch `develop` at baseline `fbfd1eb`
  used the MMA changes already in the working tree.
- The Ising light cone used 6–10 of the 24 RZZ bonds per three-site
  patch. Two GPU steps matched all 52 local target panels to dense replay
  within $1.4\times10^{-15}$ and used all 56 gates in the capped global
  replay. The second step reused all cone expressions and its compiled
  fit layout. See the [benchmark](../docs/development/notes/2026-12-11-density-fit-rzz-lightcone.md).
- Twelve selected light-cone and gate-replay tests passed. The combined
  route is documented in the API guide. This audit changed documentation
  in the working tree.
