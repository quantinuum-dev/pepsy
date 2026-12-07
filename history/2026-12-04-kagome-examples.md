# 2026-12-04 — Kagome J1-J2 downstream baseline

- Scope: user requested a clear folder/notebook in sibling Pepsy Examples for
  kagome J1-J2 ground-state or thermal physics using Quimb geometry and Pepsy.
- Branch / baseline: Pepsy `develop` / `a47349d8`; Pepsy Examples `main` /
  `8e1f8b6`.
- Commit status: working-tree edits only; nothing staged, committed or pushed.

## Changes

- Added the [downstream workflow](../../pepsy_examples/experiments/kagome/README.md),
  notebook, local model helpers and three focused checks. Updated examples
  navigation. Pepsy implementation remains unchanged.
- Quimb nearest-neighbor kagome graph plus geometric distance-sqrt(3) J2 bonds;
  open cell boundaries, explicit snake order, S=sigma/2 convention.
- Native U1 SymDMRG2 ground state from a product state with a bond ramp and
  density-matrix mixer; independent sparse fixed-sector ED reference.
- Separate six-spin full-ensemble thermal ED; optional GibbsMps capability gate.
  No quantum-device preparation, real-time spectrum or large job was added.
- Preserved pre-existing deleted magnetization notebooks in the examples tree.

## Validation and findings

- Used the device-local `genpy` environment and local Pepsy source. Versions:
  Pepsy 0.6.0, Quimb 1.15.0, Symmray 0.4.1.dev15+g0374aaa3c.
- Default notebook executed successfully under `/tmp/pepsy_examples_executed/`;
  three figures inspected. Jupyter needed permission for local loopback ports.
- Twelve-spin ground state at J1=1, J2=0.1: chi=64, ten completed sweeps,
  DMRG E=-4.695908222070, ED E=-4.695908222149, total error 7.93e-11.
- Three focused tests passed; Ruff, notebook schema/compilation, local links and
  whitespace checks passed. No Pepsy numerical full suite was run.
- When comparing a native symmetric MPO to lexicographic ED, densify its local
  tensors before fusing the physical legs: Symmray fused indices order by charge.
- Installed Quimb has no `LocalHamGen.get_trotter_gates`; optional GibbsMps
  preparation skipped explicitly. Its nonzero-beta branch remains unverified in
  this environment. No dependency or installed-library modifications were made.

## Limits

Finite open patches establish model/API baselines, not thermodynamic spin-liquid
physics. Wider systems need bond/size/initialization convergence. The tiny-cluster
energy-to-beta curve does not calibrate an arbitrary larger prepared state.

## Follow-up — larger accuracy studies

- User requested larger U1 MPS DMRG and thermal accuracy checks, plus runnable
  Python and Markdown in the same examples folder. Added standalone DMRG,
  thermal, stochastic-reference and plotting runners; extended local helpers
  and updated the notebook. See the measured
  [accuracy report](../../pepsy_examples/experiments/kagome/ACCURACY.md).
- Tested 18/24/36-spin U1 DMRG through chi=512, with two product patterns on
  the larger sizes. Direct-sector ED validates the 18-spin energy, fidelity
  and variance; its final energy error is 1.35e-12. The 36-spin chi=512 run
  remains unconverged in chi/correlations and has `converged=False` at 40
  sweeps; the report preserves this rather than inferring exact accuracy.
- Thermal MPS now runs with explicit second-order gates through public Pepsy
  Bell/MpsOptimizer APIs, independently of the missing GibbsMps scheduler.
  Thermal tensors are dense float64, not U1. Full-ensemble Sz-block ED through
  12 spins validates energy/log-Z/thermodynamic entropy. At beta=1 and chi=256,
  delta-beta=0.05, the 12-spin energy error is 1.43e-6 per site.
- A direct-replay 12-spin chi=128 case violated log Z >= N log(2) and produced
  a negative entropy estimate. A different-cutoff probe also failed. Rejected
  rows remain in runtime JSON; the example uses validated swap replay and now
  checks the partition-function bound. Root cause remains unisolated; no core
  implementation or installed package was changed.
- At 18 spins, independent full-Hilbert stochastic trace (64 and 256 probes,
  separate seeds) quantifies thermal MPS bias. The chi=256, delta-beta=0.1
  energy bias is +0.001186 +/- 0.0000625 per spin at beta=1. An additional
  expensive 18-spin fine-step case was stopped; its absence is explicit in
  report/JSON. No uncompleted case is presented as validated.
- Eight focused tests passed. Updated notebook executed under /tmp including
  its thermal MPS section. Ruff, compilation/schema, local links and whitespace
  checks passed; figures were visually checked. No full Pepsy suite was run.
- All changes remain uncommitted. Existing unrelated examples deletions were
  preserved. Runtime data/figures live under /tmp/pepsy_examples_runs/.

## Publication follow-up, 2026-12-07

- Published the example and its navigation links in [Pepsy Examples
  `7d47ed6`](https://github.com/rezaquant/pepsy_examples/commit/7d47ed6c186fb568694995cee0f311687ab38eae)
  on `main`, after fast-forwarding both checkouts. Upstream already contained
  the magnetization notebook moves, so the Kagome commit contains no changes
  to those notebooks.
- Reran the eight focused Kagome tests against Pepsy `dfbd93f9` in `genpy`.
  Ruff, notebook schema and syntax, local links, and whitespace checks passed.
