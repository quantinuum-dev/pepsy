# 2026-12-13 — Connected four-site DMT replay on the 5×6 torus

- The 20-period quench started with Pepsy `develop` at `be1b214` and Pepsy Examples at `9b8002f`, using the existing working-tree DMT changes. The input, folded order, Δt = 0.25, and χ = 128 match the connected-triple and plaquette runs.
- An independent enumeration from the 60 archived bonds matched all 570 connected four-site regions. Their contained pairs cover 315 of 435 site pairs. The connected-triple inventory covers 180.
- The worker uses 24 pinned Torch CPU threads, complex128, the full MPO sandwich, optimized truncation with up to eight local ALS sweeps, and the baseline relaxed constraint policy with per-gate diagnostics.
- The [live run](../../pepsy_examples/DMT/store/dmt_5x6_pbc_ell4_chi128_cpu24_dt025_s20.lorkwphg/run.log) started as the local user service `pepsy-dmt-5x6-ell4-chi128-cpu24-lorkwphg`. Its period CSV compares the four observables with exact Strang and includes both earlier DMT values of Z². The MPO at $t=1.75$ is retained separately when period seven completes.
