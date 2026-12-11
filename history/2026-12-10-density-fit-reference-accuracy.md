# 2026-12-10 — Check DensityFit reference accuracy

- Scope — Measure the $4\chi$ gate-replay approximation and report
  cap sensitivity from DensityFit.
- Branch and baseline — `develop` at `e6482d1` with the capped-target
  implementation already in the working tree.
- Commit status — Working tree.

`DensityFit.run(..., reference_check_max_bond=8 * chi, return_info=True)`
can check a larger cap when `reference_rdms=True`. The report gives the
infidelity, mean squared RDM difference, worst patch, and realized ranks.
The primary replay and the fit use the original reference cap.

[Exact one-block checks](../docs/development/notes/2026-12-10-density-fit-reference-accuracy.md)
used saved 4×4 and 5×5 periodic Ising inputs. The 5×5 bond-16 replay at
$t|J|=2$ shows a substantial difference between the bond-64 and bond-128
targets. The integrated DensityFit report reproduced both reference
differences across all 475 connected four-site patches.

The DensityFit target, public API, and package layout suites passed 132
tests. Three JAX CUDA cases were skipped under the CPU JAX setting. A
separate JAX gradient fit on CPU passed with the cap check enabled. Ruff
and the Git whitespace check passed.
