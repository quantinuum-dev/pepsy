# 2026-12-09 — Joint DMRG sweeps for DensityFit

- Scope — Add a one-site weighted RDM and global-overlap solver for gate and MPO evolution of a pure MPS.
- Branch and baseline — `develop` at `b27f9de`, with existing DensityFit edits.
- Commit status — working-tree edits.

`solver="dmrg"` uses the existing initialization and target preparation.
It reuses patch half environments and caches a mixed overlap environment
on each side of the canonical center. Projected updates use the weighted
overlap and patches containing the active site. Every accepted sweep must
decrease or preserve the full weighted objective. Rejected sweeps retry
with smaller steps and leave the last accepted state intact.
[DensityFit API](../docs/api/fitting/local.md#joint-dmrg-style-sweeps-for-pure-mpss)

Dense checks cover layered MPOs, independent references, gate targets,
cached overlaps in both directions, competing objective weights, and
rollback. Torch CPU and CuPy CUDA gates and MPOs retained the input backend
and reduced the weighted loss. The CuPy probes covered both complex precisions.
The joint DensityFit CPU selection passed all 99 cases. The seven DMRG
regressions passed separately on the final test selection.

The saved 8×8 GPU fixture improved at both patch sizes, taking 110.9 s for
three-site patches and 356.1 s for four-site patches. The archived L-BFGS-B
runs reached lower losses in less time. See the
[benchmark note](../docs/development/notes/2026-12-09-density-fit-joint-dmrg.md).
