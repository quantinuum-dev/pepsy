# 2026-12-09 — DensityFit one-step cost and Ising checks

- Scope — analyze one MPS evolution step with an MPO or a 2D Ising gate list.
- Branch and baseline — `develop` around `9a2ed89`, with existing local edits.
- Commit status — working-tree analysis notes.

The [cost note](../docs/development/notes/2026-12-09-density-fit-step-cost.md)
derives the layered RDM and overlap costs and records Hilbert-order gate
checks. NumPy dense evolution agreed with all 816 periodic 4×4 Ising panels.
A smaller one-step fit measured actual value/gradient and Hessian-vector
counts, including the optional MPS reference. The focused selection passed
34 tests. The fit implementation was inspected and exercised as supplied
by the working tree.
