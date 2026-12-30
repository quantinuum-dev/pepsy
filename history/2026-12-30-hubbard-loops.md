# 2026-12-30 · Hubbard perimeter and short-walk corrections

Branch `develop`, baseline `43b78b43`. This was the initial uncommitted
handoff for the [combined CCS change](2026-12-30-fermionic-mps.md).

The user requested further fermionic CCS work. The [example](../examples/ccs_hubbard_loops.py)
adds missing rectangular regions to F4 and evaluates the eight- and nine-site
connected contributions in Appendix D for the 6×6 lattice. The
[evidence note](../docs/development/notes/2026-12-30-hubbard-loops.md)
records the perimeter interpretation, measured changes and scope. The
4×4 error at $Jt=1.2$ agrees with Table I using archived F4 and full
readouts. The 6×6 corrections were computed separately from the F4 run.

The [loop tests](../tests/test_ccs_hubbard_loops.py), Hubbard interop
and fermionic core tests had 33 passes and one skipped Torch PEPS check
in the selected environment. The Ruff executable on PATH checked `src`,
`tests` and the new example. The Python Ruff module was unavailable.
This work did not run the full suite.
