# Density norm guard on the 5×6 Ising torus

The exact unitary sandwich preserves the trace and Frobenius norm. In
the unguarded χ = 64 replay, the Schur completion at gate 75, bond 20
raised the canonical Frobenius norm from 1.13 to 3.28. Its protected pivot
had condition number about $6.4\times10^4$. The trace stayed at one to
roundoff. Normalizing the same incoming MPO to trace one reproduced
the growth.

`MpoOptimizer.apply_mpo_sandwich` automatically guards trace-one density
targets. It checks the trace of the post-gate target and the final MPO.
At a cut, the non-isometric center factor gives the global MPO
Hilbert–Schmidt norm after accounting for the stored MPO exponent.
The guard filters candidates against $1+\epsilon$, with a dtype-
and size-dependent roundoff allowance. Strict mode requires a
protected split. In relaxed mode a norm-driven retry slices the
existing Schmidt spectrum for the unweighted seed and marks the
trace-preserving retry in the bond report.

Both runs below use Torch complex128, χ = 64, the 30 periodic
plaquettes, optimized truncation, zero residual cutoff, and relaxed
constraints. Each replays the same 120 gates from the intermediate
product-state quench through $t|J|=0.25$. The four CPU threads were
pinned. The guarded replay used the default and blocked array
conversions and SciPy SVD.

| Measurement | Original | Guarded |
| --- | ---: | ---: |
| Peak Frobenius norm | 413.51 | 1.000000000000004 |
| Final Frobenius norm | 212.96 | 0.998013 |
| Peak post-gate HS error | 420.91 | 0.12588 |
| Peak post-gate plaquette RDM error | 0.09893 | 0.00715 |
| Final $\langle M_Z^2\rangle$ | 0.548335 | 0.548909 |

The archived exact $\langle M_Z^2\rangle$ is 0.54877936.
The guarded run used 13 norm-driven relaxed splits. Independent
wraparound-gate checks matched its reported plaquette distances within
$4\times10^{-16}$ and its squared HS distances within $6\times10^{-15}$.
The Frobenius bound is a necessary physicality check. Testing positivity
requires stronger information.

For guard overhead, 24 paired calls on two pinned CPU threads alternated
between the default and an explicit opt-out, on identical incoming MPOs.
All calls included error reporting.

| Gate | χ | Guard off (ms) | Default (ms) | SVD calls, off / default |
| --- | ---: | ---: | ---: | ---: |
| Fitting 30-site gate | 64 | 743.3 | 749.9 | 0 / 0 |
| Lossy eight-site gate | 2 | 57.0 | 59.7 | 38 / 37 |
