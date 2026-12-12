# Gate-based DensityFit with Ising RZZ light cones

Use the exact symmetric Ising gate sequence on an open 4×4 square in snake
order. The step applies 16 onsite rotations, 24 nearest-neighbor RZZ gates,
and another 16 onsite rotations at $\Delta t=0.07$, $J=1$, and $h=1.05$.
Compare with an independently replayed dense state for the same 56 gates.

`CircuitLightCone` walks backward through the full schedule and keeps gates
intersecting the current support. With this gate order it retains 16–43
gates per patch. Of these, 6–24 are RZZ gates, with a median of 18.
`IsingLightCone` uses the commutation of the RZZ layer to retain only bonds
with an endpoint in the final patch. For all 52 connected three-site
patches, this retains 6–10 RZZ bonds per patch, with a median of 8. There
are 4–8 crossing bonds per patch. The MPS contraction uses one diagonal
factor per crossing bond. Internal bonds are accounted for by phases on
the open patch indices.

Configure the fitter with `local_slack=0.05`. Use the exact Ising panels
as `rdm_targets` and supply the complete gate list for a separate capped
global MPS replay. The specialized cone shares the fitter's 256-trial
Cotengra planner and persists its plan across evolution steps. The local
and global targets remain fixed while autodiff varies the candidate MPS.

## GPU verification

Two steps used a seed-52 normalized complex128 MPS at bond cap 16 on an
RTX A5000. Native JAX L-BFGS used up to 12 iterations at learning rate
0.5, and MMA used up to 24 objective evaluations. Direct global replay
applied all 56 gates with cap 32. Each dense reference used all 56 gates
on the input to the corresponding step.

| Step | Maximum RDM entry error | Replay fidelity to dense | Fit fidelity to dense | Fitted RDM error | RDM bound |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.33e-15 | 0.99698 | 0.95692 | 0.00024994 | 0.00027875 |
| 2 | 6.11e-16 | 0.99706 | 0.95396 | 0.00025133 | 0.00026108 |

The optimized states satisfied the RDM bound and stayed at bond cap 16.
The second light-cone call reused all 53 expressions and took 0.58 s. The
first call took 88.19 s including path search. The second fit reused its
compiled loss layout and took 4.13 s including global replay and MMA.
The 12 focused tests passed, including numerical state-gradient checks
for Torch and JAX and dense checks for forward and adjoint gate replay.
