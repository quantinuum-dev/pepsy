# 2026-12-21 — Fusion-path reuse in batched charge replay

- Scope covers the batched U(1) × U(1) Hubbard slowdown, Torch and JAX
  profiling, and a backend-independent replay refinement.
- Baseline `48d6f09f` on `develop`.
- Workload and original CUDA timings are in the
  [periodic Hubbard benchmark](2026-12-21-hubbard-u1u1-torch-cuda.md).

## Replay change

The original batched mode opened the union of up to four physical sites and
applied each gate separately. This reduced index reshuffling while increasing
the number of charge blocks visited by each gate. At eight sites, both
modes applied 56 gates. The four-site windows fed 21,990 state blocks into
those contractions, compared with 9,600 for the two-site windows. NumPy
reproduced the same block counts and the slower four-site replay.

The batched mode now folds branches outside the next gate's support before
unfusing new paths. Shared paths stay open across consecutive gates. The
final state returns to its single fused index. The eight-site workload uses
9,600 contraction input blocks with the new layout. It performs 61 unfuse
operations, compared with 132 for `exact-charge` and 88 for the original
batched mode. These counts exclude the initial MPS contraction.

## Environment

The CUDA tests use the RTX A5000 with Torch `2.14.1+cu126` and JAX
`0.11.2`. The Symmray, Quimb, Autoray and Cotengra versions are `0.5.0`,
`1.15.0`, `0.8.4` and `0.8.5.dev2+g6d7f7578b`, respectively.
Replay uses complex128 throughout.

The probe ran `torch.compile(fullgraph=True)` on a four-site circuit with
dynamic gate blocks. Dynamo stopped at the Cython `valmap` call in Quimb's
network copy during optimizer construction.

## Torch CUDA replay

Timing synchronizes CUDA before and after replay, with gate construction
and reference checks outside the interval. Six- and eight-site timings
are medians of three runs per path. Twelve sites uses one synchronized,
instrumented run per path.

| Sites | Original batch | Shared paths | State-vector error with shared paths |
| ---: | ---: | ---: | ---: |
| 6 | 0.358 s | 0.114 s | $6.67\times10^{-16}$ |
| 8 | 0.931 s | 0.419 s | $7.22\times10^{-16}$ |
| 12 | 48.94 s | 7.05 s | $1.20\times10^{-15}$ |

At eight sites, incremental peak Torch CUDA allocation fell from 1.40 MiB
to 0.61 MiB. The `exact-charge` control took 0.489 s and peaked at 0.80 MiB.
At 12 sites the original batch, shared paths, and `exact-charge` visited
929,305, 103,898 and 124,034 incoming state blocks, respectively.
`exact-charge` took 8.71 s. Peak allocation fell from 62.93 MiB to
49.53 MiB after path reuse.

## JAX CUDA compilation

Whole-circuit JIT used a fixed initial state and gate schedule with dynamic
numerical gate blocks. The six-site original batch lowered to 9.35 MB of
StableHLO text. The cold run was stopped after about two minutes including
startup and tracing. The refined path lowered to 2.58 MB.

On a four-site, one-step circuit, the original and refined paths took
1.25 s and 0.65 s to trace and compile. Warm execution took 0.67 ms and
0.49 ms, respectively, using medians of seven synchronized runs. Both
compiled results agreed with the NumPy block calculation to
$6.3\times10^{-17}$ in maximum amplitude error. Changing a gate payload
changed the output while reusing the same executable.

On the refined six-site, two-step circuit, tracing took 1.66 s and
compilation took 25.41 s. Warm replay took 2.28 ms, with a maximum amplitude
difference of $7.02\times10^{-16}$ from NumPy. The same refined circuit
took 114 ms in eager Torch CUDA. At those measured rates, compilation
amortizes after about 240 replays of the fixed schedule.

## Validation

The packed and native exact tests include U1, U1U1, Z2, cyclic
input, nonadjacent gates, projected readout, and Torch and JAX derivatives.
The new test checks that each gate receives the expected indices from the
partially opened fusion tree, that fewer fusions are needed, and that the
repacked vector agrees with `exact-charge`.

The three-file CPU selection finished with 190 passing tests, six
device skips, and one sub-MPO assertion failure.
`test_mps_optimizer_submpo_method_and_optimize_are_forwarded` also fails on
the unchanged baseline in the same environment.
The two exact suites alone passed 44 tests with six device skips.
The CUDA Torch seam-flux gradient matched the independent finite difference
within $1.33\times10^{-12}$. The CUDA JAX jitted-gradient regression passed.
Ruff, the skill catalog, and the diff whitespace check passed.
