# Reusing compiled DensityFit work across steps

Native JAX L-BFGS previously compiled the initial value-and-gradient call
and the line-search scan on every fit. It now caches both for a stable loss
function and compatible inputs and solver options. Target arrays, loss
weights, and the outer step budget are runtime inputs. Each fit starts
with fresh optimizer state. DensityFit remembers four recent tensor
layouts so an adaptive batch can revisit a previous rank profile.

The compiled scan and initial derivative are separate programs. Native
JAX L-BFGS compiles its JAX-backed target and candidate readouts on the
first fit. Different tensor shapes, dtypes, device placement, or static
solver settings can require a new compiled program.
[JAX JIT caching](https://docs.jax.dev/en/latest/201/jit.html)

## Repeated JAX fits on CPU

Use one eight-site complex128 MPS of rank 2, seeded with 47, and three
rank-3 MPS references seeded with 49, 50, and 51. Fit patches `(1, 2)`,
`(3, 4)`, and `(5, 6)` with the same `DensityFit`, greedy Cotengra plans,
unit global and patch weights, and the previous-state initializer. Use
two L-BFGS steps, `scan_steps=2`, and at most four line-search trials.

| Fit | Previous time | Cached time | Final weighted loss |
| --- | ---: | ---: | ---: |
| First reference | 12.82 s | 11.47 s | 1.56573805563772 |
| Second reference | 10.13 s | 1.16 s | 1.46295724095409 |
| Third reference | 9.18 s | 0.026 s | 0.90413408232155 |

JAX compilation logs show two checked solver compilations per fit in
the baseline and two total with reuse. In this initial benchmark, the
second cached fit compiled the diagnostic readouts and the third reused
both solver and readout code. The follow-up compiles diagnostics on the
first fit.
Each reference produces its own initial and final loss, and the before
and after losses agree to roundoff. These timings are one CPU trial.

An additional run used reference ranks 3, 2, 3, and 2 in order. Each
rank compiled its solver on the first visit. Returning to either rank
reused that solver with a fresh reference.

## First-fit readout compilation

A follow-up reused one native JAX L-BFGS fitter for three seven-site
evolution steps with different rank-2 MPOs, observable values, and loss
weights. Each fitted MPS seeded the next step. On CPU, the first step
took 8.53 s and the next steps took 46 ms and 45 ms. The solver's initial
derivative and scan, target readout, and candidate readout each compiled
once in that run. Changing the iteration budget from two steps to one
and back to two used the same programs. The third step matched a fresh
fit, and dense partial traces and expectations matched all three losses.

A separate four-site JAX CUDA check used different complex64 input MPOs
for two steps of the same fitter. The working and output dtype was
complex128. The first step took 12.97 s, and the second took 0.182 s with
a hit in the solver program cache.

## Default Torch reuse

Torch L-BFGS caches Autoray's compiled contraction program per layout.
The cached program accepts fresh targets and weights, preparing each
target-only intermediate once per fit. The unconstrained solve shares
the candidate program with loss diagnostics.

Seven two-step CPU fits used a fixed rank-2 candidate on a snake-ordered
4×4 grid, 24 edge patches, and different references of rank 3 or 2.
Greedy Cotengra paths were used in both runs. The same fitter processed
the rank sequence 3, 3, 2, 3, 2, 3, 3 with changing patch weights. Caching
reduced the number of traces from seven to two. All seven initial and
final losses agreed to roundoff. The median wall time of the five fits
that revisited an existing layout was 0.399 s before and 0.355 s after.

## Torch CPU compiler prototype

Direct `torch.compile(fullgraph=True)`
could not capture Autoray's Python `exec` call. Capturing the tensor
operations as a Torch FX graph first allowed Inductor to compile them.
The prototype takes the target tensors as arguments. A second reference
with the same layout produced a fresh value and gradient without triggering
a recompilation in Torch's logs. [Torch compiler guards](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/compile/programming_model.recompilation.html)

On the eight-site complex128 case with three patches, cold FX capture,
compilation, and the first value-and-gradient call took 32.40 s. Warm
cost and gradient were 8.09 ms compared with 9.42 ms for the Autoray
trace. The measured savings would take roughly 24,000 same-layout
evaluations to recover the cold time. The prototype remains a benchmark.
GPU compilation and timing were outside this CPU measurement.
