# 2026-12-18 — CMI batches and JAX compilation

- Scope — make fixed-cover CMI sweeps batchable, keep marginal arithmetic on
  device, and validate JAX transformations on the workspace GPU.
- Branch and baseline — `develop` at `2c0c1a6`. Changes are uncommitted.

`PatchContract.contract_batch` accepts aligned dense CMI networks. It pins the
batch index in both marginal groups and reuses the existing native mapped
contraction cache for Torch and JAX. The lane index remains one index when
both the carried frontier and the next patch have multiple occurrences of
it. Sliced paths still run one lane at a time. Explicit group covers,
nonnegative support factors, and per-network scalar exponents are supported.

The shared CMI sweep keeps conditional factors and validity reductions on the
input device. Default validation checks the tensor values and reads back a
scalar. `validate_cmi=False` allows an enclosing JAX transform on a fixed
cover when the caller has validated the inputs and supports. Adaptive cover
selection scores probes on the backend and chooses each batch member's cover
independently in eager mode. See the [patch API](../docs/api/boundary/sweeps.md).

The minimum lane-separation regression uses several column cuts. A check with
only one compressed frontier would miss the case where Quimb sees the lane
index as internal in both the incoming factors and an absorbed patch.
Focused checks also exercise open outputs, support conditioning, slicing,
adaptive cover disagreement between lanes, and gradients through fixed covers.

## Validation and GPU timings

- Quimb 1.16.0 and Symmray 0.5.0. The patch, cluster patch, public API, and
  layout selection passed 108 tests with 22 optional skips.
- Quimb 1.15.0 with Torch and JAX on CPU. The patch suite passed 39 tests
  with 18 optional skips.
- JAX 0.11.2 on an NVIDIA RTX A5000. Three targeted GPU tests passed,
  including a multi-cut batch, gradients, and outer compilation.
- Ruff and `git diff --check` passed.

Timings are milliseconds per 16 positive float32 single-layer networks,
with bond dimension 3 and four shared cut bonds, on the RTX A5000. The
benchmark synchronizes every result and uses JAX's highest matmul precision.
All routes agree within 2e-5 relative. At default GPU precision, different
matmul layouts differed by about 6e-5 in the initial 6×6 comparison.

| Grid | Serial eager | Checked eager batch | Whole batch JIT | JIT of vmap | First JIT of vmap call |
| --- | ---: | ---: | ---: | ---: | ---: |
| 6×6 | 921 | 68.2 | 2.45 | 2.45 | 558 |
| 10×10 | 1,690 | 130 | 3.35 | 3.32 | 2,072 |

The timed routes reuse cached plans. The first call for the explicitly
compiled function includes its compilation and execution after the earlier
routes prepared the contraction geometry. The script and raw results are
in `/tmp/pepsy-cmi-jax-20261218/`.
