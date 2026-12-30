# 2026-12-29 — MPS sampling and backend review

On `develop` from `42efbd4b`, the user requested completion, review and
commit of the outstanding MPS work. This commit addresses the ten
failures recorded in the [star review](2026-12-29-star-compression.md).
The [numerical note](../docs/development/notes/2026-12-29-mps-sampling-review.md)
records the spin convention, Torch synchronization boundary and JAX
dense norm comparison. The blocked simulator has a separate handoff.

An isolated checkout of this commit's files passed 336 backend, sampler,
tree, CPU QR and public interface checks. The two skips require Metal
and a second CUDA device. The shared BP, PEPS, boundary and DMT edits
remain outside this change. No push.
