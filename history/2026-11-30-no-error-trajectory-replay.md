# 2026-11-30 — No-error Pauli trajectory replay

- Scope: fix the Pepsy trajectory behavior exposed by the user's 4×4 ITF
  finite-bond ZNE study in `pepsy_examples`.
- Branch / baseline: `develop`, `1e7e3d1` (behind upstream by one commit at
  start of task).
- Commit status: working-tree edits only; nothing staged or published.

## Finding and change

The built-in `pauli_channel2` no-error outcome selected an explicit
$I\otimes I$ matrix. For the 4×4 Strang circuit at $s=20,\chi=8$, applying
those identity gates changed $\langle Z_{\mathrm{tot}}^2\rangle/N^2$ from
`0.3013567` on the clean stream to `0.2822926` on a zero-fault trajectory.
Splitting the clean stream at each two-qubit gate without the identities kept
`0.3013567`, isolating the issue to the identity updates. The truncated MPS
is not invariant under an unnecessary two-site identity compression.

`src/pepsy/optimizers/noise.py` now records exact NumPy identity outcomes of
fixed mixtures without applying or retaining a gate. Independent and
coalesced replay, plus concrete sampled streams, use the same rule. The
API noise guide and changelog describe it. The 4×4 analyzer separately checks
that no-error trajectories match the deterministic clean control.

## Validation

- Focused Pepsy noise tests excluding unrelated tree/backend cases:
  **90 passed, 46 deselected**.
- Importance-sampling and density-reference selection: **8 passed,
  17 deselected**.
- `ruff check src tests` and `git diff --check` passed.
- A CPU Torch complex128 4×4, $s=20$ no-error smoke run at
  $\chi=8,32,128$ matched each clean result across five nominal rates.
- The broader trajectory selection was attempted but had unrelated local
  tree `numpy.stop_gradient` and optional CUDA/CuPy backend failures; no
  full-suite success is claimed.

## Corrected study outcome

The completed 512-trajectory-per-rate ZNE sweep is under
`pepsy_examples/experiments/mps_magnetization/benchmark/zne_4x4/runs/s4_cb_noop_batches/`.
The analysis rejects any zero-fault branch that differs from its clean
control. At $s=20$, the corrected $(\alpha=1,10)$ two-point ZNE bias relative
to the same-cap clean result is $-1.10\%$ at $\chi=8$, $+0.38\%$ at
$\chi=32$, and $-0.13\%$ at exact $\chi=128$. The old
`s4_cb_unscaled_batches` finite-$\chi$ fit is invalid as a
physical-noise-response comparison and is retained only as diagnostic data.
