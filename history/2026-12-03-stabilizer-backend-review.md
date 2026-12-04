# 2026-12-03 — Stabilizer backend and scaling review

Reviewed `0b16917` on `develop` against the stabilizer and Torch linalg
contracts. The [active-width benchmark](2026-12-03-clifft-mps-active-width.md)
shows the regime with large active width and small coefficient-MPS bond.

## Backend corrections

- With Torch 2.14.1+cu126 on CPU, a finite complex matrix from the
  cultivation probe raised `torch.linalg.LinAlgError` before the original
  SVD retry. A single retry inside the same driver reconstructed it to
  $1.1\times10^{-16}$ maximum absolute error.
- One scale for an entire batch lost the subnormal member when another
  member had very large entries. Recovery now selects a power of two per
  matrix and leaves the scale of already finite batch members at one.
  Complex64 and complex128 QR coverage checks both reconstruction and
  orthogonality. The Quimb phase fallback uses the largest real or imaginary
  component to select a safe scale only for extreme finite pivots.
- Automatic native setup uses `TorchLinalgConfig` and preserves explicit
  linalg registrations. The SRC capability check gets one coefficient
  tensor through the network iterator. The direct warm start still feeds
  FIT's existing exact target.

## Complexity

For a fixed local operator rank and qubit physical dimension, direct dense
MPS compression over a window of length $\ell$ has the usual
$O(\ell\chi^3)$ factorization cost at uniform bond $\chi$. Canonical center
movement can add work. The coefficient storage is $O(n\chi^2)$ and Stim's
tableau adds $O(n^2)$ bits. On the ordinary path the Torch recovery check
scans the output factors once. A retry performs at most one additional
factorization at the same dimensions.

The legacy `bond_history` scans every bond after each gate. With $G$ gates
this adds $O(Gn)$ bookkeeping even on the fixed-bond benchmark. On the
256-qubit Torch chain a single `cProfile` run attributed 1.62 of 3.52 s to
`max_bond` over 1,024 calls. These instrumented times identify the cost
center. The independent parity check gave $1.7\times10^{-14}$ relative
error at peak bond 2.

Branch replay shares the prefix up to each split. It retains one simulator
per live branch, including distinct hidden reset outcomes, so $m$ binary
splits can still create $2^m$ leaves. `max_branches` limits the live
frontier. The returned branch weights describe the simulated states at the
configured compression and forced-measurement tolerances.

## Validation

- The staged stabilizer, backend, QR, trajectory, and API selection passed
  1,033 tests with three skips. Three pre-existing Quimb compatibility
  cases from the [prior audit](../docs/development/notes/2026-12-03-stabilizer-torch-compression.md)
  were deselected. Ruff and whitespace checks passed.
- The 8-qubit reset and feed-forward circuit matched Clifft for MPS and
  Tree across all 8 visible records and 16 pure branches. Maximum
  probability and conditional Pauli errors were $2.7\times10^{-16}$ and
  $1.6\times10^{-15}$, respectively.
- The 37-qubit faulted cultivation circuit matched all 64 visible records
  in default direct mode with maximum probability and conditional Pauli
  errors of $3.1\times10^{-16}$ and $6.2\times10^{-15}$. DMRG2 at bond cap
  16 matched all 64 records to $4.5\times10^{-17}$ and $7.8\times10^{-16}$,
  reproducing the two errors measured on `0b16917` in a separate process.
