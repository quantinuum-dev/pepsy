# 2026-12-21 — Symmetry audit for packed exact replay

- Scope covers charge preservation, fusion-path reuse, and the storage
  and replay costs of separate spin charges.
- Baseline `48d6f09f` with the
  [fusion-path change](2026-12-21-packed-charge-path-reuse.md).

## Correctness and fusion reuse

Audited 32 seeded circuits of 25 gates each on three to eight sites. They
covered U(1) × U(1), U(1), and Z₂, including reversed and nonlocal bonds,
odd particle sectors, and parity-preserving pairing. Replay sent only
native charge arrays to its contractions and preserved the total charge
at every gate. The audit disabled dense readout during replay and compared
the final U(1) × U(1) states with an independent Jordan–Wigner calculation.
The largest state-vector error was $5.87\times10^{-16}$. The U(1) and Z₂
cases matched ordinary native exact replay. Splitting a stream across two
runs preserved the result.

The measured fusions and unfusions matched the differences between
consecutive gate supports' ancestor sets in the chosen tree. Across the
16 U(1) × U(1) cases, path reuse took 337 unfusions. Refolding the complete
tree after every gate would require 1,244. Both packed modes rejected a
charge-changing operator before replaying the preceding valid gate.

## Twelve-site CUDA Hubbard ring

Both encodings evolved the same $(N_\uparrow,N_\downarrow)=(4,3)$ state
through 84 gates with a reversed periodic seam. Torch CUDA used
complex128 on the RTX A5000. Timings are medians of three synchronized
replays. Peak allocation is the increase in Torch CUDA memory during replay.

| Symmetry | Stored amplitudes | Incoming charge blocks | Peak allocation | Replay |
| --- | ---: | ---: | ---: | ---: |
| U(1) × U(1) | 108,900 | 31,734 | 5.76 MiB | 1.74 s |
| U(1) total particle number | 346,104 | 8,077 | 18.58 MiB | 0.420 s |

The separate spin charges reduced the stored dimension and replay peak by
about 3.2× in this case. Their finer decomposition produced about four times
as many incoming blocks. Both encodings preserved the spin populations and
matched the reference energy per site and seam hopping energy. The
U(1) × U(1) state, stored as one fused block with native charge `(3, 4)` in
down/up order, agreed with all 108,900 independent amplitudes to
$4.86\times10^{-16}$ in state-vector norm.

The focused exact suites passed 44 tests with six device skips.
