# 29 December 2026 — Block QR for ZZ intervals

Branch `develop` started at `06e7636e`. This commit implements the
requested [automatic interval optimization](../docs/api/optimizers/pauli_dmt.md#exact-interval-transfer-mpos).
The separate scalar-observable and CCS work remains outside the commit.
The running simulations kept their original snapshots.

Fixed double-precision CPU transfers can use two real-Pauli groups or
four matrix-unit groups. The return sweep reuses square centers and
keeps thin QR/LQ for rectangular centers. The [measurement record](../docs/development/notes/2026-12-29-dmt-zz-blocks.md)
includes the 98-site replay, numerical limits and upstream review.

Two non-slow CPU selections passed 1,202 DMT tests with four CUDA skips.
The selections excluded JAX and the separate fitting optimizer. Five
focused JAX checks passed separately. The final [block tests](../tests/test_dmt_zz_blocks.py)
ran with both Quimb 1.15 and 1.16. An isolated package-layout subprocess
initially lacked Pepsy. With the reviewed checkout on the isolated
interpreter's path, all 116 smoke tests passed. The DMT math probe,
Ruff and patch checks passed. No full repository or GPU run.

In the shared checkout, 299 integration checks passed alongside the
other edits. Reversing the scoped patch on a copy recovered the prior
contents of every overlapping file byte for byte.
