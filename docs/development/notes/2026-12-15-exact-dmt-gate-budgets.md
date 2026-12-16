# 2026-12-15 — Exact DMT gate contraction budgets

Fixed-layout MPS replay can size its exact DMT batches after fidelity
handoff. Each prefix uses the same light-cone wiring as the RDM readout
and accounts for layered global targets and one forward global evaluation.
The FLOP limit is strict. Peak live tensor bytes use the maximum across
sequential contractions. Solver work and runtime memory are measured separately.

The implementation adopts the installed Cotengra reusable search and
Quimb contraction trees. Pepsy's default search uses `combo-64`, 256
parallel trials, and a disk path cache. The verified environment had
Cotengra 0.8.5.dev2+g6d7f7578b, Cotengrust 0.2.1, Quimb 1.15.0, and
Autoray 0.8.4. Symmray distribution metadata was absent.
[Cotengra documentation](https://cotengra.readthedocs.io/en/latest/).

A cold-cache four-site MPS run with both collective second-moment MPOs
used the default parallel search. Replaying the same queue reused its
batch plan and reported the same 26,656 FLOPs and 4,288 peak live bytes.
The focused tests also cover adjoint ordering, rejection under a tight
budget, and the cumulative-fidelity handoff.

The combined source-checkout run passed 151 checks and skipped one. Its
isolated import check passed after installing the built wheel into a
temporary environment, where all 57 API and package-layout checks passed.

The separate periodic 4×4 example used greedy contraction search for its
timed GPU pilot. It ran 17 fits through (t=0.75) with 48 RDM iterations
per fit. The most costly planned batch used 292,481,760 FLOPs and 3,952,704
peak live bytes. GPU allocator use peaked at 149.9 MiB.
