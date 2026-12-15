# 2026-12-15 — MPO DMT correctness and performance review

- Scope: review recent `MpoOptimizer` DMT work for bugs and potential speedups.
- Branch / baseline: `develop`, `8c1a4494`; clean at entry.
- Status: review only; numerical implementation unchanged. This handoff is
  uncommitted; nothing was pushed.

## Confirmed finding

**P2: separately materializing state/observable scales can reject a finite
combined expectation.** Exact observable reports first restore observable
units in [`observable_errors`](../src/pepsy/operators/_dmt_observables.py),
then restore the state exponent in
[`_physical_report`](../src/pepsy/operators/mpo_dmt.py).
`_rescale_norm` and `_physical_report` use unbounded `math.exp`.
Opposite external exponents of -400/+400 raise `OverflowError` rather than
combining their logarithms before restoring physical expectation units.
This occurs even with `return_report=False`, because protected observables
force retention of reports. Failure leaves the optimizer state unchanged.

Reproducer from the repository root, using the required activated environment:

```python
import sys
sys.path.insert(0, "tests")
from test_mpo_dmt_replay import mixture
from pepsy.operators import PauliMPO
from pepsy.optimizers import MpoOptimizer

rho, *_ = mixture(6, rank=24)
observable = PauliMPO.collective_z_squared(6).to_mpo()
rho.exponent, observable.exponent = -400., 400.
opt = MpoOptimizer(rho, chi=8, mode="dmt", contraction_opt="greedy")
opt.compress_dmt(
    cutoff=0., regions=(), protected_observables=observable,
    max_refinement_sweeps=0, return_report=False,
)
```

Exponents 0 and -200 passed the same probe. Reversing the signs at 400
also fails. Proposed fix: retain observable defects in scaled form until
the state and observable exponents have been combined; handle genuinely
unrepresentable diagnostic magnitudes explicitly. This was not implemented.
No other new correctness defect was established in the inspected paths.

## Measured and proposed speedups

- **Measured contraction-order prototype:** observable environments use
  three-operand `_einsum` calls without an explicit contraction path.
  A temporary NumPy-only substitution using `optimize="greedy"` for these
  calls reduced complete 12-site compression from median 74.5 ms to 66.9 ms
  (1.11x), alternating order over four warmed samples per variant. Input:
  `mixture(12, rank=64)`, chi=32, collective normalized Z-squared,
  `regions=()`, cutoff=0, zero refinement, full-region checks off and
  reports on. Independently canonicalized physical output difference:
  6.34e-17 Hilbert–Schmidt; observable defects below 1.9e-16.
  Individual core arrays differ by gauge and are not a valid equality test.
  Proposed implementation: explicit two-step native contractions or a cached
  path, preserving Torch/JAX/device behavior. Do not pass NumPy-specific
  `optimize` keywords indiscriminately through the shared backend wrapper.
- **Measured interval alternative:** nonlocal observable-protected replay
  deliberately builds a full exact target and sweeps the whole chain.
  On a warmed 12-site `mixture(..., rank=32)` capped at chi=16, a ZZ gate
  between sites 4 and 7 took median 123.7 ms through `run`, versus 27.4 ms
  through the existing four-site `apply_transfer_mpo` interval API (4.52x).
  Four samples followed one warmup per route. Both used zero cutoff and
  refinement, trace/Z-squared protection and no full-region scan. The transfer
  was `examples.dmt_2d_window.zz_transfer(4, .13)` transformed exactly to
  matrix units. Independent MPO multiplication/trace readout checked the
  protected expectation, trace and bond cap. The compression schedules differ;
  equal compressed states or long-time accuracy are not claimed.
  Proposed improvement: use an exact interval target automatically for eligible
  nonlocal observable-protected gates, retaining the full route as reference.
- **Observed side-selection cost:** `augment_vectors(side="auto")` runs four
  `_basis` calls per observable per cut. The unaugmented ranks can be tracked
  within that one call, reducing 4m evaluations to 2+2m, without reusing a
  numerical basis across state writes. With Z-squared plus six ZZ observables
  on the same 12-site/chi=32 setup, auto took 193.0 ms; explicit left/right
  took 169.2/165.9 ms, but increased the largest total protected rank from
  9 to 10. Choosing a fixed side therefore trades rank budget against time;
  it is not a universally equivalent replacement. Rank-reuse optimization
  remains proposed and unmeasured.

Timings use NumPy complex128, the required genpy environment and one BLAS
thread. They are local CPU probes, not GPU or full-trajectory speedup claims.
No simulations, dependency changes, or installed-library edits were made.

## Validation and audit

- Observable protection, ordinary replay, planning cache, connected regions
  and public intervals: **223 passed** in 92.77 s.
- Ordinary compression, refinement, vectors, contractions, constraints,
  preservation policy and check-cost suites: **155 passed, 1 skipped** in
  63.30 s. The skip requires unavailable CuPy.
- Logs: `/tmp/pepsy_dmt_review_tests.log` and
  `/tmp/pepsy_dmt_review_extended.log`. Full suite not rerun; prior results
  and the installed-Quimb blocker remain historical, not new validation.
- Installed versions/signatures rechecked: Quimb 1.15.0, Autoray 0.11.0,
  Cotengra 0.8.4, Symmray 0.5.1.dev5+g2105c828f, NumPy 2.5.2,
  Torch 2.9.1 and JAX 0.8.2. Inspected `PauliMPO.to_mpo`, Quimb
  `gate_sandwich_with_op_lazy_`, and shallow network-copy signatures.
- Consulted official [Quimb changes](https://quimb.readthedocs.io/en/latest/changelog.html),
  [Autoray source](https://github.com/jcmgray/autoray),
  [Cotengra docs](https://cotengra.readthedocs.io/en/latest/) and
  [changes](https://cotengra.readthedocs.io/en/latest/changelog.html), and
  [Symmray arrays](https://symmray.readthedocs.io/en/latest/abelian_arrays.html)
  and [source](https://github.com/jcmgray/symmray). No upstream shim adopted.
  Contraction and interval proposals are **prototypes**; exponent repair is
  a confirmed local defect awaiting implementation.
