# Simple-update initialization for two-site PEPS full update

The [two-site driver](../../api/optimizers/peps.md#two-site-full-update)
resolves the guess after applying the run-level style override. Truncated
PEPS fits default to simple update. Native PEPO retains compression and
both methods remain selectable. Environment conditioning stays off.

Starting SU immediately changed exterior arrays even for exact product-state
gates. With the exact shortcut enabled, the driver now tests the ungauged
PEPS pair before creating the first SU cache. At the first truncation it
repeats the reduction in the SU bases. Later fits reuse the existing SU
weights while the cache is valid. This preserves the exact shortcut and
keeps the original input immutable.

The reduced solver still uses fixed outer bases. A CPU Torch complex128
check with seed 435, factors of shapes (8, 2, 4) and (4, 2, 8), and
`_gauge_reduced_factors` gave a relative Frobenius change of
$4.13\times10^{-16}$ in the joint tensor.

## Dependency review

**Adopt** the existing Pepsy SU and Quimb gauge operations. The installed
Quimb signatures expose `gauge_all_simple_(gauges=...)`,
`gauge_simple_insert` and `tensor_gauge_simple_bond` with `renorm`,
`smudge` and `fuse_multibonds`. Autoray dispatches dense Torch QR to
`torch.linalg.qr`. No dependency or compatibility changes were needed.

Python 3.12, Pepsy 0.6.0, Quimb 1.15.0, Autoray 0.8.4, Cotengra
0.8.5.dev2+g6d7f7578b, Cotengrust 0.2.1 and Torch 2.14.1+cu126.
This environment's Autoray predates the declared minimum of 0.9.1.
Symmray was absent. Full update supports dense arrays.

Reviewed the [Quimb changelog](https://quimb.readthedocs.io/en/latest/changelog.html),
[Autoray repository](https://github.com/jcmgray/autoray),
[Cotengra documentation](https://cotengra.readthedocs.io/en/latest/) and
[changelog](https://cotengra.readthedocs.io/en/latest/changelog.html),
[Symmray array documentation](https://symmray.readthedocs.io/en/latest/abelian_arrays.html)
and [repository](https://github.com/jcmgray/symmray).

## Validation

The CPU optimizer selection passed 285 tests with 62 skips. It covered
PEPS and PEPO full update, exact shortcuts, restarts, pair L-BFGS,
sweep defaults and scheduling reuse. Dense checks compared the starting
pair to an independent SU step, the target to an exact gate application
and the final local fidelity to dense overlap. The explicit compression
case also matched its reduced SVD reference.

All 58 API and layout tests passed with a temporary installation from
this checkout. Running directly from the source tree left the package
invisible to the isolated interpreter in one layout test. No shared
environment was modified. GPU behavior and full trajectories were
outside this validation.

Two additional tests reproduced their original failures on e85234f3.
`test_driver_retains_exact_block_target_and_closes_at_repeat_or_barrier`
and `test_repeated_bonds_split_exact_windows_and_trailing_singles_stay_ordered`
expect input-order windows under the smart gate order.
