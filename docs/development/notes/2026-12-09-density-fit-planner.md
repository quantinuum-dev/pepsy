# DensityFit contraction planner defaults

**Adopt** the standard search settings and directory cache of Pepsy's
Cotengra planner for `DensityFit`. The builder supplies `parallel="auto"`,
`max_repeats=256`, and `max_time="rate:7e8"`. The cache lives in
`pepsy/cotengra/density-fit` under `$XDG_CACHE_HOME` or `~/.cache`.
Cotengra 0.8.4 writes entries with atomic replacement. Pass an explicit
`contraction_opt` to select a different planner or cache policy.
[DensityFit API](../../api/fitting/local.md#explicit-patch-and-expectation-bounds) ·
[Cotengra configuration](https://cotengra.readthedocs.io/en/latest/advanced.html) ·
[Cotengra changelog](https://cotengra.readthedocs.io/en/latest/changelog.html)

The installed environment uses Quimb 1.15.0, Autoray 0.8.4, Cotengrust 0.2.1,
CMA-ES 0.13.1, and Symmray 0.5.1.dev5+g2105c828f. This change adjusts the
dense contraction search configuration. The existing exact contraction
and backend dispatch code was reused.
[Quimb changelog](https://quimb.readthedocs.io/en/latest/changelog.html) ·
[Autoray](https://github.com/jcmgray/autoray) ·
[Symmray arrays](https://symmray.readthedocs.io/en/latest/abelian_arrays.html) ·
[Symmray](https://github.com/jcmgray/symmray)
