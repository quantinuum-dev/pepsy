"""Device-resident Optax L-BFGS with real coordinates and cached line searches."""

from __future__ import annotations

from functools import lru_cache
from numbers import Integral

import numpy as np


def _positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _finite_tree(jax, jnp, tree):
    return jnp.all(jnp.stack([jnp.all(jnp.isfinite(x)) for x in jax.tree.leaves(tree)]))


def _eligible(jnp, value, controls):
    return jnp.isfinite(value) & (
        (value >= -controls["best_neg_tol"]) if controls["assume_nonnegative"] else True
    )


def _build_program(loss_fn, dtypes, *, lr, scan_steps, memory_size, linesearch_options, optimizer_options,
                   ftol, gtol, controls):
    from jax.experimental import checkify

    from .gradient import _require_jax, _require_optax

    jax, jnp = _require_jax()
    optax = _require_optax()
    controls = dict(controls)
    optimizer = optax.lbfgs(
        learning_rate=lr, memory_size=memory_size,
        linesearch=optax.scale_by_zoom_linesearch(**dict(linesearch_options)), **dict(optimizer_options),
    )
    complex_keys = {name for name, dtype in dtypes if jnp.issubdtype(dtype, jnp.complexfloating)}

    def unpack(p):
        return {name: (jax.lax.complex(*p[name]) if name in complex_keys else p[name][0]).astype(dtype)
                for name, dtype in dtypes}

    def raw_objective(p, data):
        value = jnp.asarray(loss_fn(unpack(p), *data))
        if value.ndim != 0:
            raise ValueError("loss_fn must return a scalar")
        # Record errors in trial losses without a host round trip per line search.
        checkify.check(jnp.isfinite(value.imag) & (jnp.abs(value.imag) <= 1e-10),
                       "loss_fn returned a complex loss; expected a real scalar")
        return value.real

    def chunk(carry, data, working_dtype, max_steps):
        def objective(p):
            return raw_objective(p, data).astype(working_dtype)

        def scan_step(carry, _):
            def perform(c):
                x, state, v, g, best_x, best_v, last, step, _, evaluations = c
                step = step + 1
                gnorm = optax.global_norm(g)
                converged = (gnorm <= gtol) & (step >= controls["min_steps"])

                def update(_):
                    updates, new_state = optimizer.update(
                        g, state, x, value=v, grad=g, value_fn=objective,
                    )
                    new_x = optax.apply_updates(x, updates)
                    # Optax zoom caches the value and derivative at exactly
                    # new_x, including its fallback when Wolfe conditions fail.
                    new_v = optax.tree.get(new_state, "value")
                    new_g = optax.tree.get(new_state, "grad")
                    info = optax.tree.get(new_state, "info")
                    valid_grad = _finite_tree(jax, jnp, new_g)
                    # A finite working coordinate can overflow when cast back
                    # to a user's lower-precision parameter dtype.
                    finite = jnp.isfinite(new_v) & _finite_tree(jax, jnp, unpack(new_x))
                    accept = finite & valid_grad & (new_v <= v)
                    # Prefer the latest equal-loss point: rounding can hide
                    # genuine gradient progress near a large constant offset.
                    replace_best = accept & _eligible(jnp, new_v, controls) & (new_v <= best_v)
                    significant = replace_best & (new_v < best_v - controls["min_improve"])
                    bx = jax.tree.map(lambda a, b: jnp.where(replace_best, a, b), new_x, best_x)
                    bv = jnp.where(replace_best, new_v, best_v)
                    last_new = jnp.where(significant, step, last)
                    # A curvature failure can still supply a decreasing point;
                    # retain that point but expose the unsuccessful search.
                    failed = (info.decrease_error > 0) | (info.curvature_error > 0) | ~accept
                    stop = jnp.where(failed, 3, 0)
                    if ftol > 0:
                        scale = jnp.maximum(1., jnp.maximum(jnp.abs(v), jnp.abs(new_v)))
                        close = v - new_v <= ftol * scale
                        # A zero fallback step after a failed search is not
                        # loss convergence when its derivative is still large.
                        stop = jnp.where(close & accept & ~failed, 2, stop)
                    stop = jnp.where((optax.global_norm(new_g) <= gtol) & accept, 1, stop)
                    stop = jnp.where((step < controls["min_steps"]) & (stop <= 2), 0, stop)
                    if controls["patience"] is not None:
                        stale = (step - last_new >= controls["patience"])
                        stop = jnp.where(stale & (step >= controls["min_steps"]) & (stop == 0), 4, stop)
                    stop = jnp.where(finite & ~valid_grad, 5, stop)
                    xx = jax.tree.map(lambda a, b: jnp.where(accept, a, b), new_x, x)
                    gg = jax.tree.map(lambda a, b: jnp.where(accept, a, b), new_g, g)
                    return (xx, new_state, jnp.where(accept, new_v, v), gg, bx, bv,
                            last_new, step, stop.astype(step.dtype),
                            evaluations + info.num_linesearch_steps.astype(evaluations.dtype))

                out = jax.lax.cond(
                    converged,
                    lambda _: (x, state, v, g, best_x, best_v, last, step, jnp.int32(1), evaluations),
                    update, None,
                )
                return out, (v, jnp.bool_(True))

            return jax.lax.cond(
                (carry[8] == 0) & (carry[7] < max_steps), perform,
                lambda c: (c, (c[2], jnp.bool_(False))), carry,
            )

        return jax.lax.scan(scan_step, carry, None, length=scan_steps)

    evaluate = jax.jit(checkify.checkify(jax.value_and_grad(raw_objective)))
    advance = jax.jit(checkify.checkify(chunk), static_argnums=2)
    return optimizer.init, unpack, evaluate, advance


_cached_program = lru_cache(maxsize=8)(_build_program)


def run_jax_lbfgs(params_init, loss_fn, *, lr, solver_options, n_steps,
                  log_every, progress, opt_desc, progress_callback):
    """Run compiled chunks; only scalar diagnostics/history cross to the host."""
    from tqdm.auto import tqdm

    from .gradient import _LossWithData, _pop_common_controls, _pop_lbfgs_tolerances, _require_jax, _require_optax

    jax, jnp = _require_jax()

    optax = _require_optax()
    for capability in ("lbfgs", "scale_by_zoom_linesearch", "tree"):
        if not hasattr(optax, capability):
            raise ImportError(f"jax-lbfgs requires Optax with {capability} support")
    if not callable(getattr(optax.tree, "get", None)):
        raise ImportError("jax-lbfgs requires Optax with tree.get support")
    options = dict(solver_options)
    unsupported = [key for key in (
        "bounds", "lower_bounds", "upper_bounds", "max_step", "max_step_norm",
        "clip_grad_norm", "grad_clip_norm",
    ) if options.get(key) is not None]
    if options.get("angle_wrap", False):
        unsupported.append("angle_wrap")
    if unsupported:
        raise ValueError("jax-lbfgs does not support " + ", ".join(unsupported))
    for key in ("bounds", "lower_bounds", "upper_bounds", "max_step", "max_step_norm",
                "clip_grad_norm", "grad_clip_norm"):
        options.pop(key, None)
    controls = _pop_common_controls(
        options, default_steps=n_steps, default_bad_max=1, default_penalty=1e20,
    )
    scan_steps = _positive_integer(options.pop("scan_steps", 50), "scan_steps")
    memory_size = _positive_integer(options.pop("memory_size", 10), "memory_size")
    ftol, gtol = _pop_lbfgs_tolerances(options, default_gtol=1e-6)
    linesearch_options = dict(options.pop("linesearch_options", {}))
    linesearch_options.setdefault("max_linesearch_steps", 20)
    linesearch_options["max_linesearch_steps"] = _positive_integer(
        linesearch_options["max_linesearch_steps"], "max_linesearch_steps",
    )
    linesearch_options.setdefault("initial_guess_strategy", "one")
    params = {name: jnp.asarray(value) for name, value in params_init.items()}
    if not params:
        return params, [], float("nan"), float("nan"), "empty_params", 0
    if any(not jnp.issubdtype(x.dtype, jnp.inexact) for x in params.values()):
        raise TypeError("jax-lbfgs requires floating-point or complex parameters")
    devices = {device for x in params.values() for device in x.devices()}
    if len(devices) != 1:
        raise ValueError("jax-lbfgs parameters must share one device")

    dtypes = tuple((name, value.dtype) for name, value in params.items())
    settings = dict(
        lr=lr, scan_steps=scan_steps, memory_size=memory_size,
        linesearch_options=tuple(sorted(linesearch_options.items())),
        optimizer_options=tuple(sorted(options.items())), ftol=ftol, gtol=gtol,
        controls=tuple((key, controls[key]) for key in (
            "min_steps", "min_improve", "patience", "assume_nonnegative", "best_neg_tol",
        )),
    )
    build_program, data = _build_program, ()
    if isinstance(loss_fn, _LossWithData):
        # Reuse only objectives that supply current target arrays as inputs.
        loss_fn, data = loss_fn.function, loss_fn.data
        try:
            hash((loss_fn, dtypes, tuple(settings.items())))
        except TypeError:
            pass
        else:
            build_program = _cached_program
    initialize, unpack, evaluate, advance = build_program(loss_fn, dtypes, **settings)

    # Real coordinates avoid complex secant/conjugation conventions. The
    # objective still receives each parameter in its original dtype.
    coordinates = {
        name: (x.real, x.imag) if jnp.iscomplexobj(x) else (x,)
        for name, x in params.items()
    }

    if not bool(_finite_tree(jax, jnp, coordinates)):
        raise FloatingPointError("jax-lbfgs requires finite initial parameters")

    def checked_error(error):
        message = error.get()
        if message is not None:
            raise ValueError(message)

    error, (value, grad) = evaluate(coordinates, data)
    checked_error(error)

    if np.isfinite(float(value)) and not bool(_finite_tree(jax, jnp, grad)):
        raise FloatingPointError("jax-lbfgs encountered a nonfinite gradient")
    if not np.isfinite(float(value)):
        return params, [float(value)], float("inf"), float(value), "invalid_objective", 1

    # Zoom's internal buffers use the first coordinate leaf's real dtype,
    # even when its external cache was initialized with a different dtype.
    # A common working precision prevents both loss-cache downcasts and JAX
    # carry mismatches. Cast back only at the objective/return boundary, so
    # loss semantics and the original parameter dtypes remain unchanged.
    working_dtype = jnp.result_type(value.dtype, *(x.dtype for x in jax.tree.leaves(coordinates)))
    coordinates = jax.tree.map(lambda x: x.astype(working_dtype), coordinates)
    grad = jax.tree.map(lambda x: x.astype(working_dtype), grad)
    value = value.astype(working_dtype)

    # carry: point, optimizer, cached value/gradient, best point/value,
    # last significant improvement, completed steps, stop code, eval count.
    carry = (coordinates, initialize(coordinates), value, grad, coordinates,
             jnp.where(_eligible(jnp, value, controls), value, jnp.inf), jnp.int32(0),
             jnp.int32(0), jnp.int32(0), jnp.int32(1))

    history = []
    bar = tqdm(total=controls["max_steps"], desc=opt_desc or "jax-lbfgs",
               disable=not progress, leave=False)
    try:
        while True:
            error, (carry, (values, active)) = advance(carry, data, working_dtype, controls["max_steps"])
            checked_error(error)
            values, active, stop, steps = jax.device_get((values, active, carry[8], carry[7]))
            for measured in values[active]:
                history.append(float(measured))
                if progress_callback is not None and len(history) % log_every == 0:
                    progress_callback(len(history), float(measured))
            bar.update(int(active.sum()))
            if stop or steps >= controls["max_steps"]:
                break
    finally:
        bar.close()
    if stop == 5:
        raise FloatingPointError("jax-lbfgs encountered a nonfinite gradient")
    x, _, value, _, best_x, best_value, *_ = carry
    best_loss, final_loss = float(best_value), float(value)
    if controls["restore_best"] and np.isfinite(best_loss):
        x, final_loss = best_x, best_loss
    reason = {0: "maxiter", 1: "gradient_tol", 2: "ftol",
              3: "linesearch_failed", 4: "patience"}[int(stop)]
    return unpack(x), history, best_loss, final_loss, reason, int(carry[9])
