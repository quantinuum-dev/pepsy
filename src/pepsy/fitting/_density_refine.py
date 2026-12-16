"""Constrained refinement of a fixed-rank DensityFit candidate."""

from functools import lru_cache
from math import isfinite
from time import monotonic

import autoray as ar
import numpy as np

from ..solvers.gradient import _host_problem, _nlopt_stop_reason, _param_ordered_items, _torch_unpack_from_flat


_NLOPT_REFINERS = ("mma", "ccsaq", "cobyla", "mma-ccsaq")


def _mixed_product(function, unpack, grad, jvp):
    def product(x, direction, data):
        # The mixed derivative of <r(a), r(b)> gives J(a)^T J(b).
        def directional(left):
            params = unpack(left)
            return jvp(lambda right: function(params, unpack(right), *data), (x,), (direction,))[1]

        return grad(directional)(x)

    return product


@lru_cache(maxsize=8)
def _jax_mixed_product(function, unpack):
    import jax

    return jax.jit(_mixed_product(function, unpack, jax.grad, jax.jvp))


def _gauss_newton_product(problem, kernel, torch_backend):
    if torch_backend:
        import torch

        unpack = _torch_unpack_from_flat(problem.specs)
        evaluate = _mixed_product(kernel.function, unpack, torch.func.grad, torch.func.jvp)
        device = problem.specs[0]["device"]

        def product(x, direction):
            vector = torch.tensor(x, device=device)
            tangent = torch.tensor(direction, device=device)
            return evaluate(vector, tangent, kernel.data).detach().cpu().numpy()
    else:
        evaluate = _jax_mixed_product(kernel.function, problem.unpack)

        def product(x, direction):
            return np.asarray(problem.jax.device_get(
                evaluate(problem._vector(x), problem._vector(direction), kernel.data)
            ))

    return product


def _recover_global_fit(reference, local_terms, warm, warm_terms, evaluate, feasible, global_weight=1.):
    """Find a better feasible point along the path back to the ordinary FIT."""
    def score(terms):
        return global_weight * terms[0] + terms[2]

    if feasible(warm_terms):
        return (warm, warm_terms) if score(warm_terms) < score(local_terms) else (reference, local_terms)

    best, best_terms = reference, local_terms
    left, right = 0., 1.
    for _ in range(8):
        step = (left + right) / 2
        trial = {name: array + step * (warm[name] - array) for name, array in reference.items()}
        terms = evaluate(trial)
        if all(map(isfinite, terms)) and terms[3] > 0 and feasible(terms):
            left = step
            if score(terms) < score(best_terms):
                best, best_terms = trial, terms
        else:
            right = step
    return best, best_terms


def _cached_refinement_evaluation(problem):
    """Reuse the latest evaluation and differentiate only on a gradient request."""
    last_x = value = derivative = None

    def evaluate(x, gradient=True):
        nonlocal last_x, value, derivative
        if not np.array_equal(x, last_x):
            last_x = x.copy()
            value = derivative = None
        if gradient and derivative is None:
            new_value, new_derivative = problem.value_and_grad(x)
            if not np.isfinite(new_value) or not np.isfinite(new_derivative).all():
                raise FloatingPointError("non-finite refinement value or gradient")
            value, derivative = new_value, new_derivative
        elif value is None:
            new_value = problem.value(x)
            if not np.isfinite(new_value):
                raise FloatingPointError("non-finite refinement value")
            value = new_value
        return value, derivative

    return evaluate


def _refine_density_fit(initial, objective, bounds, *, n_steps, method="auto", gauss_newton=None, rdm_gauss_newton=None,
                        prepare_nlopt=None, options=None):
    """Run a matrix-free constrained solve and retain the best feasible iterate."""
    if method in ("auto", *_NLOPT_REFINERS):
        try:
            import nlopt
        except ImportError as exc:
            if method != "auto":
                raise ImportError(f"DensityFit refine_solver={method!r} requires NLopt.") from exc
            method = "trust-constr"
        else:
            if method == "auto":
                method = "mma"

    use_nlopt = method in _NLOPT_REFINERS
    use_gradient = method != "cobyla"
    if options and not use_nlopt:
        raise ValueError("DensityFit refine_solver_options require an NLopt solver.")
    options = {} if options is None else options
    if unknown := options.keys() - {"inner_gradients", "maxtime"}:
        keys = ", ".join(sorted(map(str, unknown)))
        raise ValueError(f"Unsupported refine_solver_options keys: {keys}.")
    inner_gradients = options.get("inner_gradients", True)
    if not isinstance(inner_gradients, (bool, np.bool_)):
        raise TypeError("refine_solver_options['inner_gradients'] must be a boolean.")
    maxtime = float(options.get("maxtime", 0.))
    if not isfinite(maxtime) or maxtime < 0.:
        raise ValueError("refine_solver_options['maxtime'] must be finite and nonnegative.")

    if use_nlopt and prepare_nlopt is not None:
        objective, bounds = prepare_nlopt()

    items = list(initial.items())
    torch_backend = ar.infer_backend(items[0][1]) == "torch"

    def host_problem(loss):
        # Torch callbacks write trial values in place. Keep the local fit
        # available for rollback and give each callback its own parameters.
        return _host_problem(_param_ordered_items(initial) if torch_backend else items, loss)

    objective = host_problem(objective)
    objective_at = _cached_refinement_evaluation(objective)
    precision = np.finfo(ar.get_dtype_name(items[0][1])).eps
    x0 = objective.x0
    best_x, best_value = x0, np.inf
    best_trial, trial_value = None, np.inf
    history = []

    def hessian_product(problem, x, direction):
        # SciPy can probe a LinearOperator with int8 zeros to infer its dtype.
        # JAX requires the tangent to have the same dtype as the iterate.
        return problem.hessp(x, np.asarray(direction, dtype=x.dtype).reshape(-1))

    def make_constraint(error, limit, kernel):
        problem = host_problem(error)
        scale = max(limit, precision)
        evaluate = _cached_refinement_evaluation(problem)
        approximate = None if kernel is None else _gauss_newton_product(problem, kernel, torch_backend)

        def constraint_at(x, gradient=True):
            value, derivative = evaluate(x, gradient)
            return (value - limit) / scale, derivative / scale if gradient else None

        def hessian(x, multiplier):
            from scipy.sparse.linalg import LinearOperator

            def product(direction):
                direction = np.asarray(direction, dtype=x.dtype).reshape(-1)
                curvature = (problem.hessp(x, direction) if approximate is None else 2 * approximate(x, direction))
                return multiplier[0] / scale * curvature

            return LinearOperator((x.size, x.size), matvec=product, dtype=np.float64)

        return constraint_at, hessian

    constraints = tuple(make_constraint(error, limit, rdm_gauss_newton if index == 0 else None)
                        for index, (error, limit) in enumerate(bounds))

    def feasible(x, gradient=True):
        return all(constraint_at(x, gradient)[0] <= 0. for constraint_at, _ in constraints)

    def consider(x, value, gradient=True):
        nonlocal best_x, best_value, best_trial, trial_value
        if np.isfinite(value) and value < best_value:
            if feasible(x, gradient):
                best_x, best_value = x.copy(), value
            elif value < trial_value:
                best_trial, trial_value = x.copy(), value

    def record(x, value, gradient=True):
        history.append(float(value))
        consider(x, value, gradient)

    def minimize_nlopt(algorithm, start, steps, seconds):
        opt = nlopt.opt(algorithm, x0.size)
        evaluation_limit = len(history) + steps
        budget_exhausted = False

        def objective_trial(x, gradient):
            nonlocal budget_exhausted
            # NLopt can finish an inner trial with another gradient request
            # after reaching maxeval. Keep the shared callback budget exact.
            if len(history) >= evaluation_limit:
                budget_exhausted = True
                raise nlopt.ForcedStop()
            value, grad = objective_at(x, gradient)
            record(x, value, gradient)
            return value, grad

        def nlopt_callback(value_grad):
            def evaluate(x, gradient):
                value, grad = value_grad(x, bool(gradient.size))
                if gradient.size:
                    gradient[:] = grad
                return value

            return evaluate

        opt.set_min_objective(nlopt_callback(objective_trial))
        for constraint_at, _ in constraints:
            opt.add_inequality_constraint(nlopt_callback(constraint_at), 1e-10)
        opt.set_maxeval(steps)
        if not inner_gradients:
            opt.set_param("inner_gradients", 0.)
        if seconds:
            opt.set_maxtime(seconds)
        opt.set_ftol_rel(1e-10)
        opt.set_xtol_rel(1e-9)
        try:
            x = opt.optimize(start.copy())
        except nlopt.ForcedStop:
            if budget_exhausted:
                return _nlopt_stop_reason(nlopt.MAXEVAL_REACHED)
            raise
        except nlopt.RoundoffLimited:
            return _nlopt_stop_reason(nlopt.ROUNDOFF_LIMITED)
        consider(x, opt.last_optimum_value(), use_gradient)
        return _nlopt_stop_reason(opt.last_optimize_result())

    def run_nlopt():
        if method == "cobyla":
            return minimize_nlopt(nlopt.LN_COBYLA, x0, n_steps, maxtime)
        if method == "ccsaq":
            return minimize_nlopt(nlopt.LD_CCSAQ, x0, n_steps, maxtime)
        if method == "mma" or n_steps < 2:
            return minimize_nlopt(nlopt.LD_MMA, x0, n_steps, maxtime)

        started = monotonic()
        reason = minimize_nlopt(nlopt.LD_MMA, x0, n_steps // 2, maxtime / 2.)
        steps_left = n_steps - len(history)
        time_left = maxtime - (monotonic() - started) if maxtime else 0.
        if steps_left > 0 and (not maxtime or time_left > 0.):
            reason = minimize_nlopt(nlopt.LD_CCSAQ, best_x, steps_left, time_left)
        return reason

    def minimize_trust_constr():
        from scipy.optimize import NonlinearConstraint, minimize

        def scipy_constraint(constraint_at, hessian):
            return NonlinearConstraint(lambda x: constraint_at(x)[0], -np.inf, 0.,
                                       jac=lambda x: constraint_at(x)[1], hess=hessian)

        if method == "gauss-newton":
            gauss_newton_product = _gauss_newton_product(objective, gauss_newton, torch_backend)

            def objective_hessp(x, direction):
                direction = np.asarray(direction, dtype=x.dtype).reshape(-1)
                return 2 * gauss_newton_product(x, direction) + 1e-4 * direction
        else:
            def objective_hessp(x, direction):
                return hessian_product(objective, x, direction)

        result = minimize(
            objective_at, x0, jac=True,
            hessp=objective_hessp,
            constraints=tuple(scipy_constraint(*constraint) for constraint in constraints),
            callback=lambda x, state: record(x, state.fun), method="trust-constr",
            options={"maxiter": n_steps, "initial_barrier_parameter": 0.001,
                     "initial_barrier_tolerance": 0.001},
        )
        consider(result.x, result.fun)
        return str(result.message)

    try:
        best_value = objective_at(x0, use_gradient)[0]
        if best_value <= 0.0:
            return initial, [best_value], "refinement objective reached its lower bound", method
        reason = run_nlopt() if use_nlopt else minimize_trust_constr()
        if best_x is x0 and best_trial is not None:
            # A short solve can spend all its iterations outside the bound.
            # Check the segment back to the feasible seed before rolling back.
            left, right = 0., 1.
            for _ in range(8):
                step = (left + right) / 2
                x = x0 + step * (best_trial - x0)
                if feasible(x, use_gradient):
                    left = step
                    value = objective_at(x, use_gradient)[0]
                    if value < best_value:
                        best_x, best_value = x, value
                else:
                    right = step
    except FloatingPointError as exc:
        # The original local fit and any recorded feasible iterate are valid.
        reason = str(exc)
    objective.assign(best_x)
    params = objective.params
    if torch_backend:
        params = {name: value.detach() for name, value in params.items()}
    return params, history, reason, method
