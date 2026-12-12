"""Constrained refinement of a fixed-rank DensityFit candidate."""

from math import isfinite

import autoray as ar
import numpy as np

from ..solvers.gradient import _host_problem, _nlopt_stop_reason, _param_ordered_items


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


def _refine_density_fit(initial, objective, bounds, *, n_steps, method="auto"):
    """Run a matrix-free constrained solve and retain the best feasible iterate."""
    if method != "trust-constr":
        try:
            import nlopt
        except ImportError as exc:
            if method == "mma":
                raise ImportError("DensityFit refine_solver='mma' requires NLopt.") from exc
            method = "trust-constr"
        else:
            method = "mma"

    items = list(initial.items())
    torch_backend = ar.infer_backend(items[0][1]) == "torch"

    def host_problem(loss):
        # Torch callbacks write trial values in place. Keep the local fit
        # available for rollback and give each callback its own parameters.
        return _host_problem(_param_ordered_items(initial) if torch_backend else items, loss)

    objective = host_problem(objective)
    precision = np.finfo(ar.get_dtype_name(items[0][1])).eps
    x0 = objective.x0
    best_x, best_value = x0, np.inf
    best_trial, trial_value = None, np.inf
    history = []

    def value_and_grad(problem, x):
        value, grad = problem.value_and_grad(x)
        if not np.isfinite(value) or not np.isfinite(grad).all():
            raise FloatingPointError("non-finite refinement value or gradient")
        return value, grad

    def hessian_product(problem, x, direction):
        # SciPy can probe a LinearOperator with int8 zeros to infer its dtype.
        # JAX requires the tangent to have the same dtype as the iterate.
        return problem.hessp(x, np.asarray(direction, dtype=x.dtype).reshape(-1))

    def make_constraint(error, limit):
        problem = host_problem(error)
        scale = max(limit, precision)
        last_x = last_constraint = None

        def constraint_at(x):
            nonlocal last_x, last_constraint
            if not np.array_equal(x, last_x):
                value, grad = value_and_grad(problem, x)
                last_x = x.copy()
                last_constraint = (value - limit) / scale, grad / scale
            return last_constraint

        def hessian(x, multiplier):
            from scipy.sparse.linalg import LinearOperator

            def product(direction):
                return multiplier[0] / scale * hessian_product(problem, x, direction)

            return LinearOperator((x.size, x.size), matvec=product, dtype=np.float64)

        return constraint_at, hessian

    constraints = tuple(make_constraint(error, limit) for error, limit in bounds)

    def feasible(x):
        return all(constraint_at(x)[0] <= 0. for constraint_at, _ in constraints)

    def consider(x, value):
        nonlocal best_x, best_value, best_trial, trial_value
        if np.isfinite(value) and value < best_value:
            if feasible(x):
                best_x, best_value = x.copy(), value
            elif value < trial_value:
                best_trial, trial_value = x.copy(), value

    def record(x, value):
        history.append(float(value))
        consider(x, value)

    def minimize_mma():
        opt = nlopt.opt(nlopt.LD_MMA, x0.size)

        def objective_at(x):
            value, grad = value_and_grad(objective, x)
            record(x, value)
            return value, grad

        def nlopt_callback(value_grad):
            def evaluate(x, gradient):
                value, grad = value_grad(x)
                if gradient.size:
                    gradient[:] = grad
                return value

            return evaluate

        opt.set_min_objective(nlopt_callback(objective_at))
        for constraint_at, _ in constraints:
            opt.add_inequality_constraint(nlopt_callback(constraint_at), 1e-10)
        opt.set_maxeval(n_steps)
        opt.set_ftol_rel(1e-10)
        opt.set_xtol_rel(1e-9)
        try:
            x = opt.optimize(x0.copy())
        except nlopt.RoundoffLimited:
            return _nlopt_stop_reason(nlopt.ROUNDOFF_LIMITED)
        consider(x, value_and_grad(objective, x)[0])
        return _nlopt_stop_reason(opt.last_optimize_result())

    def minimize_trust_constr():
        from scipy.optimize import NonlinearConstraint, minimize

        def scipy_constraint(constraint_at, hessian):
            return NonlinearConstraint(lambda x: constraint_at(x)[0], -np.inf, 0.,
                                       jac=lambda x: constraint_at(x)[1], hess=hessian)

        result = minimize(
            lambda x: value_and_grad(objective, x), x0, jac=True,
            hessp=lambda x, direction: hessian_product(objective, x, direction),
            constraints=tuple(scipy_constraint(*constraint) for constraint in constraints),
            callback=lambda x, state: record(x, state.fun), method="trust-constr",
            options={"maxiter": n_steps, "initial_barrier_parameter": 0.001,
                     "initial_barrier_tolerance": 0.001},
        )
        consider(result.x, result.fun)
        return str(result.message)

    try:
        best_value = value_and_grad(objective, x0)[0]
        if best_value <= 0.0:
            return initial, [best_value], "refinement objective reached its lower bound", method
        reason = minimize_mma() if method == "mma" else minimize_trust_constr()
        if best_x is x0 and best_trial is not None:
            # A short solve can spend all its iterations outside the bound.
            # Check the segment back to the feasible seed before rolling back.
            left, right = 0., 1.
            for _ in range(8):
                step = (left + right) / 2
                x = x0 + step * (best_trial - x0)
                if feasible(x):
                    left = step
                    value = value_and_grad(objective, x)[0]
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
