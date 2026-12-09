"""Constrained refinement of a fixed-rank DensityFit candidate."""

import autoray as ar
import numpy as np

from ..solvers.gradient import _host_problem, _param_ordered_items


def _refine_density_fit(initial, objective, patch_error, *, limit, n_steps):
    """Run a matrix-free constrained solve and retain the best feasible iterate."""
    from scipy.optimize import NonlinearConstraint, minimize
    from scipy.sparse.linalg import LinearOperator

    items = list(initial.items())
    torch_backend = ar.infer_backend(items[0][1]) == "torch"

    def host_problem(loss):
        # Torch callbacks write trial values in place. Keep the local fit
        # available for rollback and give each callback its own parameters.
        return _host_problem(_param_ordered_items(initial) if torch_backend else items, loss)

    objective = host_problem(objective)
    patch_error = host_problem(patch_error)
    scale = max(limit, np.finfo(ar.get_dtype_name(items[0][1])).eps)
    x0 = objective.x0
    best_x, best_value = x0, np.inf
    history = []
    last_x = last_constraint = None

    def value_and_grad(problem, x):
        value, grad = problem.value_and_grad(x)
        if not np.isfinite(value) or not np.isfinite(grad).all():
            raise FloatingPointError("non-finite refinement value or gradient")
        return value, grad

    def constraint_at(x):
        nonlocal last_x, last_constraint
        if not np.array_equal(x, last_x):
            value, grad = value_and_grad(patch_error, x)
            last_x = x.copy()
            last_constraint = (value - limit) / scale, grad / scale
        return last_constraint

    def constraint_hessian(x, multiplier):
        def product(direction):
            return multiplier[0] / scale * patch_error.hessp(x, direction.reshape(-1))

        return LinearOperator((x.size, x.size), matvec=product, dtype=np.float64)

    def consider(x, value):
        nonlocal best_x, best_value
        if np.isfinite(value) and value < best_value and constraint_at(x)[0] <= 0.0:
            best_x, best_value = x.copy(), value

    def record(x, state):
        history.append(float(state.fun))
        consider(x, state.fun)

    constraint = NonlinearConstraint(
        lambda x: constraint_at(x)[0], -np.inf, 0.0,
        jac=lambda x: constraint_at(x)[1], hess=constraint_hessian,
    )
    try:
        best_value = value_and_grad(objective, x0)[0]
        if best_value <= 0.0:
            return initial, [best_value], "refinement objective reached its lower bound"
        result = minimize(
            lambda x: value_and_grad(objective, x), x0, jac=True, hessp=objective.hessp,
            constraints=(constraint,), callback=record, method="trust-constr",
            options={"maxiter": n_steps, "initial_barrier_parameter": 0.001,
                     "initial_barrier_tolerance": 0.001},
        )
        consider(result.x, result.fun)
        reason = str(result.message)
    except FloatingPointError as exc:
        # The original local fit and any recorded feasible iterate are valid.
        reason = str(exc)
    objective.assign(best_x)
    params = objective.params
    if torch_backend:
        params = {name: value.detach() for name, value in params.items()}
    return params, history, reason
