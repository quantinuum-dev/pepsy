"""Cached native vectorization of fixed Cotengra contraction trees."""

from threading import RLock

import autoray as ar
import cotengra as ctg


def contraction_signature(tensors):
    """Describe the ordered operands without depending on bond names or tags."""
    labels = {}
    inputs = tuple(tuple(labels.setdefault(ix, len(labels)) for ix in t.inds) for t in tensors)
    return inputs, tuple(tuple(t.shape) for t in tensors)


def stack_columns(columns, *, mapped=False):
    """Share identical operands and stack only the columns that vary."""
    args, axes = [], []
    columns = tuple(columns)
    for column in columns:
        if all(value is column[0] for value in column):
            args.append(column[0])
            axes.append(None)
        else:
            args.append(ar.do("stack", column, axis=0, like=column[0]))
            axes.append(0)
    if not mapped and 0 not in axes:
        args[0] = ar.do("stack", columns[0], axis=0, like=args[0])
        axes[0] = 0
    return tuple(args), tuple(axes)


def scaled_sum(terms):
    """Sum (mantissa, exponent) scalars without materializing large powers."""
    values, powers = zip(*terms, strict=True)
    values = ar.do("stack", values)
    powers = ar.do("stack", powers)
    active = values != 0
    shift = ar.do("max", ar.do("where", active, powers, -float("inf")))
    shift = ar.do("where", ar.do("any", active), shift, 0)
    offsets = ar.do("where", active, powers - shift, 0)
    return ar.do("sum", values * 10**offsets), shift


def scaled_scalar_contract(tree, arrays, backend):
    """Keep scale through a scalar tree, including under jit and vmap."""
    if tree.sliced_inds:
        return scaled_sum(
            _scaled_core(tree, tree.slice_arrays(arrays, i), backend)
            for i in range(tree.nslices)
        )
    return _scaled_core(tree, arrays, backend)


def strip_peak(x):
    """Return a bounded array and the log10 scale removed from it."""
    peak = ar.do("max", ar.do("abs", x))
    scale = ar.do("where", peak == 0, 1, peak)
    return x / scale, ar.do("log10", scale)


def _scaled_core(tree, arrays, backend):
    logs = []

    def normalize(x):
        scaled, power = strip_peak(x)
        logs.append(power)
        return scaled

    # The first pair may already exceed the dtype's range.
    inputs = tuple(map(normalize, arrays))
    if backend == "numpy":
        value, exponent = tree.contract_core(
            inputs, backend=backend, strip_exponent=True, check_zero=True, autojit=False,
        )
        return value, exponent + sum(logs)

    # Cotengra's check_zero converts each peak to a Python float. Supply
    # zero-safe operations at call time so the cached tree never holds data.
    def einsum(eq, *xs):
        return normalize(ar.do("einsum", eq, *xs))

    def tensordot(a, b, axes):
        return normalize(ar.do("tensordot", a, b, axes))

    contractor = tree.get_contractor(autojit=False)
    value = contractor(*inputs, backend=backend, implementation=(einsum, tensordot))
    return value, ar.do("sum", ar.do("stack", logs))


class MappedContractions:
    """Keep mapped functions alive so JAX can reuse compiled executables."""

    def __init__(self):
        self.kernels = {}
        self._lock = RLock()

    def _kernel(self, tree, axes, backend, scaled=False):
        key = tree, axes, backend, scaled
        with self._lock:
            kernel = self.kernels.get(key)
            if kernel is None:
                if scaled:
                    def expression(*xs):
                        return scaled_scalar_contract(tree, xs, backend)
                else:
                    expression = ctg.array_contract_expression(
                        tree.inputs, tree.output, size_dict=tree.size_dict, optimize=tree,
                    )
                if axes is None:
                    kernel = expression
                elif backend == "jax":
                    from jax import jit, vmap

                    kernel = jit(vmap(expression, in_axes=axes))
                else:
                    from torch import vmap

                    kernel = vmap(expression, in_dims=axes)
                self.kernels[key] = kernel
            return kernel

    def contract(self, tree, args, axes, backend, *, scaled=False):
        return self._kernel(tree, axes, backend, scaled)(*args)

    def contract_sliced(self, tree, rows, backend):
        # Keep inputs unstacked and execute the optimizer's sliced workspace
        # separately for each lane.
        kernel = self._kernel(tree, None, backend)
        values = [kernel(*args) for args in rows]
        return ar.do("stack", values, axis=0, like=values[0])
