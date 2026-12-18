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


class MappedContractions:
    """Keep mapped functions alive so JAX can reuse compiled executables."""

    def __init__(self):
        self.kernels = {}
        self._lock = RLock()

    def _kernel(self, tree, axes, backend):
        key = tree, axes, backend
        with self._lock:
            kernel = self.kernels.get(key)
            if kernel is None:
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

    def contract(self, tree, args, axes, backend):
        return self._kernel(tree, axes, backend)(*args)

    def contract_sliced(self, tree, rows, backend):
        # Keep inputs unstacked and execute the optimizer's sliced workspace
        # separately for each lane.
        kernel = self._kernel(tree, None, backend)
        values = [kernel(*args) for args in rows]
        return ar.do("stack", values, axis=0, like=values[0])
