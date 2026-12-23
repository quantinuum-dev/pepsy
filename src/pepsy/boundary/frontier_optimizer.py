"""Cotengra optimizer and execution tree for sparse, nonnegative sweeps."""

from collections import Counter
from dataclasses import dataclass
from functools import cached_property, lru_cache

import cotengra as ctg
import quimb.tensor as qtn

from .._internal.validation import normalize_integer
from .frontier import contract_frontier, frontier_options
from .frontier_order import search_order
from .patches import PatchContract


class _FrontierTree(ctg.ContractionTree):
    """A linear tree with a sparse execution rule. A bare path loses that rule."""

    def set_state_from(self, other):
        super().set_state_from(other)
        self.frontier_order = other.frontier_order
        self._options = other._options.copy()

    def get_contractor(self, order=None, prefer_einsum=False, strip_exponent=False,
                       check_zero=False, implementation=None, autojit=False, progbar=False):
        if self.sliced_inds or order is not None:
            raise ValueError("Frontier requires its unsliced linear sweep order")
        if implementation is not None or autojit or prefer_einsum or progbar:
            raise ValueError("Frontier uses its own NumPy contractor without JIT or progress bars")
        runner = PatchContract(((i,) for i in self.frontier_order), boundary="frontier",
                               frontier_options=self._options)
        inputs = self.inputs
        shapes = tuple(tuple(self.size_dict[ix] for ix in term) for term in inputs)

        def execute(*arrays, backend=None):
            if backend not in (None, "numpy"):
                raise TypeError("Frontier contraction requires real NumPy arrays")
            if tuple(a.shape for a in arrays) != shapes:
                raise ValueError("Operand shapes differ from the Frontier contraction tree")
            # Cotengra canonicalizes index names. Reconstruct connectivity by
            # operand position, with fresh values and no borrowed parent scale.
            tn = qtn.TensorNetwork([qtn.Tensor(a, inds=inds)
                                    for a, inds in zip(arrays, inputs, strict=True)])
            steps, _ = runner._sweep_steps(tn, runner._topology(tn), ())
            result, _ = contract_frontier(tn, steps, runner.frontier_options, runner._marginals,
                                          return_report=False, strip_exponent=strip_exponent)
            return result

        return execute


@dataclass(frozen=True, eq=False, kw_only=True)
class FrontierOptimizer:
    """Use a sparse K-state sweep with ``tn.contract(all, optimize=opt)``.

    For closed, finite, nonnegative NumPy networks. Cotengra handles one or
    two operands exactly without calling a custom optimizer. Use PatchContract
    for explicit patch schedules, diagnostics or pruning those small cases.

    ``max_states`` bounds retained assignments per cut. ``selection`` can be
    ``"topk"`` or ``"reweighted"``, the latter optionally seeded. ``lookahead``
    controls local continuation scoring. ``optimize`` supplies an optional
    order optimizer. Otherwise search up to ``max_repeats`` Cotengra trees.
    The optimizer caches topology only. A seed controls sampling, not search.
    """

    max_states: int
    selection: str = "topk"
    seed: int | None = None
    lookahead: float = 0.
    max_repeats: int = 32
    optimize: object = None

    def __post_init__(self):
        self._options()
        if normalize_integer(self.max_repeats, name="max_repeats") < 1:
            raise ValueError("max_repeats must be positive")

    def _options(self):
        return frontier_options(dict(max_states=self.max_states, selection=self.selection,
                                     seed=self.seed, lookahead=self.lookahead))

    @cached_property
    def _plan(self):
        # Cotengra does not cache expressions for arbitrary optimizer objects.
        # Bound the cache per optimizer and give callers independent trees.
        return lru_cache(maxsize=16)(self._build)

    def _build(self, inputs, sizes):
        size_dict = dict(sizes)
        options = self._options()
        order = search_order(inputs, size_dict, options["max_states"], self.optimize, self.max_repeats)
        # Encode the same linear sweep in SSA form for tree inspection. Its
        # dense costs do not describe the pruned execution.
        path = [(order[0], order[1])] if len(order) > 1 else []
        path.extend((len(order) + i, leaf) for i, leaf in enumerate(order[2:]))
        tree = _FrontierTree.from_path(inputs, (), size_dict, ssa_path=path)
        tree.frontier_order = order
        tree._options = options
        return tree

    def search(self, inputs, output, size_dict, **kwargs):
        """Return a reusable Cotengra tree with sparse execution."""
        inputs = tuple(map(tuple, inputs))
        counts = Counter(ix for term in inputs for ix in term)
        if output or 1 in counts.values():
            raise ValueError("Frontier contraction requires a closed scalar network")
        sizes = tuple((ix, int(size_dict[ix])) for ix in counts)
        return self._plan(inputs, sizes).copy()

    def __call__(self, inputs, output, size_dict, memory_limit=None):
        """Return only the dense path for tools requesting path inspection."""
        if memory_limit is not None:
            raise ValueError("Frontier max_states is not a dense path memory limit")
        return self.search(inputs, output, size_dict).get_path()
