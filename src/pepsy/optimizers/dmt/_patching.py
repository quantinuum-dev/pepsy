"""Geometry-only local patch covers for variational DMT fitting."""

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import product

from ..._internal.validation import normalize_integer, normalize_integer_tuple


def _pair(value, name):
    pair = normalize_integer_tuple(value, name=name)
    if len(pair) != 2 or min(pair) < 1:
        raise ValueError(f"{name} must contain two positive integers.")
    return pair


@dataclass(frozen=True)
class _DmtPatchPlan:
    shape: tuple
    region_size: int
    patch_shapes: tuple
    stride: tuple
    periodic: bool
    selection: str
    required: tuple
    patches: tuple
    candidate_count: int
    max_patches: int | None

    def report(self):
        """Return a fresh report; geometry never contains evolving state arrays."""
        return dict(lattice_shape=self.shape, region_size=self.region_size, patch_shapes=self.patch_shapes,
                    stride=self.stride, periodic=self.periodic, selection=self.selection,
                    required_region_count=len(self.required), candidate_patch_count=self.candidate_count,
                    patch_count=len(self.patches), max_patches=self.max_patches)


def _make_patch_plan(options, mapper):
    from ...operators.pauli_dmt_geometry import select_dmt_regions, square_lattice_dmt_regions
    from ...tensors import OneDMap

    if not isinstance(options, Mapping):
        raise TypeError("patching must be a mapping of local patch settings.")
    options = dict(options)
    unknown = options.keys() - {
        "lattice_shape", "region_size", "patch_shape", "patch_shapes", "stride",
        "periodic", "selection", "max_patches", "max_clusters",
    }
    if unknown:
        raise ValueError("Unknown patching options: " + ", ".join(sorted(unknown)))
    if mapper is not None and not isinstance(mapper, OneDMap):
        raise TypeError("mapper must be a OneDMap.")
    shape = options.get("lattice_shape", None if mapper is None else mapper.shape)
    if shape is None:
        raise ValueError("patching requires lattice_shape or a square-lattice mapper.")
    shape = _pair(shape, "patching lattice_shape")
    if mapper is None:
        mapper = OneDMap(*shape)
    elif mapper.shape != shape:
        raise ValueError("patching lattice_shape must match the mapper.")
    size = normalize_integer(options.get("region_size", 3), name="patching region_size")
    if not 1 <= size <= shape[0] * shape[1]:
        raise ValueError("patching region_size must be between one and the lattice site count.")
    if "patch_shape" in options and "patch_shapes" in options:
        raise ValueError("Choose patching patch_shape or patch_shapes, not both.")
    shapes = options.get("patch_shapes")
    if shapes is None:
        shapes = (options.get("patch_shape", tuple(min(size, extent) for extent in shape)),)
    shapes = tuple(sorted(set(_pair(item, "patching patch_shape") for item in shapes)))
    if not shapes:
        raise ValueError("patching requires at least one patch shape.")
    if any(any(width > extent for width, extent in zip(item, shape)) for item in shapes):
        raise ValueError("A patching patch_shape cannot exceed the lattice dimensions.")
    if shape in shapes:
        # A whole-lattice patch duplicates global loss and removes local emphasis.
        raise ValueError("DMT patching requires proper local patches; use explicit patches for the whole lattice.")
    stride = _pair(options.get("stride", (1, 1)), "patching stride")
    periodic = options.get("periodic", False)
    if not isinstance(periodic, bool):
        raise ValueError("patching periodic must be True or False.")
    selection = options.get("selection", "all")
    if selection not in {"all", "greedy"}:
        raise ValueError("patching selection must be 'all' or 'greedy'.")
    limit = options.get("max_patches")
    if limit is not None:
        limit = normalize_integer(limit, name="patching max_patches")
        if limit < 1:
            raise ValueError("patching max_patches must be positive.")
    required = square_lattice_dmt_regions(
        *shape, mapper=mapper, region_size=size, periodic=periodic,
        max_clusters=options.get("max_clusters", 100_000),
    )
    _, sites = mapper.build()
    candidates = set()
    for height, width in shapes:
        starts = []
        for extent, window, step in zip(shape, (height, width), stride):
            axis = list(range(0, extent if periodic else extent - window + 1, step))
            # Flush the final open-boundary window against the edge. Coverage
            # is still verified below; a large stride never silently drops supports.
            if not periodic and axis[-1] != extent - window:
                axis.append(extent - window)
            starts.append(axis)
        for x, y in product(*starts):
            candidates.add(tuple(sorted(sites[(x + dx) % shape[0], (y + dy) % shape[1]]
                                        for dx in range(height) for dy in range(width))))
    candidates = tuple(sorted(candidates))
    # Reuse the existing complete-support cover and its explicit failure on
    # uncovered regions. Greedy selection is deterministic, not globally minimal.
    if selection == "greedy":
        patches = select_dmt_regions(shape[0] * shape[1], candidates, required=required)
    else:
        parents = tuple(map(frozenset, candidates))
        if any(not any(set(support) <= parent for parent in parents) for support in required):
            raise ValueError("No candidate patch covers every required connected region; "
                             "increase patch shapes or reduce the stride.")
        patches = candidates
    if limit is not None and len(patches) > limit:
        raise ValueError(f"DMT patching selected {len(patches)} patches, exceeding max_patches={limit}; "
                         "change the shapes, stride, or selection. No supports were dropped.")
    return mapper, _DmtPatchPlan(shape, size, shapes, stride, periodic, selection,
                                 required, patches, len(candidates), limit)
