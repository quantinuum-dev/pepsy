"""Batched center contractions for fixed patch environments in a sweep."""

from collections import defaultdict
from math import prod

import autoray as ar
from cotengra import array_contract_expression


class _PatchContractions:
    """Group patches by the shapes and axis roles at the active center."""

    def __init__(self, windows, center, bra_inds, optimize):
        ket = tuple(range(1, len(center.inds) + 1))
        bra = tuple(range(len(ket) + 1, len(ket) + len(bra_inds) + 1))
        center_labels = dict(zip(center.inds + bra_inds, ket + bra))
        self.pure = bool(bra)
        buckets = defaultdict(list)
        for left, right, outer, target in windows:
            labels = dict(center_labels)
            output = tuple(labels.setdefault(index, len(labels) + 1) for index in outer)
            inputs, sides = [], []
            for side in (left, right):
                if side is None:
                    continue
                ordered = sorted((labels.setdefault(index, len(labels) + 1), index) for index in side.inds)
                inputs.append(tuple(label for label, _ in ordered))
                sides.append(side.transpose(*(index for _, index in ordered)).data)
            shapes = tuple(array.shape for array in sides)
            buckets[tuple(inputs), shapes, output, target.shape].append(tuple(sides) + (target,))

        self.groups = []
        for (inputs, shapes, output, output_shape), rows in buckets.items():
            # Bound each stack by its input and output storage, including
            # when a large patch belongs to many overlapping windows.
            elements = sum(map(prod, shapes)) + prod(output_shape)
            chunk_size = max(1, (1 << 20) // elements)
            for start in range(0, len(rows), chunk_size):
                chunk = rows[start:start + chunk_size]
                if len(chunk) > 1:
                    arrays = tuple(ar.do("stack", column, axis=0) for column in zip(*chunk))
                    env_inputs = tuple((0, *indices) for indices in inputs)
                    panel_inds = (0, *output)
                else:
                    arrays = chunk[0]
                    env_inputs, panel_inds = inputs, output
                environments, target = arrays[:-1], arrays[-1]
                env_shapes = tuple(array.shape for array in environments)
                forward = array_contract_expression(
                    env_inputs + ((ket, bra) if self.pure else (ket,)), panel_inds,
                    shapes=env_shapes + (center.shape,) * (2 if self.pure else 1),
                    optimize=optimize,
                )
                transpose = array_contract_expression(
                    env_inputs + ((ket, panel_inds) if self.pure else (panel_inds,)), bra if self.pure else ket,
                    shapes=env_shapes + ((center.shape, target.shape) if self.pure else (target.shape,)),
                    optimize=optimize,
                )
                self.groups.append((environments, target, forward, transpose))

    def panels(self, ket, bra=None):
        cores = (ket, bra) if self.pure else (ket,)
        return tuple(forward(*environments, *cores) for environments, _, forward, _ in self.groups)

    def residuals(self, ket, bra=None):
        panels = self.panels(ket, bra)
        return tuple(panel - group[1] for panel, group in zip(panels, self.groups))

    def gradient(self, ket, residuals):
        cores = (ket,) if self.pure else ()
        return sum(transpose(*environments, *cores, residual.conj())
                   for (environments, _, _, transpose), residual in zip(self.groups, residuals))
