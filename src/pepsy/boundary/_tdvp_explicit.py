"""Explicit tangent and adjoint contractions for the frozen PEPS boundary."""

from ._tdvp import (
    _absorb_row,
    _boundary_seed,
    _compress_bond,
    _merge_column,
    _projectors_from_halves,
)


class FrozenBoundary:
    """Prepare one ket and its explicit linearized row contractions."""

    def __init__(self, arrays, lattice_shape, rank, xp):
        self.xp = xp
        height, width = lattice_shape
        self.width = width
        middle = (height + 1) // 2
        self.rows = (range(middle), range(height - 1, middle - 1, -1))
        self.seed = _boundary_seed(arrays, width, xp)
        self.tensors = tuple(
            tuple(self._row(arrays, row, side) for row in rows)
            for side, rows in enumerate(self.rows)
        )
        histories = []
        for rows in self.tensors:
            history = [self.seed]
            for row in rows:
                history.append(_absorb_row(history[-1], row, xp))
            histories.append(history)
        self.histories = histories
        raw_halves = tuple(h[-1] for h in histories)
        maps = _projectors_from_halves(raw_halves, rank, xp)
        self.maps = (maps[: width - 1], maps[width - 1 :])
        self.adjoints = tuple(
            tuple(
                (col, (left.conj().T, right.conj().T))
                for col, (left, right) in reversed(tuple(self._active_maps(side)))
            )
            for side in range(2)
        )
        self.halves = tuple(self._compress(half, side) for side, half in enumerate(raw_halves))
        self.cores = tuple(_merge_column(a, b, xp) for a, b in zip(*self.halves))

    def _row(self, arrays, row, side):
        tensors = arrays[row * self.width : (row + 1) * self.width]
        return tuple(t.swapaxes(0, 1) for t in tensors) if side else tensors

    def _active_maps(self, side):
        return ((col, maps) for col, maps in enumerate(self.maps[side]) if maps is not None)

    def _compress(self, half, side, *, adjoint=False):
        half = list(half)
        maps = self.adjoints[side] if adjoint else self._active_maps(side)
        for col, pair in maps:
            _compress_bond(half, col, pair, self.xp)
        return half

    def push(self, directions):
        """Insert the trial tensors one at a time, carrying their sum in each row."""
        pushed_halves = []
        for side, rows in enumerate(self.rows):
            change = None
            for i, row in enumerate(rows):
                tangent_row = self._row(directions, row, side)
                local = _absorb_row(self.histories[side][i], tangent_row, self.xp)
                if change is not None:
                    incoming = _absorb_row(change, self.tensors[side][i], self.xp)
                    local = [a + b for a, b in zip(local, incoming)]
                change = local
            pushed_halves.append(self._compress(change, side) if change is not None else None)

        top, bottom = self.halves
        dtop, dbottom = pushed_halves
        result = [_merge_column(a, b, self.xp) for a, b in zip(dtop, bottom)]
        if dbottom is not None:
            result = [q + _merge_column(a, b, self.xp) for q, a, b in zip(result, top, dbottom)]
        return result

    def pull(self, core_duals):
        """Open the bra at each PEPS tensor using the Hermitian adjoint."""
        einsum = self.xp.einsum
        top_duals, bottom_duals = [], []
        for dual, upper, lower in zip(core_duals, *self.halves):
            a, b, p, _ = upper.shape
            c, d, q, _ = lower.shape
            merged = dual.reshape(a, c, b, d, p, q)
            top_duals.append(einsum("acbdpq,cdqu->abpu", merged, lower.conj()))
            if self.rows[1]:
                bottom_duals.append(einsum("acbdpq,abpu->cdqu", merged, upper.conj()))

        result = [None] * (sum(map(len, self.rows)) * self.width)
        for side, duals in enumerate((top_duals, bottom_duals)):
            if not self.rows[side]:
                continue
            duals = self._compress(duals, side, adjoint=True)
            for i in reversed(range(len(self.rows[side]))):
                incoming = []
                row = self.rows[side][i]
                for col, (dual, memory, tensor) in enumerate(
                    zip(duals, self.histories[side][i], self.tensors[side][i])
                ):
                    left, right, history, _ = memory.shape
                    _, down, west, east, phys = tensor.shape
                    joined = dual.reshape(left, west, right, east, history, phys, down)
                    site = einsum("albrhpd,abhu->udlrp", joined, memory.conj())
                    result[row * self.width + col] = site.swapaxes(0, 1) if side else site
                    if i:
                        incoming.append(einsum("albrhpd,udlrp->abhu", joined, tensor.conj()))
                duals = incoming
        return result


def _extend_left(environment, bra, ket, xp):
    # These two-factor paths are reused at every CG iteration, so the
    # contractions can run without replanning a three-operand einsum.
    open_ket = xp.einsum("ab,bdp->adp", environment, ket)
    return xp.einsum("acp,adp->cd", bra, open_ket)


def _extend_right(environment, bra, ket, xp):
    open_ket = xp.einsum("bdp,cd->bcp", ket, environment)
    return xp.einsum("acp,bcp->ab", bra, open_ket)


class ColumnContractions:
    """Keep overlap environments and contract all column holes in shared sweeps."""

    def __init__(self, cores, xp):
        self.xp = xp
        self.ket = cores
        self.bra = tuple(core.conj() for core in cores)
        edge = xp.ones_like(cores[0].reshape(-1)[:1]).reshape(1, 1)
        self.left, self.right = [edge], [edge]
        for bra, ket in zip(self.bra, cores):
            self.left.append(_extend_left(self.left[-1], bra, ket, xp))
        for bra, ket in zip(reversed(self.bra), reversed(cores)):
            self.right.append(_extend_right(self.right[-1], bra, ket, xp))
        self.right.reverse()
        self.norm = self.left[-1][0, 0]
        self.norm_holes = tuple(
            self._hole(self.left[i], ket, self.right[i + 1]) for i, ket in enumerate(cores)
        )

    def _hole(self, left, ket, right):
        open_ket = self.xp.einsum("ab,bdp->adp", left, ket)
        return self.xp.einsum("adp,cd->acp", open_ket, right)

    def metric(self, directions):
        xp = self.xp
        dleft, dright = [xp.zeros_like(self.left[0])], [xp.zeros_like(self.right[-1])]
        for i, (bra, ket, direction) in enumerate(zip(self.bra, self.ket, directions)):
            dleft.append(
                _extend_left(dleft[-1], bra, ket, xp)
                + _extend_left(self.left[i], bra, direction, xp)
            )
        for i in reversed(range(len(self.ket))):
            dright.append(
                _extend_right(dright[-1], self.bra[i], self.ket[i], xp)
                + _extend_right(self.right[i + 1], self.bra[i], directions[i], xp)
            )
        dright.reverse()
        # Projection of the ket variation parallel to the current state.
        parallel = dleft[-1][0, 0] / self.norm
        return [
            (
                self._hole(dleft[i], ket, self.right[i + 1])
                + self._hole(self.left[i], direction, self.right[i + 1])
                + self._hole(self.left[i], ket, dright[i + 1])
                - parallel * self.norm_holes[i]
            )
            / self.norm
            for i, (ket, direction) in enumerate(zip(self.ket, directions))
        ]

    def force(self, operators):
        xp = self.xp
        einsum = xp.einsum
        onsite, across = operators
        on_ket = [einsum("pq,abq->abp", op, ket) for op, ket in zip(onsite, self.ket)]
        links = []
        for i, (op_left, op_right) in enumerate(across):
            if not op_left.shape[0]:
                links.append(None)
                continue
            left_ket = einsum("kpq,abq->kabp", op_left, self.ket[i])
            right_ket = einsum("kpq,abq->kabp", op_right, self.ket[i + 1])
            left = einsum("ab,acp,kbdp->kcd", self.left[i], self.bra[i], left_ket)
            right = einsum("acp,kbdp,cd->kab", self.bra[i + 1], right_ket, self.right[i + 2])
            links.append((left_ket, right_ket, left, right))

        # Carry Hamiltonian terms wholly to the left or right of each hole.
        # A term crossing the open column is inserted from its cached link.
        energy_left = [xp.zeros_like(self.left[0])]
        energy_right = [xp.zeros_like(self.right[-1])]
        for i, (bra, ket) in enumerate(zip(self.bra, self.ket)):
            edge = _extend_left(energy_left[-1], bra, ket, xp)
            edge += _extend_left(self.left[i], bra, on_ket[i], xp)
            if i and links[i - 1] is not None:
                _, right_ket, left, _ = links[i - 1]
                edge += einsum("kab,acp,kbdp->cd", left, bra, right_ket)
            energy_left.append(edge)
        for i in reversed(range(len(self.ket))):
            edge = _extend_right(energy_right[-1], self.bra[i], self.ket[i], xp)
            edge += _extend_right(self.right[i + 1], self.bra[i], on_ket[i], xp)
            if i < len(links) and links[i] is not None:
                left_ket, _, _, right = links[i]
                edge += einsum("acp,kbdp,kcd->ab", self.bra[i], left_ket, right)
            energy_right.append(edge)
        energy_right.reverse()
        energy = energy_left[-1][0, 0] / self.norm

        force = []
        for i, ket in enumerate(self.ket):
            hole = self._hole(energy_left[i], ket, self.right[i + 1])
            hole += self._hole(self.left[i], ket, energy_right[i + 1])
            hole += self._hole(self.left[i], on_ket[i], self.right[i + 1])
            if i and links[i - 1] is not None:
                _, right_ket, left, _ = links[i - 1]
                hole += einsum("kab,kbdp,cd->acp", left, right_ket, self.right[i + 1])
            if i < len(links) and links[i] is not None:
                left_ket, _, _, right = links[i]
                hole += einsum("ab,kbdp,kcd->acp", self.left[i], left_ket, right)
            force.append((hole - energy * self.norm_holes[i]) / self.norm)
        return energy, force
