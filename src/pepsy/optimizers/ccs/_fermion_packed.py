"""Block-scaled storage for fixed-number Hubbard evolution on the CPU."""

import numpy as np


# Gate rounding uses at most 512 KiB of complex64 per tile. Column cuts must
# coincide with block boundaries so each gate rounds an output block once.
_TILE = 65536
_LIMIT = {"scaled-fp16": 32768, "int12": 2047}


def validate_packing(storage, block_size):
    """Check the format before planning allocations or compiling a kernel."""
    if not isinstance(storage, str) or storage not in _LIMIT:
        raise ValueError("Packed storage must be 'scaled-fp16' or 'int12'.")
    if not isinstance(block_size, (int, np.integer)) or block_size not in (32, 256):
        raise ValueError("block_size must be 32 or 256.")


def _layout(cols, storage, block_size):
    validate_packing(storage, block_size)
    blocks = (cols + int(block_size) - 1) // int(block_size)
    return blocks, 4 if storage == "scaled-fp16" else 3


def packed_bytes(shape, storage, block_size=256):
    """Count the unpadded ket payload and one float32 scale per row block."""
    rows, cols = map(int, shape)
    blocks, width = _layout(cols, storage, block_size)
    return rows * (cols * width + 4 * blocks)


def _unpack(payload, scales):
    """Decode selected entries with one scale per complex value."""
    if payload.dtype == np.float16:
        parts = payload.astype(np.float32)
    else:
        # Two signed twelve-bit fields in three bytes, real part first.
        # Shifting an int16 right sign-extends its high twelve bits.
        lo, mid, hi = np.moveaxis(payload.astype(np.int16), -1, 0)
        parts = np.empty((*lo.shape, 2), dtype=np.float32)
        parts[..., 0] = ((mid << 12) | (lo << 4)) >> 4
        parts[..., 1] = ((hi << 8) | mid) >> 4
    values = parts.view(np.complex64).reshape(scales.shape)
    values *= scales
    return values


def _expand(scales, width, block_size):
    # A spin sweep can load every row of a nearly frozen sector at once.
    # Broadcasting a single scale avoids padding each short row to 256.
    if width <= block_size:
        return np.broadcast_to(scales, (len(scales), width))
    return scales.repeat(block_size, axis=1)[:, :width]


def _pack(values, storage, block_size):
    """Consume a complex64 work tile and return its compressed representation."""
    peaks = np.maximum(np.abs(values.real), np.abs(values.imag))
    scales = np.maximum.reduceat(peaks, np.arange(0, values.shape[1], block_size), axis=1)
    if not np.isfinite(scales).all():
        raise FloatingPointError("Nonfinite fermionic sector amplitude.")
    active = scales != 0
    scales /= np.float32(_LIMIT[storage])
    np.maximum(scales, np.finfo(np.float32).tiny, where=active, out=scales)
    # Use a safe divisor for empty blocks while retaining their zero scale.
    denom = _expand(np.where(active, scales, np.float32(1)), values.shape[1], block_size)
    parts = np.ascontiguousarray(values).view(np.float32).reshape(*values.shape, 2)
    parts /= denom[..., None]
    if storage == "scaled-fp16":
        return parts.astype(np.float16), scales
    np.rint(parts, out=parts)
    re, im = np.moveaxis(parts.astype(np.int16), -1, 0)
    payload = np.empty((*values.shape, 3), dtype=np.uint8)
    payload[..., 0] = re
    payload[..., 1] = ((re >> 8) & 15) | (im << 4)
    payload[..., 2] = im >> 4
    return payload, scales


def _batches(length, cols):
    # Bound both the decoded tile and the number of marginal rows used by
    # the double-precision cross-moment reduction. Keep short sectors tiled.
    batch = min(64, max(1, length // 2), max(1, _TILE // cols))
    for start in range(0, length, batch):
        yield slice(start, min(start + batch, length))


def _same_spin(occupations, weights):
    """Avoid an extra determinant-by-site table during the final reduction."""
    n = occupations.shape[1]
    joint = np.zeros((n, n))
    batch = max(1, _TILE // n)
    for start in range(0, len(weights), batch):
        rows = slice(start, start + batch)
        table = occupations[rows]
        joint += table.T @ (weights[rows, None] * table)
    return joint


class _PackedKet:
    """Up determinants index rows and down determinants index columns."""

    def __init__(self, shape, initial, storage, block_size):
        self.rows, self.cols = shape
        blocks, _ = _layout(self.cols, storage, block_size)
        self.storage, self.block_size = storage, int(block_size)
        self.tile = _TILE
        if self.rows == 1:
            # A frozen up spin can leave a single, very long row.
            self.tile = min(_TILE, max(1, blocks // 2) * self.block_size)
        self.scales = np.zeros((self.rows, blocks), dtype=np.float32)
        i, j = initial
        self.scales[i, j // self.block_size] = 1 / _LIMIT[storage]
        if storage == "scaled-fp16":
            self.payload = np.zeros((*shape, 2), dtype=np.float16)
            self.payload[i, j, 0] = _LIMIT[storage]
        else:
            self.payload = np.zeros((*shape, 3), dtype=np.uint8)
            self.payload[i, j] = (255, 7, 0)  # 0x0007ff encodes +2047 + 0i.

    def _columns(self):
        for start in range(0, self.cols, self.tile):
            stop = min(self.cols, start + self.tile)
            yield (
                slice(start, stop),
                slice(start // self.block_size, (stop - 1) // self.block_size + 1),
            )

    def _tiles(self):
        for rows in _batches(self.rows, self.cols):
            for cols, blocks in self._columns():
                if self.scales[rows, blocks].any():
                    yield rows, cols, blocks

    def _load(self, rows, cols, blocks):
        scales = _expand(self.scales[rows, blocks], cols.stop - cols.start, self.block_size)
        return _unpack(self.payload[rows, cols], scales)

    def _store(self, rows, cols, blocks, values):
        data, scales = _pack(values, self.storage, self.block_size)
        self.payload[rows, cols] = data
        self.scales[rows, blocks] = scales

    def hop(self, axis, rotation):
        """Update disjoint pairs in place and requantize before the next hop."""
        from ._fermion_sector import _rotate

        rows, partners, diagonal, coeff = rotation
        if not rows.size:
            return
        if axis == 1:
            if self.cols > self.tile:
                self._wide_hop(rotation)
                return
            for r, c, b in self._tiles():
                values = self._load(r, c, b)
                _rotate(values.T, rotation)
                self._store(r, c, b, values)
            return
        for batch in _batches(rows.size, self.cols):
            i, j, factor = rows[batch], partners[batch], coeff[batch]
            for c, b in self._columns():
                if not (self.scales[i, b].any() or self.scales[j, b].any()):
                    continue
                left, right = self._load(i, c, b), self._load(j, c, b)
                self._store(i, c, b, diagonal * left + factor * right)
                self._store(j, c, b, diagonal * right - factor.conj() * left)

    def _wide_hop(self, rotation):
        """Handle down-spin pairs straddling tiles without a decoded row."""
        i, j, diagonal, coeff = rotation
        # A partner may be in a block already overwritten by this gate.
        # Snapshot one compressed row, and gather only the partners needed
        # by this output tile. Width 18 fits the simpler whole-row path.
        pair = np.zeros(self.cols, dtype=np.intp)
        pair[i] = np.arange(1, len(i) + 1)
        pair[j] = -pair[i]
        for row in range(self.rows):
            if not self.scales[row].any():
                continue
            r = slice(row, row + 1)
            saved, scales = self.payload[row].copy(), self.scales[row].copy()
            for c, b in self._columns():
                active = np.flatnonzero(pair[c])
                if not active.size:
                    continue
                labels = pair[c][active]
                k = np.abs(labels) - 1
                sources = np.where(labels > 0, j[k], i[k])
                factor = np.where(labels > 0, coeff[k, 0], -coeff[k, 0].conj())
                values = self._load(r, c, b)
                other = _unpack(saved[sources], scales[sources // self.block_size])
                values[0, active] = diagonal * values[0, active] + factor * other
                self._store(r, c, b, values)

    def interact(self, weighted_up, down):
        """Generate only the on-site phases used by this tile."""
        for r, c, b in self._tiles():
            energy = weighted_up[r] @ down[c].T
            if energy.any():
                values = self._load(r, c, b)
                values *= np.exp(-1j * energy).astype(np.complex64)
                self._store(r, c, b, values)

    def moments(self, up, down):
        """Accumulate unnormalized marginals and joint moments in float64."""
        u, d = np.zeros(self.rows), np.zeros(self.cols)
        n = up.shape[1]
        cross = np.zeros((n, n))
        for r, c, b in self._tiles():
            values = self._load(r, c, b)
            p = np.square(values.real, dtype=np.float64)
            p += np.square(values.imag, dtype=np.float64)
            u[r] += p.sum(axis=1)
            d[c] += p.sum(axis=0)
            cross += up[r].T @ (p @ down[c])
        norm = u.sum()
        if not np.isfinite(norm) or norm <= 0:
            raise FloatingPointError("Invalid packed fermionic sector norm.")
        u /= norm
        d /= norm
        mean = np.stack((u @ up, d @ down), axis=1).ravel()
        joint = np.empty((2 * n, 2 * n))
        joint[::2, ::2] = _same_spin(up, u)
        joint[1::2, 1::2] = _same_spin(down, d)
        joint[::2, 1::2] = cross / norm
        joint[1::2, ::2] = joint[::2, 1::2].T
        return mean, joint


def _rotations(layers, up, down):
    """Prepare determinant pairs in the same spin order as the native solver."""
    rotations = []
    for k, layer in enumerate(layers):
        if k == 1 and layer == layers[0][::-1]:
            rotations.append(rotations[0][::-1])
            continue
        gates = []
        for i, j, angles, phase in layer:
            for axis, (basis, angle) in enumerate(zip((up, down), angles)):
                if angle:
                    a, b, diag, coeff = basis.rotation(i, j, angle, phase)
                    gates.append((axis, (a, b, np.float32(diag), coeff.astype(np.complex64))))
        rotations.append(gates)
    return rotations


_SWEEP_LIMIT = 1 << 24


def spin_sweep(xp, rotations, occ, interaction, block_size, rotate, load, store):
    """Build a step with three rounding passes, preserving within-spin gate order."""
    up, down = occ
    nr, nc = len(up), len(down)
    # Each column strip must include whole scale groups. Each row strip
    # must contain all down determinants, including long-range partners.
    if nr * min(block_size, nc) > _SWEEP_LIMIT or nc > _SWEEP_LIMIT:
        raise ValueError("Spin sweep slab too large. Use repack='gate' or smaller blocks.")
    limit = min(_SWEEP_LIMIT, 1 << 20 if xp is np else 1 << 23)
    width = block_size * max(1, limit // nr // block_size)
    height = max(1, limit // nc)
    potential = up * xp.asarray(interaction) if any(interaction) else None

    def gates(layer, axis):
        return [
            (xp.asarray(i), xp.asarray(j), diag, xp.asarray(coeff))
            for spin, (i, j, diag, coeff) in layer
            if spin == axis and i.size
        ]

    ordered = [(gates(layer, 0), gates(layer, 1)) for layer in rotations]

    def vertical(ops):
        if not ops:
            return
        rows = slice(0, nr)
        for k in range(0, nc, width):
            cols = slice(k, min(k + width, nc))
            tile = load(rows, cols)
            for op in ops:
                rotate(tile, op)
            store(rows, cols, tile)
            del tile

    def step(reverse):
        # Opposite-spin hoppings commute within a half step. Keep both
        # down-spin passes and the intervening phase in the same row slab.
        (left, before), (right, after) = reversed(ordered) if reverse else ordered
        vertical(left)
        if before or after or potential is not None:
            cols = slice(0, nc)
            for k in range(0, nr, height):
                rows = slice(k, min(k + height, nr))
                tile = load(rows, cols)
                for op in before:
                    rotate(tile.T, op)
                if potential is not None:
                    tile *= xp.exp(-1j * (potential[rows] @ down.T)).astype(xp.complex64)
                for op in after:
                    rotate(tile.T, op)
                store(rows, cols, tile)
                del tile
        vertical(right)

    return step


def evolve_packed(circuit, reads, mirrored, *, storage, block_size=256, repack="gate"):
    """Evolve a single packed region and yield normalized moments at each read."""
    from ._fermion_sector import _Basis, _rotate

    initial, layers, interaction = circuit
    up, down = (_Basis(spin) for spin in zip(*initial))
    shape = len(up.positions), len(down.positions)
    state = _PackedKet(shape, (up.initial, down.initial), storage, block_size)
    rotations = _rotations(layers, up, down)
    u, d = up.occupations, down.occupations
    if repack == "spin":
        def groups(c):
            return slice(c.start // block_size, (c.stop - 1) // block_size + 1)

        sweep = spin_sweep(
            np, rotations, (u, d), interaction, block_size, _rotate,
            lambda r, c: state._load(r, c, groups(c)),
            lambda r, c, tile: state._store(r, c, groups(c), tile),
        )
    weighted_up = u * interaction if np.any(interaction) and d.any() else None
    depth = 0
    for read in reads:
        while depth < read:
            if repack == "spin":
                sweep(mirrored and depth % 2)
                depth += 1
                continue
            first, last = rotations
            if mirrored and depth % 2:
                first, last = last, first
            for gate in first:
                state.hop(*gate)
            if weighted_up is not None:
                state.interact(weighted_up, d)
            for gate in last:
                state.hop(*gate)
            depth += 1
        yield read, state.moments(u, d)
