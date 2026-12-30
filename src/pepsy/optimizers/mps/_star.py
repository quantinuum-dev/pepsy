"""Direct compression of contiguous bond-two Ising stars on open block MPSs.

The caller supplies a canonical window and owns normalization, the gate queue
and the canonical center. Only the window is unpacked, in left, physical,
right order. A Z2 site needs at most four blocks keyed by its virtual charges:
the physical charge is their XOR. Open ends have a dummy even bond of size 1.
"""

import autoray as ar
import numpy as np
from quimb.tensor import decomp

# Only the private star compiler attaches this tag. Retain the actual
# identity MPO tensors for Quimb and optional overlap measurements.
GAP_TAG = "_PEPSY_STAR_IDENTITY"


def _select_ranks(spectra, chi, cutoff, adaptive=None):
    """Allocate a global rank, keeping even before odd on exact ties.

    A threshold alone can retain a degenerate multiplet beyond chi.
    Accumulate from the smallest singular values in double precision to
    resolve discarded weights near single-precision machine epsilon.
    """
    lengths = [len(s) for s in spectra]
    values = spectra[0] if len(spectra) == 1 else ar.do("concatenate", spectra)
    # Dynamic block sizes require a host decision. Transfer only the short
    # spectra, retaining the original factors and their derivatives on device.
    values = ar.to_numpy(values).astype(np.float64, copy=False)
    order = np.argsort(-values, kind="stable") if len(lengths) > 1 else None
    ordered = values if order is None else values[order]
    tail = np.cumsum(ordered[::-1] ** 2)
    total = tail[-1]
    if not np.isfinite(total) or total <= 0:
        raise FloatingPointError("Star compression requires a positive finite norm.")
    drop = np.searchsorted(tail, cutoff * total, side="left") if cutoff else 0
    keep = min(chi, max(1, len(values) - int(drop)))
    if adaptive is not None:
        # Spend extra rank only if the measured loss at the working
        # cap would reach the relaxed tolerance. Decide before slicing U,V.
        working, tolerance = adaptive
        if keep > working:
            allowed = np.searchsorted(tail, tolerance * total, side="left")
            keep = min(keep, max(working, len(values) - int(allowed)))
    lost = tail[len(values) - keep - 1] / total if keep < len(values) else 0.0
    if order is None:
        counts = (keep,)
    else:
        even = int(np.count_nonzero(order[:keep] < lengths[0]))
        counts = (even, keep - even)
    return counts, float(lost), float(total)


def _contract_dense(data, op, first, last, gap=False):
    d = data.shape[1]
    if gap:
        nl, _, nr = data.shape
        out = ar.do("zeros", (nl, 2, d, nr, 2), like=data)
        out[:, 0, :, :, 0] = data
        out[:, 1, :, :, 1] = data
        return {(0, 0): out.reshape(2 * nl, d, 2 * nr)}
    op = op.reshape(1 if first else 2, 1 if last else 2, d, d)
    dleft, dright = data.shape[0] * op.shape[0], data.shape[2] * op.shape[1]
    # Use batched matrix products for the physical leg. A generic einsum
    # otherwise loops over the two virtual branches for every amplitude.
    out = ar.do("transpose", op[None] @ data[:, None, None], (0, 1, 3, 4, 2))
    return {(0, 0): out.reshape(dleft, d, dright)}


def _contract_z2(data, op, first, last, left_end, right_end, gap=False):
    """Fuse a parity branch into each internal bond, preserving outside bases."""
    left = {0: 1} if left_end else data.indices[0].chargemap
    right = {0: 1} if right_end else data.indices[-1].chargemap
    d = op.shape[-1] // 2
    nleft, nright = sum(left.values()), sum(right.values())
    result = {}
    for key, ket in data.blocks.items():
        l = 0 if left_end else key[0]
        r = 0 if right_end else key[-1]
        ket = ket.reshape(left[l], d, right[r])
        start = left.get(0, 0) if l and not first else 0
        stop = right.get(0, 0) if r and not last else 0
        # Both branches of a star use the same even operator when a=b
        # and the same odd operator otherwise. Apply each only once per
        # ket block. A gap simply routes both branches without mixing.
        products = {}
        for a in range(1 if first else 2):
            for b in range(1 if last else 2):
                x, y = l ^ a, r ^ b
                if (x, y) not in result:
                    shape = (left[l] if first else nleft, d, right[r] if last else nright)
                    result[x, y] = ar.do("zeros", shape, like=ket)
                parity = a ^ b
                if gap:
                    if parity:
                        continue
                    value = ket
                else:
                    if parity not in products:
                        sector = (() if first else (a,)) + (() if last else (b,)) + (x ^ y, l ^ r)
                        products[parity] = op.blocks[sector].reshape(d, d) @ ket
                    value = products[parity]
                result[x, y][start : start + left[l], :, stop : stop + right[r]] = value
    return result


def _pack_z2(blocks, d, left_end, right_end):
    import symmray as sr

    left, right, native = {}, {}, {}
    for (l, r), value in blocks.items():
        nl, width, nr = value.shape
        left[l], right[r] = nl, nr
        key = (() if left_end else (l,)) + (l ^ r,) + (() if right_end else (r,))
        shape = (() if left_end else (nl,)) + (width,) + (() if right_end else (nr,))
        native[key] = value.reshape(shape)
    legs = [sr.BlockIndex({0: d // 2, 1: d // 2}, dual=False)]
    if not left_end:
        legs.insert(0, sr.BlockIndex(dict(sorted(left.items())), dual=True))
    if not right_end:
        legs.append(sr.BlockIndex(dict(sorted(right.items())), dual=False))
    return sr.Z2Array(indices=tuple(legs), charge=0, blocks=native)


def _isometry_error(matrix):
    gram = matrix.conj().T @ matrix
    error = ar.do("max", abs(gram - ar.do("eye", gram.shape[0], like=gram)))
    return float(ar.to_numpy(error))


def _join(parts, axis):
    return parts[0] if len(parts) == 1 else ar.do("concatenate", parts, axis=axis)


def _panels(blocks, svd):
    """Return one matrix for each occupied charge of the split bond."""
    axis = 0 if svd else 1
    for charge in sorted({k[axis] for k in blocks}):
        keys = sorted(k for k in blocks if k[axis] == charge)
        if svd:
            matrix = _join([blocks[k].reshape(blocks[k].shape[0], -1) for k in keys], 1)
        else:
            matrix = _join([blocks[k].reshape(-1, blocks[k].shape[-1]) for k in keys], 0)
        yield charge, keys, matrix


def _factor(matrix, svd):
    # Quimb's accelerated NumPy drivers preserve single precision.
    # No local truncation here. Both parities share the same rank budget.
    if isinstance(matrix, np.ndarray):
        if svd:
            return decomp.svd_truncated(matrix, absorb=None)
        q, _, upper = decomp.qr_stabilized(matrix)
        return q, upper
    if svd:
        return ar.do("linalg.svd", matrix, full_matrices=False)
    return ar.do("linalg.qr", matrix)


def _qr(left, right, check, factors):
    """QR across a bond and absorb R into the next site, sector by sector."""
    error = 0.0
    for r, keys, (q, upper) in factors:
        if check:
            error = max(error, _isometry_error(q))
        pos = 0
        for k in keys:
            nl, d, _ = left[k].shape
            left[k] = q[pos : pos + nl * d].reshape(nl, d, -1)
            pos += nl * d
        for k, value in right.items():
            if k[0] == r:
                right[k] = (upper @ value.reshape(value.shape[0], -1)).reshape(-1, *value.shape[1:])
    return error


def _split(left, right, check, factors, selection):
    """SVD of a center with an isometric exterior. Absorb U S to the left."""
    counts, loss, total = selection
    new_left, new_right = {}, {}
    error = 0.0
    for keep, (l, keys, (u, s, vh)) in zip(counts, factors, strict=True):
        if not keep:
            continue
        transfer = u[:, :keep] * s[:keep]
        for k, value in left.items():
            if k[1] == l:
                new_left[k] = value @ transfer
        if check:
            error = max(error, _isometry_error(vh[:keep].conj().T))
        pos = 0
        for k in keys:
            _, d, n = right[k].shape
            new_right[k] = vh[:keep, pos : pos + d * n].reshape(keep, d, n)
            pos += d * n
    return new_left, new_right, sum(counts), loss, total, error


class StarCompression:
    """Private direct replay policy for the validated CCS star stream only."""

    def __init__(
        self, length, symmetry, diagnostics, overlap_diagnostics, specialized, adaptive=None
    ):
        self.symmetry = symmetry
        self.specialized = specialized
        self.preparation_overlap = None
        self.diagnostics = diagnostics
        self.overlap_diagnostics = overlap_diagnostics
        self.adaptive = adaptive
        self.splits = [0] * (length - 1)
        self.ranks = [0] * (length - 1)
        self.rank_sum = [0] * (length - 1)
        self.expanded = [0] * (length - 1)
        self.unmet = [0] * (length - 1)
        self.loss = [0.0] * (length - 1)
        self.peak_loss = [0.0] * (length - 1)
        self.gauge_error = self.norm_error = 0.0
        self.normalization_error = 0.0
        self.checked_stars = 0

    def summary(self):
        info = {"compression": "star" if self.specialized else "quimb"}
        if self.overlap_diagnostics:
            info["last_preparation_overlap"] = (
                None if self.preparation_overlap is None else self.preparation_overlap.copy()
            )
        if not self.specialized:
            return info
        info.update(
            {
                "bond_splits": tuple(self.splits),
                "peak_bond_dimensions": tuple(self.ranks),
                "mean_bond_dimensions": tuple(
                    r / s if s else 0.0 for r, s in zip(self.rank_sum, self.splits, strict=True)
                ),
                "sum_discarded_weights": tuple(self.loss),
                "max_discarded_weights": tuple(self.peak_loss),
            }
        )
        if self.adaptive is not None:
            info.update(
                adaptive_chi=self.adaptive[0],
                adaptive_tolerance=self.adaptive[1],
                expanded_splits=tuple(self.expanded),
                tolerance_misses=tuple(self.unmet),
            )
        if self.diagnostics:
            info.update(
                checked_stars=self.checked_stars,
                max_isometry_error=self.gauge_error,
                max_norm_balance_error=self.norm_error,
                max_normalization_error=self.normalization_error,
            )
        return info

    def check_center(self, opt, site):
        """Check the unit center after Pepsy has restored the working norm."""
        if opt._current_orthog(opt.p) != (site, site):
            raise RuntimeError("Star compression lost its canonical center.")
        norm = opt._real_float(opt.p[site].norm())
        if not np.isfinite(norm) or norm <= 0:
            raise FloatingPointError("Nonfinite or zero retained star norm.")
        self.normalization_error = max(self.normalization_error, abs(norm - 1))
        self.checked_stars += 1

    def apply(self, p, mpo, sites, chi, cutoff):
        """Use the same window and rank policy as batched replay."""
        window, tensors = self.open_window(p, mpo, sites)
        for j in range(len(window) - 1):
            factors = ((r, keys, _factor(m, False)) for r, keys, m in _panels(window[j], False))
            self.qr(window, j, factors)
        previous = None
        for j in reversed(range(1, len(window))):
            factors = [(l, keys, _factor(m, True)) for l, keys, m in _panels(window[j], True)]
            selection = _select_ranks([f[2][1] for f in factors], chi, cutoff, self.adaptive)
            previous = self.split(window, j, sites[0], factors, selection, previous)
        self.close_window(p, sites[0], window, tensors, previous)

    def open_window(self, p, mpo, sites):
        """Contract the exact star within the canonical window."""
        lo, hi = sites[0], sites[-1]
        window, tensors = [], []
        for i in sites:
            left, right = i == 0, i == p.L - 1
            inds = (() if left else (p.bond(i - 1, i),)) + (p.site_ind(i),)
            if not right:
                inds += (p.bond(i, i + 1),)
            tensor, operator = p[i], mpo[i]
            op, gap = operator.data, GAP_TAG in operator.tags
            data = tensor.data if tensor.inds == inds else tensor.transpose(*inds).data
            if self.symmetry:
                blocks = _contract_z2(data, op, i == lo, i == hi, left, right, gap)
            else:
                data = data.reshape(1 if left else data.shape[0], op.shape[-1], -1)
                blocks = _contract_dense(data, op, i == lo, i == hi, gap)
            window.append(blocks)
            tensors.append((tensor, inds, op.shape[-1]))
        return window, tensors

    def qr(self, window, j, factors):
        err = _qr(window[j], window[j + 1], self.diagnostics, factors)
        self.gauge_error = max(self.gauge_error, err)

    def split(self, window, j, lo, factors, selection, previous):
        a, b, rank, loss, norm, err = _split(
            window[j - 1], window[j], self.diagnostics, factors, selection
        )
        window[j - 1], window[j] = a, b
        bond = lo + j - 1
        self.splits[bond] += 1
        self.rank_sum[bond] += rank
        if self.adaptive is not None:
            self.expanded[bond] += int(rank > self.adaptive[0])
            self.unmet[bond] += int(loss >= self.adaptive[1])
        self.ranks[bond] = max(self.ranks[bond], rank)
        self.loss[bond] += loss
        self.peak_loss[bond] = max(self.peak_loss[bond], loss)
        if self.diagnostics:
            self.gauge_error = max(self.gauge_error, err)
            if previous is not None:
                self.norm_error = max(self.norm_error, abs(norm / previous - 1))
        return norm * (1 - loss)

    def close_window(self, p, lo, window, tensors, previous):
        for j, (tensor, inds, d) in enumerate(tensors):
            left, right = lo + j == 0, lo + j == p.L - 1
            if self.symmetry:
                data = _pack_z2(window[j], d, left, right)
                if self.diagnostics:
                    data.check()
            else:
                data = window[j][0, 0]
                if left:
                    data = data[0]
                if right:
                    data = data[..., 0]
            tensor.modify(data=data, inds=inds, left_inds=inds[1:] if j else None)
        if self.diagnostics:
            # Complete the balance check for the last split, including
            # the single-bond case, before normalizing the retained ket.
            retained = float(ar.to_numpy(p[lo].norm())) ** 2
            self.norm_error = max(self.norm_error, abs(retained / previous - 1))
