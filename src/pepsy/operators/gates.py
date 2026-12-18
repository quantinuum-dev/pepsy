"""Gate-application utilities for 1D/2D/3D tensor networks."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from heapq import heappop, heappush
from numbers import Integral
import random
import re
from string import Formatter
import warnings
from itertools import count

import autoray as ar
import numpy as np
import quimb.tensor as qtn

from .._internal.cutoff import dtype_auto_cutoff
from .._internal.quimb import (
    quimb_mpo_auto_swap_function,
    require_quimb_gate_option,
)


# Symmray's cutoff-based block-SVD keeps every singular value tied with the
# global threshold. This is symmetry-respecting, but means ``max_bond`` is a
# soft cap whenever a cutoff is also supplied. Operator simple-update needs a
# predictable memory cap, so gate_simple exposes an opt-in hard total cap.
_STRICT_MAX_BOND_ACTIVE = ContextVar("pepsy_strict_max_bond_active", default=False)


def _hard_cap_blocksparse_svd(U, s, VH, max_bond):
    """Keep the globally largest ``max_bond`` retained block-SVD values.

    The input has already been filtered by Symmray's requested cutoff. Ties
    crossing the total cap are resolved deterministically by the stable block
    and in-block ordering. The result retains the symmetry sectors selected by
    that global spectrum and never has a larger total internal dimension than
    ``max_bond``.
    """
    sectors = tuple(U.sectors)
    blocks = tuple(s.get_all_blocks())
    sizes = tuple(int(ar.size(block)) for block in blocks)
    if sum(sizes) <= max_bond:
        return U, s, VH

    ranked = []
    for sector_index, block in enumerate(blocks):
        values = np.asarray(ar.to_numpy(block)).reshape(-1)
        ranked.extend(
            (-float(value), sector_index, value_index)
            for value_index, value in enumerate(values)
        )
    ranked.sort()

    kept_per_sector = [0] * len(sectors)
    for _, sector_index, _ in ranked[:max_bond]:
        kept_per_sector[sector_index] += 1

    chargemap = {}
    for (c0, c1), n_keep in zip(sectors, kept_per_sector):
        if n_keep == 0:
            U.del_block((c0, c1))
            s.del_block(c1)
            VH.del_block((c1, c1))
            continue
        U.set_block((c0, c1), U.get_block((c0, c1))[:, :n_keep])
        s.set_block(c1, s.get_block(c1)[:n_keep])
        VH.set_block((c1, c1), VH.get_block((c1, c1))[:n_keep, :])
        chargemap[c1] = n_keep

    chargemap = dict(sorted(chargemap.items()))
    U.modify(
        indices=(
            U.indices[0],
            U.indices[1].copy_with(chargemap=chargemap, subinfo=None),
        )
    )
    VH.modify(
        indices=(
            VH.indices[0].copy_with(chargemap=chargemap, subinfo=None),
            VH.indices[1],
        )
    )
    return U, s, VH


def _install_strict_blocksparse_truncation():
    """Install a context-controlled hard-cap layer over Symmray's SVD.

    This stays dormant for every existing caller. It is activated only by the
    ``strict_max_bond`` context in :func:`gate_simple` below.
    """
    try:
        from symmray.sparse import sparse_array_common as sparse_common
    except ImportError:
        return

    if getattr(sparse_common, "_pepsy_strict_max_bond_patch", False):
        return

    original = sparse_common.truncate_svd_result_blocksparse

    def truncate_with_optional_hard_cap(
        U,
        s,
        VH,
        cutoff,
        cutoff_mode,
        max_bond,
        absorb,
        renorm,
        backend=None,
        use_abs=False,
    ):
        if not (
            _STRICT_MAX_BOND_ACTIVE.get()
            and cutoff > 0.0
            and max_bond is not None
            and max_bond > 0
        ):
            return original(
                U,
                s,
                VH,
                cutoff=cutoff,
                cutoff_mode=cutoff_mode,
                max_bond=max_bond,
                absorb=absorb,
                renorm=renorm,
                backend=backend,
                use_abs=use_abs,
            )

        # First apply Symmray's numerical cutoff without an artificial cap;
        # then impose an exact global dimension budget before absorption.
        U, s, VH = original(
            U,
            s,
            VH,
            cutoff=cutoff,
            cutoff_mode=cutoff_mode,
            max_bond=-1,
            absorb=None,
            renorm=renorm,
            backend=backend,
            use_abs=use_abs,
        )
        U, s, VH = _hard_cap_blocksparse_svd(U, s, VH, int(max_bond))
        return sparse_common.absorb_svd_result(U, s, VH, absorb)

    sparse_common.truncate_svd_result_blocksparse = truncate_with_optional_hard_cap
    sparse_common._pepsy_strict_max_bond_patch = True


@contextmanager
def _strict_max_bond_context(enabled):
    if not enabled:
        yield
        return
    _install_strict_blocksparse_truncation()
    token = _STRICT_MAX_BOND_ACTIVE.set(True)
    try:
        yield
    finally:
        _STRICT_MAX_BOND_ACTIVE.reset(token)

from ..backends.convert import (
    infer_backend_converter_from_sample,
    resolve_backend_sample_data_from_tn,
)
from ..tensors.maps import OneDMap
from ..tensors.constructors import add_cycle, id_to_mpo, id_to_pepo

__all__ = [
    "gate",
    "gate_mpo_auto_swap",
    "gate_loop_cluster",
    "gate_simple",
    "renorm_gauge",
    "build_pepo_from_gates",
    "build_mpo_from_gates",
    "pauli",
    "x",
    "y",
    "z",
    "s",
    "sdg",
    "t",
    "tdg",
    "h",
    "hadamard",
    "cnot",
    "cx",
    "cy",
    "cz",
    "swap",
    "iswap",
    "phase",
    "u1",
    "u2",
    "cphase",
    "crx",
    "cry",
    "crz",
    "cu1",
    "cu2",
    "cu3",
    "rx",
    "ry",
    "rz",
    "rxx",
    "ryy",
    "rzz",
    "u3",
    "su4",
    "fsim",
    "fsimg",
]


def gate_mpo_auto_swap(
    mpo,
    G,
    where,
    *,
    dagger=False,
    swap_back=True,
    strip_exponent=False,
    contract="split",
    inplace=False,
    **compress_opts,
):
    """Prototype wrapper for Quimb's MPO auto-swap gate sandwich.

    This is deliberately separate from :func:`gate` and the MPS optimizer:
    Quimb applies the operator sandwich to an MPO, tracks its canonical form,
    and optionally swaps a long-range pair back. The wrapper performs no
    fallback or dense conversion, so unsupported Quimb versions fail at the
    explicit opt-in call rather than changing existing gate behavior.
    """
    function = quimb_mpo_auto_swap_function(mpo)
    if function is None:
        raise NotImplementedError(
            "The installed Quimb build does not provide "
            "MatrixProductOperator.gate_sandwich_with_auto_swap()."
        )
    return function(
        G,
        where,
        dagger=bool(dagger),
        swap_back=bool(swap_back),
        strip_exponent=bool(strip_exponent),
        contract=contract,
        inplace=bool(inplace),
        **compress_opts,
    )


def _stop_gradient(x):
    """Best-effort backend-agnostic stop-gradient helper."""
    try:
        return ar.do("stop_gradient", x)
    except Exception:
        return x


def _is_block_sparse_array(value):
    """Return whether ``value`` looks like a Symmray block-sparse array."""
    return hasattr(value, "blocks") and hasattr(value, "indices")


def _has_block_sparse_data(tn):
    """Return whether any tensor in ``tn`` stores block-sparse data."""
    return any(
        _is_block_sparse_array(tensor.data)
        for tensor in getattr(tn, "tensors", ())
    )


def _select_simple_update_contract(tn, gate, contract):
    """Select a split strategy that preserves block-sparse fusion metadata.

    The reduced two-site split path is often faster and works for many cases,
    including numerous Symmray workloads. However, some block-sparse MPS/PEPS
    setups have shown fusion-metadata edge cases with reduced splitting. The
    full ``split`` path is slower but is used as a conservative fallback for
    Symmray block-sparse data. Dense tensor data keeps the faster reduced path
    by default.
    """
    if contract is not None:
        contract = str(contract).strip().lower()
        if contract == "auto":
            contract = None
        elif contract not in {"split", "reduce-split"}:
            raise ValueError(
                "gate_simple() contract must be 'auto', 'split', or "
                "'reduce-split'."
            )

    if contract is None:
        if _has_block_sparse_data(tn) or _is_block_sparse_array(gate):
            return "split"
        return "reduce-split"

    return contract


from .primitives import (
    cnot,
    cphase,
    crx,
    cry,
    crz,
    cu1,
    cu2,
    cu3,
    cx,
    cy,
    cz,
    fsim,
    fsimg,
    h,
    hadamard,
    iswap,
    pauli,
    phase,
    rx,
    rxx,
    ry,
    rz,
    rzz,
    ryy,
    s,
    sdg,
    su4,
    swap,
    t,
    tdg,
    u1,
    u2,
    u3,
    x,
    y,
    z,
)


def gen_long_range_swap_path_2d(  # pylint: disable=too-many-branches,too-many-locals,too-many-statements
    ij_a, ij_b, sequence=None, *, cyclic=False, Lx=None, Ly=None
):
    """Generate a SWAP path that brings two lattice sites together."""
    ia, ja = ij_a
    ib, jb = ij_b

    if cyclic:
        if Lx is None or Ly is None:
            raise ValueError("When cyclic=True, Lx and Ly must be provided.")
        Lx = int(Lx)
        Ly = int(Ly)
        if Lx <= 0 or Ly <= 0:
            raise ValueError("Lx and Ly must be positive integers when cyclic=True.")

    def _wrapped_delta(delta, size):
        if not cyclic:
            return delta
        wrapped = delta % size
        half = size / 2
        if wrapped > half:
            wrapped -= size
        elif (size % 2 == 0) and (wrapped == half) and (delta < 0):
            wrapped -= size
        return int(wrapped)

    di = _wrapped_delta(ib - ia, Lx)
    dj = _wrapped_delta(jb - ja, Ly)

    if (di == 0) and (dj == 0):
        return

    if abs(di) + abs(dj) == 1:
        yield (ij_a, ij_b)
        return

    allowed_moves = {"av", "bv", "ah", "bh"}
    if isinstance(sequence, str) and sequence in {"auto", "smart", "min_bond"}:
        sequence = None

    if isinstance(sequence, str) and sequence not in {
        "random",
        "x_then_y",
        "xy",
        "y_then_x",
        "yx",
    }:
        warnings.warn(
            f"Unknown string sequence='{sequence}'. Falling back to default cycle.",
            RuntimeWarning,
            stacklevel=2,
        )
        sequence = None
    elif (
        (sequence is not None)
        and (sequence != "random")
        and not (isinstance(sequence, str) and (sequence in {"x_then_y", "xy", "y_then_x", "yx"}))
    ):
        sequence = tuple(sequence)
        invalid_moves = tuple(move for move in sequence if move not in allowed_moves)
        if invalid_moves:
            warnings.warn(
                f"Ignoring invalid move tokens in sequence: {invalid_moves}.",
                RuntimeWarning,
                stacklevel=2,
            )
            sequence = tuple(move for move in sequence if move in allowed_moves)
        if not sequence:
            sequence = None

    def _wrap_x(i):
        return i % Lx if cyclic else i

    def _wrap_y(j):
        return j % Ly if cyclic else j

    def apply_move(move):
        nonlocal ij_a, ij_b, ia, ja, ib, jb, di, dj
        if (move == "av") and (di != 0):
            istep = min(max(di, -1), +1)
            new_ij_a = (_wrap_x(ia + istep), ja)
            pair = (ij_a, new_ij_a)
            ij_a = new_ij_a
            ia = new_ij_a[0]
            di -= istep
            return pair

        if (move == "bv") and (di != 0):
            istep = min(max(di, -1), +1)
            new_ij_b = (_wrap_x(ib - istep), jb)
            pair = (ij_a, ij_b) if (new_ij_b == ij_a) else (ij_b, new_ij_b)
            ij_b = new_ij_b
            ib = new_ij_b[0]
            di -= istep
            return pair

        if (move == "ah") and (dj != 0):
            jstep = min(max(dj, -1), +1)
            new_ij_a = (ia, _wrap_y(ja + jstep))
            pair = (ij_a, new_ij_a)
            ij_a = new_ij_a
            ja = new_ij_a[1]
            dj -= jstep
            return pair

        if (move == "bh") and (dj != 0):
            jstep = min(max(dj, -1), +1)
            new_ij_b = (ib, _wrap_y(jb - jstep))
            pair = (ij_a, ij_b) if (new_ij_b == ij_a) else (ij_b, new_ij_b)
            ij_b = new_ij_b
            jb = new_ij_b[1]
            dj -= jstep
            return pair

        return None

    if sequence in {"x_then_y", "xy", "y_then_x", "yx"}:
        axis_order = ("x", "y") if sequence in {"x_then_y", "xy"} else ("y", "x")

        for axis in axis_order:
            if axis == "x":
                while di != 0:
                    istep = min(max(di, -1), +1)
                    new_ij_a = (_wrap_x(ia + istep), ja)
                    yield (ij_a, new_ij_a)
                    ij_a = new_ij_a
                    ia = new_ij_a[0]
                    di -= istep
            else:
                while dj != 0:
                    jstep = min(max(dj, -1), +1)
                    new_ij_a = (ia, _wrap_y(ja + jstep))
                    yield (ij_a, new_ij_a)
                    ij_a = new_ij_a
                    ja = new_ij_a[1]
                    dj -= jstep
        return

    if sequence is None:
        move_order = ("av", "bv", "ah", "bh")
    elif sequence == "random":
        move_order = ("av", "bv", "ah", "bh")
    else:
        move_order = sequence

    if sequence == "random":
        poss_moves = (random.choice(move_order) for _ in count())
        for move in poss_moves:
            pair = apply_move(move)
            if pair is not None:
                yield pair
            if di == dj == 0:
                return
    else:
        while True:
            progress_made = False
            for move in move_order:
                pair = apply_move(move)
                if pair is not None:
                    progress_made = True
                    yield pair
                if di == dj == 0:
                    return
            if not progress_made:
                raise ValueError(
                    "Stalled swap-path generation: sequence cannot reduce current site separation."
                )


def gen_long_range_swap_path_1d(x, y):
    """Generate adjacent 1D pairs to route a long-range two-site gate."""
    x = int(x)
    y = int(y)

    if x == y:
        raise ValueError("Two-site gate requires distinct site indices.")

    if abs(y - x) == 1:
        yield (x, y)
        return

    step = 1 if (y > x) else -1
    current = x
    while abs(y - current) > 1:
        nxt = current + step
        yield (current, nxt)
        current = nxt

    yield (current, y)


def gen_long_range_swap_path_3d(  # pylint: disable=too-many-branches,too-many-locals,too-many-statements
    ijk_a, ijk_b, sequence=None, *, cyclic=False, Lx=None, Ly=None, Lz=None
):
    """Generate a SWAP path that brings two 3D lattice sites together."""
    ia, ja, ka = ijk_a
    ib, jb, kb = ijk_b

    if cyclic:
        if (Lx is None) or (Ly is None) or (Lz is None):
            raise ValueError("When cyclic=True, Lx, Ly, and Lz must be provided.")
        Lx = int(Lx)
        Ly = int(Ly)
        Lz = int(Lz)
        if (Lx <= 0) or (Ly <= 0) or (Lz <= 0):
            raise ValueError("Lx, Ly, and Lz must be positive integers when cyclic=True.")

    def _wrapped_delta(delta, size):
        if not cyclic:
            return delta
        wrapped = delta % size
        half = size / 2
        if wrapped > half:
            wrapped -= size
        elif (size % 2 == 0) and (wrapped == half) and (delta < 0):
            wrapped -= size
        return int(wrapped)

    dx = _wrapped_delta(ib - ia, Lx)
    dy = _wrapped_delta(jb - ja, Ly)
    dz = _wrapped_delta(kb - ka, Lz)

    if (dx == 0) and (dy == 0) and (dz == 0):
        return

    if abs(dx) + abs(dy) + abs(dz) == 1:
        yield (ijk_a, ijk_b)
        return

    allowed_moves = {"ax", "bx", "ay", "by", "az", "bz"}
    named_axis_orders = {
        "x_then_y_then_z": ("x", "y", "z"),
        "xyz": ("x", "y", "z"),
        "x_then_z_then_y": ("x", "z", "y"),
        "xzy": ("x", "z", "y"),
        "y_then_x_then_z": ("y", "x", "z"),
        "yxz": ("y", "x", "z"),
        "y_then_z_then_x": ("y", "z", "x"),
        "yzx": ("y", "z", "x"),
        "z_then_x_then_y": ("z", "x", "y"),
        "zxy": ("z", "x", "y"),
        "z_then_y_then_x": ("z", "y", "x"),
        "zyx": ("z", "y", "x"),
    }

    if isinstance(sequence, str) and sequence in {"auto", "smart", "min_bond"}:
        sequence = None

    if isinstance(sequence, str) and (sequence not in {"random"} | set(named_axis_orders)):
        warnings.warn(
            f"Unknown string sequence='{sequence}'. Falling back to default cycle.",
            RuntimeWarning,
            stacklevel=2,
        )
        sequence = None
    elif (
        (sequence is not None)
        and (sequence != "random")
        and not (isinstance(sequence, str) and (sequence in named_axis_orders))
    ):
        sequence = tuple(sequence)
        invalid_moves = tuple(move for move in sequence if move not in allowed_moves)
        if invalid_moves:
            warnings.warn(
                f"Ignoring invalid move tokens in sequence: {invalid_moves}.",
                RuntimeWarning,
                stacklevel=2,
            )
            sequence = tuple(move for move in sequence if move in allowed_moves)
        if not sequence:
            sequence = None

    def _wrap_x(i):
        return i % Lx if cyclic else i

    def _wrap_y(j):
        return j % Ly if cyclic else j

    def _wrap_z(k):
        return k % Lz if cyclic else k

    def apply_move(move):
        nonlocal ijk_a, ijk_b, ia, ja, ka, ib, jb, kb, dx, dy, dz

        if (move == "ax") and (dx != 0):
            istep = min(max(dx, -1), +1)
            new_a = (_wrap_x(ia + istep), ja, ka)
            pair = (ijk_a, new_a)
            ijk_a = new_a
            ia = new_a[0]
            dx -= istep
            return pair

        if (move == "bx") and (dx != 0):
            istep = min(max(dx, -1), +1)
            new_b = (_wrap_x(ib - istep), jb, kb)
            pair = (ijk_a, ijk_b) if (new_b == ijk_a) else (ijk_b, new_b)
            ijk_b = new_b
            ib = new_b[0]
            dx -= istep
            return pair

        if (move == "ay") and (dy != 0):
            jstep = min(max(dy, -1), +1)
            new_a = (ia, _wrap_y(ja + jstep), ka)
            pair = (ijk_a, new_a)
            ijk_a = new_a
            ja = new_a[1]
            dy -= jstep
            return pair

        if (move == "by") and (dy != 0):
            jstep = min(max(dy, -1), +1)
            new_b = (ib, _wrap_y(jb - jstep), kb)
            pair = (ijk_a, ijk_b) if (new_b == ijk_a) else (ijk_b, new_b)
            ijk_b = new_b
            jb = new_b[1]
            dy -= jstep
            return pair

        if (move == "az") and (dz != 0):
            kstep = min(max(dz, -1), +1)
            new_a = (ia, ja, _wrap_z(ka + kstep))
            pair = (ijk_a, new_a)
            ijk_a = new_a
            ka = new_a[2]
            dz -= kstep
            return pair

        if (move == "bz") and (dz != 0):
            kstep = min(max(dz, -1), +1)
            new_b = (ib, jb, _wrap_z(kb - kstep))
            pair = (ijk_a, ijk_b) if (new_b == ijk_a) else (ijk_b, new_b)
            ijk_b = new_b
            kb = new_b[2]
            dz -= kstep
            return pair

        return None

    if isinstance(sequence, str) and (sequence in named_axis_orders):
        for axis in named_axis_orders[sequence]:
            if axis == "x":
                while dx != 0:
                    istep = min(max(dx, -1), +1)
                    new_a = (_wrap_x(ia + istep), ja, ka)
                    yield (ijk_a, new_a)
                    ijk_a = new_a
                    ia = new_a[0]
                    dx -= istep
            elif axis == "y":
                while dy != 0:
                    jstep = min(max(dy, -1), +1)
                    new_a = (ia, _wrap_y(ja + jstep), ka)
                    yield (ijk_a, new_a)
                    ijk_a = new_a
                    ja = new_a[1]
                    dy -= jstep
            elif axis == "z":
                while dz != 0:
                    kstep = min(max(dz, -1), +1)
                    new_a = (ia, ja, _wrap_z(ka + kstep))
                    yield (ijk_a, new_a)
                    ijk_a = new_a
                    ka = new_a[2]
                    dz -= kstep
        return

    if sequence is None:
        move_order = ("ax", "bx", "ay", "by", "az", "bz")
    elif sequence == "random":
        move_order = ("ax", "bx", "ay", "by", "az", "bz")
    else:
        move_order = sequence

    if sequence == "random":
        poss_moves = (random.choice(move_order) for _ in count())
        for move in poss_moves:
            pair = apply_move(move)
            if pair is not None:
                yield pair
            if dx == dy == dz == 0:
                return
    else:
        while True:
            progress_made = False
            for move in move_order:
                pair = apply_move(move)
                if pair is not None:
                    progress_made = True
                    yield pair
                if dx == dy == dz == 0:
                    return
            if not progress_made:
                raise ValueError(
                    "Stalled swap-path generation: sequence cannot reduce current site separation."
                )


def _is_auto_sequence(sequence):
    return isinstance(sequence, str) and (sequence.lower() in {"auto", "smart", "min_bond"})


def _wrapped_axis_delta(delta, size):
    """Return the shortest signed wrapped displacement along one axis."""
    if size is None:
        return int(delta)
    size = int(size)
    wrapped = int(delta) % size
    half = size / 2
    if wrapped > half:
        wrapped -= size
    elif (size % 2 == 0) and (wrapped == half) and (delta < 0):
        wrapped -= size
    return int(wrapped)


def _site_tensor_for_coord(tn, coord):
    """Return the tensor carrying a lattice site tag, if available."""
    site_tag = getattr(tn, "site_tag", None)
    if not callable(site_tag):
        return None
    try:
        return tn[site_tag(coord)]
    except (KeyError, TypeError, AttributeError):
        return None


def _tensor_index_size(tensor, ix):
    ind_size = getattr(tensor, "ind_size", None)
    if callable(ind_size):
        return int(ind_size(ix))

    inds = getattr(tensor, "inds", ())
    shape = getattr(tensor, "shape", None)
    if shape is not None and ix in inds:
        return int(shape[inds.index(ix)])

    data_shape = getattr(getattr(tensor, "data", None), "shape", None)
    if data_shape is not None and ix in inds:
        return int(data_shape[inds.index(ix)])

    return 1


def _bond_dimension_between_sites(tn, coord_a, coord_b):
    """Estimate the virtual bond dimension between two adjacent lattice sites."""
    tensor_a = _site_tensor_for_coord(tn, coord_a)
    tensor_b = _site_tensor_for_coord(tn, coord_b)
    if tensor_a is None or tensor_b is None:
        return 1

    bonds = qtn.bonds(tensor_a, tensor_b)
    if not bonds:
        return 10**12
    return max(_tensor_index_size(tensor_a, ix) for ix in bonds)


def _smart_long_range_swap_path(tn, start, target, *, cyclic=False, sizes=None):
    """Choose a shortest SWAP path with the smallest current bond bottleneck."""
    start = tuple(int(x) for x in start)
    target = tuple(int(x) for x in target)
    ndim = len(start)
    sizes = tuple(sizes or (None,) * ndim)

    if start == target:
        return []

    axis_delta_cache = {}
    distance_cache = {}
    bond_dim_cache = {}

    def _axis_delta(coord, axis):
        key = (coord, axis)
        if key not in axis_delta_cache:
            axis_delta_cache[key] = _wrapped_axis_delta(
                target[axis] - coord[axis],
                sizes[axis] if cyclic else None,
            )
        return axis_delta_cache[key]

    def _coord_distance(coord):
        if coord not in distance_cache:
            distance_cache[coord] = sum(
                abs(_axis_delta(coord, axis)) for axis in range(ndim)
            )
        return distance_cache[coord]

    def _edge_bond_dim(coord_a, coord_b):
        key = frozenset((coord_a, coord_b))
        if key not in bond_dim_cache:
            bond_dim_cache[key] = _bond_dimension_between_sites(
                tn, coord_a, coord_b
            )
        return bond_dim_cache[key]

    def _step_coord(coord, axis, step):
        coord = list(coord)
        coord[axis] += step
        if cyclic:
            coord[axis] %= int(sizes[axis])
        return tuple(coord)

    def _reconstruct_path(coord, parents):
        path = []
        while coord != start:
            prev, pair = parents[coord]
            path.append(pair)
            coord = prev
        path.reverse()
        return path

    queue = []
    counter = count()
    start_score = (0, 0, 0)
    heappush(queue, (*start_score, next(counter), start))
    best = {start: start_score}
    parents = {start: None}

    while queue:
        steps, bottleneck, total, _, coord = heappop(queue)
        if best.get(coord) != (steps, bottleneck, total):
            continue
        if coord == target:
            return _reconstruct_path(coord, parents)

        coord_distance = _coord_distance(coord)
        for axis in range(ndim):
            delta = _axis_delta(coord, axis)
            if delta == 0:
                continue
            step = 1 if delta > 0 else -1
            nxt = _step_coord(coord, axis, step)

            if _coord_distance(nxt) >= coord_distance:
                continue

            bond_dim = _edge_bond_dim(coord, nxt)
            new_score = (steps + 1, max(bottleneck, bond_dim), total + bond_dim)
            if new_score < best.get(nxt, (10**18, 10**18, 10**18)):
                best[nxt] = new_score
                parents[nxt] = (coord, (coord, nxt))
                heappush(queue, (*new_score, next(counter), nxt))

    return []


def _select_long_range_swap_path_2d(tn, start, target, *, sequence=None, cyclic=False, Lx=None, Ly=None):
    if _is_auto_sequence(sequence) and (not cyclic or (Lx is not None and Ly is not None)):
        path = _smart_long_range_swap_path(
            tn, start, target, cyclic=cyclic, sizes=(Lx, Ly)
        )
        if path:
            return path
    return list(
        gen_long_range_swap_path_2d(
            start,
            target,
            sequence=sequence,
            cyclic=cyclic,
            Lx=Lx,
            Ly=Ly,
        )
    )


def _select_long_range_swap_path_3d(
    tn, start, target, *, sequence=None, cyclic=False, Lx=None, Ly=None, Lz=None
):
    if _is_auto_sequence(sequence) and (
        not cyclic or (Lx is not None and Ly is not None and Lz is not None)
    ):
        path = _smart_long_range_swap_path(
            tn, start, target, cyclic=cyclic, sizes=(Lx, Ly, Lz)
        )
        if path:
            return path
    return list(
        gen_long_range_swap_path_3d(
            start,
            target,
            sequence=sequence,
            cyclic=cyclic,
            Lx=Lx,
            Ly=Ly,
            Lz=Lz,
        )
    )


def _path_site_tags(tn, path_pairs):
    """Return unique lattice site tags touched by a path."""
    site_tag = getattr(tn, "site_tag", None)
    if not callable(site_tag):
        return []

    tags = []
    seen = set()
    for pair in path_pairs:
        for site in pair:
            try:
                tag = site_tag(site)
            except (TypeError, ValueError):
                continue
            if tag not in seen:
                tags.append(tag)
                seen.add(tag)
    return tags


def _unique_path_pairs(path_pairs):
    """Return unique undirected path pairs, preserving first-seen order."""
    pairs = []
    seen = set()
    for a, b in path_pairs:
        key = frozenset((a, b))
        if key in seen:
            continue
        pairs.append((a, b))
        seen.add(key)
    return pairs


def _maybe_canonize_path(
    tn,
    path_pairs,
    *,
    path_canonize=False,
    path_canonize_distance=1,
    path_canonize_opts=None,
):
    """Canonize once around the full path touched by a routed gate."""
    if not path_canonize:
        return

    canonize_around = getattr(tn, "canonize_around_", None)
    if not callable(canonize_around):
        return

    tags = _path_site_tags(tn, path_pairs)
    if not tags:
        return

    max_distance = path_canonize_distance
    if isinstance(path_canonize, Integral) and not isinstance(path_canonize, bool):
        max_distance = int(path_canonize)

    opts = dict(path_canonize_opts or {})
    opts.setdefault("which", "any")
    opts.setdefault("max_distance", max_distance)
    canonize_around(tags, **opts)


def _maybe_compress_path(
    tn,
    path_pairs,
    *,
    path_compress=False,
    max_bond=None,
    cutoff=1.0e-12,
    path_compress_canonize_distance=0,
    path_compress_opts=None,
):
    """Optionally clean up only the bonds traversed by a routed gate path."""
    if not path_compress:
        return

    compress_between = getattr(tn, "compress_between", None)
    site_tag = getattr(tn, "site_tag", None)
    if not callable(compress_between) or not callable(site_tag):
        return

    opts = dict(path_compress_opts or {})
    opts.setdefault("canonize_distance", path_compress_canonize_distance)

    for site_a, site_b in _unique_path_pairs(path_pairs):
        try:
            compress_between(
                site_tag(site_a),
                site_tag(site_b),
                max_bond=max_bond,
                cutoff=cutoff,
                **opts,
            )
        except (KeyError, TypeError, ValueError):
            continue


def _local_split_opts(max_bond):
    """Return split/compression kwargs for quimb gate calls."""
    if max_bond is None:
        return {}
    return {"max_bond": int(max_bond)}


def _normalize_where_arg_1d(where):
    """Normalize one-site and two-site where specs for 1D gate application."""
    if isinstance(where, Integral):
        return (int(where),)

    if isinstance(where, (tuple, list)) and where and all(
        isinstance(v, Integral) for v in where
    ):
        if len(where) not in (1, 2):
            raise ValueError("1D where must contain one or two integer site indices.")
        return tuple(int(v) for v in where)

    raise ValueError("Invalid 1D where specification.")


def _is_explicit_index_where(where):
    """Return True when ``where`` is already explicit TN index name(s)."""
    return isinstance(where, str) or (
        isinstance(where, (tuple, list))
        and where
        and all(isinstance(site, str) for site in where)
    )


def _ind_id_arity(ind_id):
    """Return how many replacement fields appear in ``ind_id``."""
    return sum(1 for _, field_name, _, _ in Formatter().parse(ind_id) if field_name is not None)


def _format_ind_id(ind_id, site):
    """Format one index name from ``ind_id`` and site coordinate(s)."""
    site_arity = len(site) if isinstance(site, (tuple, list)) else 1
    id_arity = _ind_id_arity(ind_id)
    if id_arity != site_arity:
        if isinstance(site, (tuple, list)):
            site_str = "(" + ", ".join(str(int(v)) for v in site) + ")"
        else:
            site_str = str(int(site))
        raise ValueError(
            f"ind_id={ind_id!r} is incompatible with site coordinate {site_str}. "
            "Use one placeholder for 1D (e.g. 'b{}'), two for 2D (e.g. 'b{},{}'), "
            "and three for 3D (e.g. 'b{},{},{}')."
        )

    try:
        if isinstance(site, (tuple, list)):
            return ind_id.format(*[int(v) for v in site])
        return ind_id.format(int(site))
    except (TypeError, ValueError, IndexError, KeyError) as exc:
        if isinstance(site, (tuple, list)):
            site_str = "(" + ", ".join(str(int(v)) for v in site) + ")"
        else:
            site_str = str(int(site))
        raise ValueError(
            f"ind_id={ind_id!r} is incompatible with site coordinate {site_str}. "
            "Use one placeholder for 1D (e.g. 'b{}'), two for 2D (e.g. 'b{},{}'), "
            "and three for 3D (e.g. 'b{},{},{}')."
        ) from exc


def _physical_index_for_site(tn, site, ind_id=None):
    """Return the current physical index name for a lattice site."""
    if ind_id is not None:
        return _format_ind_id(ind_id, site)

    site_ind = getattr(tn, "site_ind", None)
    if callable(site_ind):
        try:
            if isinstance(site, (tuple, list)):
                return site_ind(*site)
            return site_ind(site)
        except TypeError:
            return site_ind(site)

    if isinstance(site, (tuple, list)):
        if len(site) == 2:
            return _format_ind_id("k{},{}", site)
        if len(site) == 3:
            return _format_ind_id("k{},{},{}", site)
    elif isinstance(site, Integral):
        return _format_ind_id("k{}", site)

    raise ValueError(
        "Cannot infer physical index for routed SWAP. Pass ind_id explicitly "
        "or use a tensor network with a site_ind method."
    )


def _physical_index_size_for_site(tn, site, ind_id=None):
    """Return the live physical-index dimension for one lattice site."""
    ix = _physical_index_for_site(tn, site, ind_id)

    ind_size = getattr(tn, "ind_size", None)
    if callable(ind_size):
        try:
            return int(ind_size(ix))
        except (KeyError, TypeError, ValueError):
            pass

    tensor = _site_tensor_for_coord(tn, site)
    if tensor is not None and ix in getattr(tensor, "inds", ()):
        return _tensor_index_size(tensor, ix)

    # Keep compatibility with generic or mocked TNs that cannot report physical
    # index sizes. This matches the old routed-SWAP assumption while real PEPS
    # and MPS objects take the dimension-aware path above.
    return 2


def _rectangular_swap_gate(dim_a, dim_b, *, dtype="complex128"):
    """Build the exact SWAP from d_a x d_b to d_b x d_a."""
    dim_a = int(dim_a)
    dim_b = int(dim_b)
    if dim_a <= 0 or dim_b <= 0:
        raise ValueError("SWAP dimensions must be positive integers.")

    swap_gate = np.zeros((dim_b, dim_a, dim_a, dim_b), dtype=dtype)
    for ia in range(dim_a):
        for ib in range(dim_b):
            swap_gate[ib, ia, ia, ib] = 1
    return swap_gate


def _is_symmray_array(value):
    """Return whether ``value`` looks like a Symmray block-sparse array."""
    return hasattr(value, "blocks") and hasattr(value, "indices")


def _symmray_sample_data_from_tn(tn):
    """Return representative Symmray array data from a tensor network."""
    tensor_map = getattr(tn, "tensor_map", None)
    if tensor_map:
        tensors = tensor_map.values()
    else:
        try:
            tensors = tuple(tn)
        except TypeError:
            tensors = ()

    for tensor in tensors:
        data = getattr(tensor, "data", None)
        if _is_symmray_array(data):
            return data
    return None


def _is_native_fermionic_array(value):
    """Return whether ``value`` is a native Symmray fermionic array."""
    return _is_symmray_array(value) and getattr(
        value, "fermionic", type(value).__name__.endswith("FermionicArray")
    )


def _is_operator_tensor_network(tn):
    """Return whether ``tn`` exposes distinct upper and lower site legs."""
    return (
        callable(getattr(tn, "upper_ind", None))
        and callable(getattr(tn, "lower_ind", None))
    )


def _operator_ind_id(tn, which, arity):
    """Return an operator's live upper/lower physical-index format."""
    attr = "upper_ind_id" if which == "upper" else "lower_ind_id"
    return getattr(tn, attr, _ind_id_from_which(which, arity))


def _operator_which_from_ind_id(tn, ind_id):
    """Map an explicit operator physical-index format to its side."""
    if ind_id == getattr(tn, "upper_ind_id", None):
        return "upper"
    if ind_id == getattr(tn, "lower_ind_id", None):
        return "lower"
    raise ValueError(
        "gate_simple() ind_id for an operator tensor network must match its "
        "upper_ind_id or lower_ind_id. Prefer which='upper' or 'lower'."
    )


def _symmray_index_map_for_tn_ind(tn, ind):
    """Return the Symmray charge map for a live tensor-network index."""
    tensor_ids = getattr(tn, "ind_map", {}).get(ind, ())
    tensors = []
    tensor_map = getattr(tn, "tensor_map", {})
    for tid in tensor_ids:
        try:
            tensors.append(tensor_map[tid])
        except KeyError:
            continue
    if not tensors:
        try:
            tensors = tuple(tn)
        except TypeError:
            tensors = ()

    for tensor in tensors:
        data = getattr(tensor, "data", None)
        if not _is_symmray_array(data) or ind not in getattr(tensor, "inds", ()):
            continue
        axis = tensor.inds.index(ind)
        return dict(data.indices[axis].chargemap)

    raise ValueError(f"Could not infer Symmray charge map for index {ind!r}.")


def _symmray_dense_index_map_from_chargemap(chargemap):
    """Expand ``{charge: size}`` into Symmray's ``{dense_index: charge}``."""
    index_map = {}
    dense_index = 0
    for charge, size in dict(chargemap).items():
        for _ in range(int(size)):
            index_map[dense_index] = charge
            dense_index += 1
    return index_map


def _symmray_dense_gate_from_site_maps(
    tn,
    gate,
    output_sites,
    input_sites,
    ind_id,
    *,
    inferred_converter=None,
):
    """Convert a dense site gate to a Symmray array using live site sectors."""
    sample = _symmray_sample_data_from_tn(tn)
    if sample is None:
        return None

    index_maps = []
    for site in tuple(output_sites) + tuple(input_sites):
        ind = _physical_index_for_site(tn, site, ind_id)
        index_maps.append(
            _symmray_dense_index_map_from_chargemap(
                _symmray_index_map_for_tn_ind(tn, ind)
            )
        )

    nout = len(tuple(output_sites))
    nin = len(tuple(input_sites))
    array_cls = type(sample)
    kwargs = {}
    if array_cls.__name__ in {"AbelianArray", "FermionicArray"}:
        symmetry = getattr(sample, "symmetry", None)
        if symmetry is not None:
            kwargs["symmetry"] = symmetry

    # Symmray product symmetries (for example ``U1U1`` and ``Z2Z2``) use
    # tuple-valued charges.  ``charge=0`` is only valid for scalar symmetries;
    # use the neutral charge with the same shape as the live physical sectors.
    sample_charge = next(iter(index_maps[0].values()), 0)
    zero_charge = (
        tuple(0 for _ in sample_charge)
        if isinstance(sample_charge, tuple)
        else 0
    )

    if hasattr(gate, "to_dense"):
        gate = gate.to_dense()
    dense_gate = np.asarray(ar.to_numpy(gate))
    if inferred_converter is not None:
        dense_gate = inferred_converter(dense_gate)

    return array_cls.from_dense(
        dense_gate,
        index_maps=tuple(index_maps),
        duals=(False,) * nout + (True,) * nin,
        charge=zero_charge,
        **kwargs,
    )


def _symmray_swap_gate_for_site_pair(
    tn,
    site_a,
    site_b,
    *,
    ind_id=None,
    dtype="complex128",
    inferred_converter=None,
):
    """Return a Symmray block-sparse SWAP for two live physical site legs."""
    sample = _symmray_sample_data_from_tn(tn)
    if sample is None:
        return None

    dim_a = _physical_index_size_for_site(tn, site_a, ind_id)
    dim_b = _physical_index_size_for_site(tn, site_b, ind_id)
    dense_swap = _rectangular_swap_gate(dim_a, dim_b, dtype=dtype)
    return _symmray_dense_gate_from_site_maps(
        tn,
        dense_swap,
        output_sites=(site_b, site_a),
        input_sites=(site_a, site_b),
        ind_id=ind_id,
        inferred_converter=inferred_converter,
    )


def _convert_internal_gate_to_backend(gate, inferred_converter):
    """Best-effort conversion for internally generated exact gates."""
    if inferred_converter is None:
        return gate
    try:
        return inferred_converter(gate)
    except (TypeError, ValueError):
        return gate


def _swap_gate_for_site_pair(
    tn,
    site_a,
    site_b,
    *,
    ind_id=None,
    dtype="complex128",
    inferred_converter=None,
):
    """Return a SWAP tensor matching the sites' current physical dimensions."""
    symmray_swap = _symmray_swap_gate_for_site_pair(
        tn,
        site_a,
        site_b,
        ind_id=ind_id,
        dtype=dtype,
        inferred_converter=inferred_converter,
    )
    if symmray_swap is not None:
        return symmray_swap

    dim_a = _physical_index_size_for_site(tn, site_a, ind_id)
    dim_b = _physical_index_size_for_site(tn, site_b, ind_id)
    swap_gate = _rectangular_swap_gate(dim_a, dim_b, dtype=dtype)
    return _convert_internal_gate_to_backend(swap_gate, inferred_converter)


def _normalize_gate_which(which, *, allow_both=False):
    """Normalize an upper/lower layer selector."""
    if which is None:
        return None

    which_norm = str(which).strip().lower()
    if which_norm not in (("upper", "lower", "both") if allow_both else ("upper", "lower")):
        raise ValueError("which must be 'upper' or 'lower' (case-insensitive).")
    return which_norm


def _pair_pepo_gate_entries(gates, state, which=None, *, fuse_pepo_legs=False):
    """Pair adjacent opposite-leg actions on the same 2D bond without moving gates."""
    def sites(where):
        if (isinstance(where, (tuple, list)) and len(where) == 2
                and all(isinstance(s, (tuple, list)) and len(s) == 2 for s in where)):
            return tuple(map(tuple, where))
        return None

    index = 0
    while index < len(gates):
        gate, where, side = gates[index]
        first = sites(where)
        side = _normalize_gate_which(side if side is not None else which, allow_both=True) or 'upper'
        if fuse_pepo_legs and side != 'both' and first is not None and index+1 < len(gates):
            other, other_where, other_side = gates[index+1]
            second = sites(other_where)
            other_side = _normalize_gate_which(
                other_side if other_side is not None else which, allow_both=True) or 'upper'
            if second is not None and set(first) == set(second) and {side, other_side} == {'upper', 'lower'}:
                if first != second:
                    dims = [state.ind_size(getattr(state, f'{other_side}_ind')(*s)) for s in second]
                    other = ar.do('transpose', ar.do('reshape', other, (*dims, *dims)), (1, 0, 3, 2))
                pair = (gate, other) if side == 'upper' else (other, gate)
                yield index+2, (pair, first, 'both'), (index+1, index+2)
                index += 2
                continue
        yield index+1, gates[index], (index+1,)
        index += 1


def _ind_id_from_which(which, arity):
    """Return the physical-index format corresponding to *which* and arity."""
    which_norm = _normalize_gate_which(which)
    if which_norm is None:
        return None

    prefix = "k" if which_norm == "upper" else "b"
    if arity == 1:
        return f"{prefix}{{}}"
    if arity == 2:
        return f"{prefix}{{}},{{}}"
    if arity == 3:
        return f"{prefix}{{}},{{}},{{}}"
    raise ValueError("which can only be mapped for 1D, 2D, or 3D coordinates.")


def _validate_gate_target_inds_exist(tn, where_norm, ind_id):
    """Raise a clear error when derived physical indices are missing."""
    outer_inds_fn = getattr(tn, "outer_inds", None)
    if not callable(outer_inds_fn):
        return

    outer_inds = set(outer_inds_fn())
    if not outer_inds:
        return

    if where_norm and all(isinstance(v, Integral) for v in where_norm):
        target_inds = [_format_ind_id(ind_id, site) for site in where_norm]
    else:
        target_inds = [_format_ind_id(ind_id, site) for site in where_norm]

    missing = [ind for ind in target_inds if ind not in outer_inds]
    if missing:
        missing_str = ", ".join(sorted(set(missing)))
        raise ValueError(
            "Could not find target physical indices in tn.outer_inds(): "
            f"{missing_str}. If your TN uses non-'k' physical index names, "
            "pass ind_id explicitly (for example ind_id='b{}')."
        )


def _tn_lattice_arity_hint(tn):
    """Infer likely lattice-coordinate arity from TN outer index names."""
    outer_inds_fn = getattr(tn, "outer_inds", None)
    if not callable(outer_inds_fn):
        return None

    candidates = []
    for ind in outer_inds_fn():
        match = re.match(r"^.*?(-?\d+(?:,-?\d+)*)$", str(ind))
        if match is not None:
            arity = len(match.group(1).split(","))
            candidates.append(arity)

    if not candidates:
        return None

    counts = {}
    for arity in candidates:
        counts[arity] = counts.get(arity, 0) + 1
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0]


def _infer_where_arity_for_gate(tn, where):
    """Infer if ``where`` is intended for 1D, 2D, or 3D gate application."""
    outer_hint = None

    def _get_outer_hint():
        nonlocal outer_hint
        if outer_hint is None:
            outer_hint = _tn_lattice_arity_hint(tn)
        return outer_hint

    if isinstance(where, Integral):
        if hasattr(tn, "Lz"):
            return None
        if hasattr(tn, "Lx") and hasattr(tn, "Ly"):
            return None
        if (_get_outer_hint() or 0) >= 2:
            return None
        return 1

    if not isinstance(where, (tuple, list)):
        return None
    if not where:
        return None

    if len(where) == 1 and _is_lattice_coord(where[0], 2):
        return 2

    if len(where) == 1 and _is_lattice_coord(where[0], 3):
        return 3

    if len(where) == 2 and _is_lattice_coord(where[0], 2) and _is_lattice_coord(where[1], 2):
        return 2

    if len(where) == 2 and _is_lattice_coord(where[0], 3) and _is_lattice_coord(where[1], 3):
        return 3

    if all(isinstance(v, Integral) for v in where):
        if len(where) == 1:
            if hasattr(tn, "Lz"):
                return None
            if hasattr(tn, "Lx") and hasattr(tn, "Ly"):
                return None
            if (_get_outer_hint() or 0) >= 2:
                return None
            return 1
        if len(where) == 2:
            if hasattr(tn, "Lz"):
                return None
            if hasattr(tn, "Lx") and hasattr(tn, "Ly"):
                return 2
            outer_hint = _get_outer_hint()
            if (outer_hint is not None) and (outer_hint >= 2):
                return 2
            return 1
        if len(where) == 3:
            if hasattr(tn, "Lz"):
                return 3
            outer_hint = _get_outer_hint()
            if (outer_hint is not None) and (outer_hint >= 3):
                return 3
            return None
        return len(where)

    if isinstance(where[0], (tuple, list)) and where[0] and all(
        isinstance(v, Integral) for v in where[0]
    ):
        if len(where[0]) == 1:
            if hasattr(tn, "Lz"):
                return None
            if hasattr(tn, "Lx") and hasattr(tn, "Ly"):
                return None
            if (_get_outer_hint() or 0) >= 2:
                return None
        return len(where[0])

    return None


def _looks_like_where_payload(where):
    """Return True when ``where`` matches valid 1D/2D/3D location shapes."""
    if where is None:
        return False

    if isinstance(where, Integral):
        return True

    if _is_explicit_index_where(where):
        return True

    if not isinstance(where, (tuple, list)) or len(where) == 0:
        return False

    # 1D site tuples like (i,) or (i, j)
    if all(isinstance(v, Integral) for v in where):
        return len(where) in (1, 2, 3)

    # Coordinate tuples like ((i, j),), ((i0, j0), (i1, j1)), etc.
    if all(
        isinstance(site, (tuple, list))
        and len(site) > 0
        and all(isinstance(v, Integral) for v in site)
        for site in where
    ):
        return len(where[0]) in (1, 2, 3)

    return False


def _looks_like_gate_where_pair_entry(item, *, allow_which=False, allow_both=False):
    """Return True when ``item`` has canonical ``(gate, where[, which])`` shape."""
    if (
        allow_which
        and isinstance(item, tuple)
        and len(item) == 3
        and not isinstance(item[0], (Integral, float, complex, str, bytes, bool))
        and _looks_like_where_payload(item[1])
    ):
        try:
            _normalize_gate_which(item[2], allow_both=allow_both)
        except ValueError:
            return False
        return True

    return (
        isinstance(item, tuple)
        and len(item) == 2
        and not isinstance(item[0], (Integral, float, complex, str, bytes, bool))
        and _looks_like_where_payload(item[1])
    )


def _looks_like_where_stream(where):
    """Return True when ``where`` resembles a stream of location payloads."""
    return (
        isinstance(where, (tuple, list))
        and len(where) > 0
        and any(not isinstance(w, Integral) for w in where)
        and all(_looks_like_where_payload(w) for w in where)
    )


def _looks_like_parallel_gate_where_alias(gates, where):
    """Detect legacy alias ``(G_list, where_list)`` for bundled streams."""
    return (
        isinstance(gates, (tuple, list))
        and len(gates) > 0
        and isinstance(where, (tuple, list))
        and len(where) > 0
        and (len(gates) == len(where))
        and _looks_like_where_stream(where)
    )


def _normalize_gate_entries(
    gates, where=None, *, allow_empty=True, allow_which=False, allow_both=False
):
    """Normalize gate input into canonical entries.

    With ``allow_which=False`` entries have shape ``(gate, where)``. With
    ``allow_which=True`` entries have shape ``(gate, where, which_or_None)``
    and bundled stream entries may use ``(gate, where, "upper"|"lower")``.
    """
    if gates is None:
        if allow_empty and where is None:
            return []
        raise ValueError("gates must not be None.")

    if where is not None:
        if _looks_like_gate_where_pair_entry(gates, allow_which=allow_which, allow_both=allow_both):
            raise ValueError(
                "Do not pass a separate where when gates is already a bundled entry."
            )
        if isinstance(gates, (tuple, list)) and len(gates) > 0:
            if all(
                _looks_like_gate_where_pair_entry(item, allow_which=allow_which, allow_both=allow_both)
                for item in gates
            ):
                raise ValueError(
                    "Do not pass a separate where when gates is already a bundled stream. "
                    "Use ((gate, where), ...) or ((gate, where, which), ...)."
                )
            if (
                len(gates) > 1
                and isinstance(where, (tuple, list))
                and not _looks_like_gate_where_pair_entry(
                    gates, allow_which=allow_which, allow_both=allow_both
                )
            ):
                raise ValueError(
                    "For multiple gates, use a bundled stream "
                    "instead of parallel gates/where lists."
                )
            if _looks_like_parallel_gate_where_alias(gates, where):
                raise ValueError(
                    "For multiple gates, use a bundled stream "
                    "instead of parallel gates/where lists."
                )
        if allow_which:
            return [(gates, where, None)]
        return [(gates, where)]

    if _looks_like_gate_where_pair_entry(gates, allow_which=allow_which, allow_both=allow_both):
        gate_i, where_i = gates[0], gates[1]
        if _looks_like_parallel_gate_where_alias(gate_i, where_i):
            raise ValueError(
                "Bundled gate streams must use exact entry shape; "
                "the alias (gates, wheres) is not allowed."
            )
        if allow_which and len(gates) == 3:
            raise ValueError(
                "Single bundled triple alias (gate, where, which) is not allowed. "
                "Pass a single gate as gate(..., gate, where=where, which=which), "
                "or use bundled stream ((gate, where, which), ...)."
            )
        raise ValueError(
            "Single bundled pair alias (gate, where) is not allowed. "
            "Pass a single gate as gate(..., gate, where=where), or use "
            "bundled stream ((gate, where), ...)."
        )

    if isinstance(gates, (tuple, list)):
        if len(gates) == 0:
            if allow_empty:
                return []
            raise ValueError("gates must not be empty.")

        if all(
            _looks_like_gate_where_pair_entry(item, allow_which=allow_which, allow_both=allow_both)
            for item in gates
        ):
            if allow_which:
                return [
                    (item[0], item[1], _normalize_gate_which(item[2], allow_both=allow_both)
                     if len(item) == 3 else None)
                    for item in gates
                ]
            return [(item[0], item[1]) for item in gates]
        if any(
            _looks_like_gate_where_pair_entry(item, allow_which=allow_which, allow_both=allow_both)
            for item in gates
        ):
            raise ValueError(
                "Bundled gate stream entries must all have exact shape "
                "(gate, where) or (gate, where, which)."
            )
        if (
            isinstance(gates, list)
            and len(gates) == 2
            and _looks_like_where_payload(gates[1])
        ):
            raise ValueError(
                "Single bundled pair alias (gate, where) is not allowed. "
                "Pass a single gate as gate(..., gate, where=where), or use "
                "bundled stream ((gate, where), ...)."
            )
        if (
            allow_which
            and isinstance(gates, list)
            and len(gates) == 3
            and _looks_like_where_payload(gates[1])
        ):
            raise ValueError(
                "Single bundled triple alias (gate, where, which) is not allowed. "
                "Pass a single gate as gate(..., gate, where=where, which=which), "
                "or use bundled stream ((gate, where, which), ...)."
            )
        if len(gates) > 1:
            raise ValueError(
                "For multiple gates, use bundled stream ((gate, where), ...)."
            )

    raise ValueError(
        "where must be provided for a single gate, or use bundled stream "
        "((gate, where), ...)."
    )


def _resolve_gate_cutoff(tn, cutoff):
    """Resolve policy at the public boundary without converting tensor data."""
    if isinstance(cutoff, str) and cutoff.strip().lower() == "auto":
        sample = resolve_backend_sample_data_from_tn(tn)
        return dtype_auto_cutoff(getattr(sample, "dtype", "complex128"))
    try:
        cutoff = float(cutoff)
    except (TypeError, ValueError) as exc:
        raise ValueError("cutoff must be 'auto' or a non-negative number.") from exc
    if not np.isfinite(cutoff) or cutoff < 0:
        raise ValueError("cutoff must be 'auto' or a non-negative number.")
    return cutoff


def _resolve_gate_cutoff_mode(mode):
    if mode is None or (isinstance(mode, str) and mode.strip().lower() == "auto"):
        return "rsum2"
    return mode


def gate(tn, gates, where=None, which=None, dagger=False, transpose=False, **kwargs):
    """Apply one or many gates with automatic 1D/2D/3D dispatch.

    Parameters
    ----------
    tn : qtn.TensorNetwork
        Input tensor network.
    gates : array_like | tuple | sequence
        Gate payload. Use ``gate(tn, G, where=...)`` for a single gate, or
        ``gate(tn, ((G1, where1), (G2, where2), ...))`` for bundled gates.
        The single bundled alias ``(gate, where)`` is rejected to avoid
        ambiguity with a plain rank-2 gate tensor.
    where : object, optional
        Target location for single-gate form.
        - 1D: ``1``, ``(1,)``, ``(1, 2)``
        - 2D: ``(i, j)``, ``((i, j),)``, ``((i0, j0), (i1, j1))``
        - 3D: ``(i, j, k)``, ``((i, j, k),)``, ``((...), (...))``
        - explicit physical index names: ``"k3"`` or ``("b0", "b1")``
    which : {"upper", "lower"} | None, optional
        Select the live upper or lower physical indices of an operator.
        A gate ``G`` on the lower indices implements right multiplication
        by ``G.T``. Bundled stream entries may override the selector with
        ``(gate, where, which)``. Explicit ``ind_id`` still wins for entries
        without their own ``which`` value.
    **kwargs
        Forwarded to the selected implementation. Common options include
        ``ind_id``, ``contract``, ``cutoff``, ``max_bond``, ``inplace``,
        optional final compression controls ``chi`` / ``chi_cutoff``, and
        route-local controls ``path_canonize`` / ``path_compress``. Use
        ``max_bond`` for the per-SWAP/per-gate local split truncation;
        ``chi`` is a final whole-network compression pass after the stream.
        ``cutoff="auto"`` (default) uses the input network dtype: 1e-12 for
        float64/complex128, 1e-6 for float32/complex64, and 1e-3 for 16-bit
        data. ``cutoff_mode="auto"`` (default) resolves to ``"rsum2"``.
        Explicit numeric cutoffs override the dtype policy. ``chi_cutoff``
        also defaults to ``"auto"``; ``path_compress_cutoff=None`` inherits
        the resolved gate cutoff, while ``"auto"`` uses the dtype policy.

    Returns
    -------
    qtn.TensorNetwork
        Updated tensor network. If ``inplace=False``, a copy is returned.

    Notes
    -----
    User-provided gates are applied as-is; backend coercion is not performed for
    gate tensors. Provide TN and gate tensors on compatible backends explicitly.
    For one-site gates, ``contract`` is normalized to a boolean mode:
    non-boolean values are treated as ``True``.
    Internal SWAP tensors used for long-range routing infer the current
    physical dimensions of each adjacent pair and are backend-aligned from the
    TN sample data when available.
    For nonlocal two-site gates, long-range SWAP routing is used in 1D/2D/3D
    when ``contract`` is ``"split"`` or ``"reduce-split"``. For other contract
    modes, the gate is applied directly to the requested endpoints.
    By default, 2D/3D routing uses ``sequence="auto"`` to choose a shortest
    route with the smallest current virtual-bond bottleneck, and
    ``contract="reduce-split"`` for quimb's reduced two-site split path. Pass
    an explicit deterministic sequence or contract mode to force a particular
    route or split strategy.
    The efficient routed pattern is::

        gate(
            peps,
            G,
            where,
            max_bond=chi,
            cutoff=cutoff,
            path_canonize=True,
            path_compress=False,
        )

    Here ``path_canonize=True`` performs one local canonization around the full
    route before the SWAP/gate/SWAP-back sequence. Each local split already
    receives ``max_bond``; ``path_compress=True`` is only an extra cleanup pass
    over the route bonds after the sequence.
    """
    entries = _normalize_gate_entries(
        gates, where=where, allow_empty=True, allow_which=True
    )
    if dagger:
        require_quimb_gate_option("dagger")
    if transpose:
        require_quimb_gate_option("transpose")
    opts = dict(kwargs)
    if dagger:
        opts["dagger"] = True
    if transpose:
        opts["transpose"] = True
    opts["cutoff"] = _resolve_gate_cutoff(tn, opts.get("cutoff", "auto"))
    opts["cutoff_mode"] = _resolve_gate_cutoff_mode(opts.get("cutoff_mode", "auto"))
    if opts.get("path_compress_cutoff") is not None:
        opts["path_compress_cutoff"] = _resolve_gate_cutoff(tn, opts["path_compress_cutoff"])
    inplace = opts.pop("inplace", True)
    chi = opts.pop("chi", None)
    chi_cutoff = _resolve_gate_cutoff(tn, opts.pop("chi_cutoff", "auto"))
    which_default = _normalize_gate_which(which)
    if "gauges" in opts or "renorm" in opts or "smudge" in opts:
        raise TypeError(
            "gate() no longer accepts 'gauges'/'renorm'/'smudge'. "
            "Use pepsy.gate_simple(tn, G, where, gauges, ...) instead."
        )

    tn_work = tn if inplace else (tn.copy() if hasattr(tn, "copy") else tn)
    if not entries:
        _apply_chi_compression(tn_work, chi=chi, chi_cutoff=chi_cutoff)
        return tn_work

    for gate_payload, where_payload, which_payload in entries:
        if _is_explicit_index_where(where_payload):
            inds = [where_payload] if isinstance(where_payload, str) else list(where_payload)
            opts_local = dict(opts)
            opts_local.pop("ind_id", None)
            if len(inds) == 1:
                contract_mode = opts_local.get("contract", True)
                if not isinstance(contract_mode, bool):
                    contract_mode = True
                opts_local["contract"] = contract_mode
            tn_work = qtn.tensor_network_gate_inds(
                tn_work,
                gate_payload,
                inds,
                inplace=True,
                **opts_local,
            )
            continue

        arity = _infer_where_arity_for_gate(tn_work, where_payload)
        if arity == 1:
            opts_local = dict(opts)
            opts_local.setdefault("contract", "split-gate")
            if which_payload is not None:
                opts_local["ind_id"] = _operator_ind_id(tn_work, which_payload, 1)
            elif (which_default is not None) and ("ind_id" not in opts_local):
                opts_local["ind_id"] = _operator_ind_id(tn_work, which_default, 1)
            where_norm = _normalize_where_arg_1d(where_payload)
            if len(where_norm) == 1 and not isinstance(opts_local.get("contract"), bool):
                opts_local["contract"] = True
            ind_id = opts_local.get("ind_id", "k{}")
            _validate_gate_target_inds_exist(tn_work, where_norm, ind_id)

            # Generic TNs without 1D lattice metadata should use direct index application.
            if not hasattr(tn_work, "L"):
                inds = [_format_ind_id(ind_id, site) for site in where_norm]
                opts_local.pop("ind_id", None)
                opts_local.pop("site_tags", None)
                opts_local.pop("dtype", None)
                tn_work = qtn.tensor_network_gate_inds(
                    tn_work,
                    gate_payload,
                    inds,
                    inplace=True,
                    **opts_local,
                )
            else:
                tn_work = _apply_gate_1d(
                    tn_work,
                    gate_payload,
                    where_norm,
                    inplace=True,
                    **opts_local,
                )
            continue

        if arity == 2:
            opts_local = dict(opts)
            opts_local.setdefault("contract", "reduce-split")
            if which_payload is not None:
                opts_local["ind_id"] = _operator_ind_id(tn_work, which_payload, 2)
            elif (which_default is not None) and ("ind_id" not in opts_local):
                opts_local["ind_id"] = _operator_ind_id(tn_work, which_default, 2)
            where_norm = _normalize_where_arg_2d(where_payload)
            if len(where_norm) == 1 and not isinstance(opts_local.get("contract"), bool):
                opts_local["contract"] = True
            _validate_gate_target_inds_exist(
                tn_work,
                where_norm,
                opts_local.get("ind_id", "k{},{}"),
            )
            tn_work = _apply_gate_2d(tn_work, gate_payload, where_norm, **opts_local)
            continue

        if arity == 3:
            opts_local = dict(opts)
            opts_local.setdefault("contract", "reduce-split")
            if which_payload is not None:
                opts_local["ind_id"] = _operator_ind_id(tn_work, which_payload, 3)
            elif (which_default is not None) and ("ind_id" not in opts_local):
                opts_local["ind_id"] = _operator_ind_id(tn_work, which_default, 3)
            where_norm = _normalize_where_arg_3d(where_payload)
            if len(where_norm) == 1 and not isinstance(opts_local.get("contract"), bool):
                opts_local["contract"] = True
            _validate_gate_target_inds_exist(
                tn_work,
                where_norm,
                opts_local.get("ind_id", "k{},{},{}"),
            )
            tn_work = _apply_gate_3d(tn_work, gate_payload, where_norm, **opts_local)
            continue

        if arity is not None and arity > 3:
            raise NotImplementedError(
                "gate currently supports only 1D, 2D, and 3D coordinates."
            )
        raise ValueError("Could not infer gate dimensionality from where.")

    _apply_chi_compression(tn_work, chi=chi, chi_cutoff=chi_cutoff)
    return tn_work


def gate_simple(
    tn,
    G,
    where=None,
    gauges=None,
    *,
    which=None,
    ind_id=None,
    renorm=True,
    strip_exponent=False,
    smudge=1e-12,
    max_bond=None,
    cutoff="auto",
    cutoff_mode="auto",
    strict_max_bond: bool = False,
    dagger=False,
    transpose=False,
    contract=None,
    sequence="auto",
    path_canonize=False,
    path_canonize_distance=1,
    path_canonize_opts=None,
    path_compress=False,
    path_compress_max_bond=None,
    path_compress_cutoff=None,
    path_compress_canonize_distance=0,
    path_compress_opts=None,
    inplace=True,
):
    """Apply one or many gates using simple-update gauges.

    Thin pepsy wrapper around quimb's ``tn.gate_simple_()`` that adds:

    * Canonical bundled gate streams ``((G1, where1), (G2, where2), ...)``.
      Entries may use ``(G, where, "upper"|"lower")`` to override ``which``.
    * Automatic long-range SWAP routing when the two sites are not adjacent
      (works for 1D / 2D / 3D ``where`` coordinates).
    * ``which``/``ind_id`` selection for vector-like networks whose physical
      site-index family is not the default ``k...`` family, and true one-sided
      ``which='upper'`` / ``which='lower'`` updates for MPO/PEPO operators.
    * A graded-safe native-fermion operator sandwich. With ``which=None``, a
      native fermionic MPO/PEPO applies the upper gate and its conjugate lower
      gate sequentially, avoiding Quimb's dense-style eager sandwich.
    * Dimension-aware, backend-aligned internal SWAP tensors for long-range
      routing through mixed physical dimensions.
    * Optional out-of-place semantics via ``inplace=False``.
    * Scale-preserving gauge normalization with ``strip_exponent=True``.

    The ``gauges`` dictionary is mutated in place by ``gate_simple_`` and is
    the single source of truth for the simple-update bond environment.

    Parameters
    ----------
    tn : qtn.TensorNetwork
        Tensor network supporting ``gate_simple_()`` (1D MPS, 2D PEPS, 3D PEPS).
    G : array_like
        Gate tensor, or bundled gate stream.
    where : tuple, optional
        Site coordinates for single-gate form. For a one-site gate: ``(site,)``
        or ``site``.
        For a two-site gate: ``(site_a, site_b)``, where each ``site`` is an
        ``int`` (1D) or a tuple ``(i, j)`` / ``(i, j, k)`` (2D / 3D).
    gauges : dict
        Simple-update gauge dictionary keyed by bond index (mutated in place).
    which : {"upper", "lower"} | None, optional
        Convenience selector for the physical index family. On an MPO/PEPO it
        selects a true one-sided operator update. With ``None``, operator
        networks use sandwich semantics; native fermionic operators perform
        this as two graded one-sided updates. On vector-like networks,
        ``"upper"`` maps to ``k...`` and ``"lower"`` maps to ``b...``.
    ind_id : str | None, optional
        Explicit physical index format, e.g. ``"k{}"``, ``"b{},{}"``.
    renorm : bool, optional
        Whether to renormalize the singular values after the gate. Default True.
        Ignored for one-site gates.
    strip_exponent : bool, optional
        Normalize bond gauges to unit RMS while accumulating the removed
        scale in ``tn.exponent`` (base 10). Requires ``renorm=False`` so no
        physical scale is discarded. Applies after every two-site update,
        including routed SWAPs. Existing internal gauges are scaled before
        the stream. Defaults to False. Nonzero cutoffs must be relative
        (``rel``, ``rsum1``, or ``rsum2``), since scalar gauge changes alter
        absolute singular-value thresholds.
    smudge : float, optional
        Small numerical-safety value. Default 1e-12.
    max_bond : int or None, optional
        Maximum bond dimension for each local SWAP/gate simple-update split.
        Default None.
    cutoff : float or {"auto"}, optional
        Truncation cutoff. Default ``"auto"`` follows the input network dtype:
        1e-12 for float64/complex128, 1e-6 for float32/complex64, and 1e-3
        for 16-bit data. Explicit nonnegative numbers override this policy.
    cutoff_mode : str or {"auto"}, optional
        Cutoff mode passed to ``gate_simple_`` (e.g. ``'rsum2'``, ``'rel'``).
        Default ``"auto"`` resolves to ``"rsum2"``.
    strict_max_bond : bool, optional
        Enforce ``max_bond`` as a hard *total* block-sparse bond limit even
        when a nonzero cutoff has degenerate singular values at its boundary.
        This is disabled by default to preserve Symmray's standard
        degeneracy-preserving truncation policy.
    dagger, transpose : bool, optional
        Apply the conjugate-transpose or transpose of each user gate. These
        options are forwarded to Quimb's simple-update gate and are not
        applied to internal routing SWAPs.
    contract : {None, "auto", "split", "reduce-split"}, optional
        Two-site split strategy passed to Quimb. The default ``None``/``"auto"``
        selects ``"split"`` as a conservative fallback for block-sparse
        Symmray data and ``"reduce-split"`` for dense data. Explicit
        ``contract="reduce-split"`` remains supported for block-sparse runs
        when that path is validated for a workload.
    sequence : object, optional
        Long-range routing preference. Defaults to ``"auto"``, which chooses a
        shortest 2D/3D path with the smallest current bond-dimension bottleneck.
    path_canonize, path_compress : bool, optional
        If enabled, ``path_canonize`` uses one local ``canonize_around_`` call
        before the full route, while ``path_compress`` runs an extra
        ``compress_between`` cleanup on route bonds after the gate/SWAP
        sequence. The local gate calls already receive ``max_bond``.
    inplace : bool, optional
        If False, work on a copy of ``tn``. Default True.

    Notes
    -----
    Flat fermionic tensors with full charge axes support fixed-size splitting
    at ``cutoff=0``. Reduced charge axes and cutoff-based splitting use native
    sparse Symmray arrays. The working network and its gauges stay in that
    layout as their sectors grow.

    Returns
    -------
    qtn.TensorNetwork
        The updated tensor network (same object as ``tn`` when ``inplace=True``).
    """
    if gauges is None and isinstance(where, dict):
        gauges = where
        where = None
    if gauges is None:
        raise TypeError("gate_simple() requires a gauges dictionary.")
    cutoff = _resolve_gate_cutoff(tn, cutoff)
    cutoff_mode = _resolve_gate_cutoff_mode(cutoff_mode)
    if path_compress_cutoff is not None:
        path_compress_cutoff = _resolve_gate_cutoff(tn, path_compress_cutoff)
    if strip_exponent:
        if renorm:
            raise ValueError("strip_exponent=True requires renorm=False to preserve physical scale")
        if not hasattr(tn, "exponent"):
            raise TypeError("strip_exponent=True requires tensor-network exponent support")
        if cutoff and cutoff_mode not in ("rel", "rsum1", "rsum2", 2, 4, 6):
            raise ValueError("strip_exponent=True requires a relative cutoff or cutoff=0")
    if dagger:
        require_quimb_gate_option("dagger", simple=True)
    if transpose:
        require_quimb_gate_option("transpose", simple=True)

    tn_work = tn if inplace else (tn.copy() if hasattr(tn, "copy") else tn)
    entries = _normalize_gate_entries(
        G, where=where, allow_empty=True, allow_which=True
    )
    which_default = _normalize_gate_which(which)
    if entries:
        entries = _prepare_fermionic_simple_update_layout(tn_work, gauges, entries, cutoff)
    if strip_exponent and entries:
        for index in tuple(gauges):
            if len(tn_work.ind_map.get(index, ())) == 2:
                _renorm_gauge_index(tn_work, gauges, index, smudge=0.0)
    gate_opts_base = {
        "cutoff": cutoff,
        "cutoff_mode": cutoff_mode,
    }
    if max_bond is not None:
        gate_opts_base["max_bond"] = int(max_bond)

    for gate_payload, where_payload, which_payload in entries:
        gate_opts = dict(gate_opts_base)
        gate_opts["contract"] = _select_simple_update_contract(
            tn_work,
            gate_payload,
            contract,
        )
        if _is_explicit_index_where(where_payload):
            raise ValueError(
                "gate_simple() requires lattice site coordinates, not explicit "
                "index-name selectors."
            )

        arity = _infer_where_arity_for_gate(tn_work, where_payload)
        if arity == 1:
            where_norm = _normalize_where_arg_1d(where_payload)
        elif arity == 2:
            where_norm = _normalize_where_arg_2d(where_payload)
        elif arity == 3:
            where_norm = _normalize_where_arg_3d(where_payload)
        elif arity is not None and arity > 3:
            raise NotImplementedError(
                "gate_simple currently supports only 1D, 2D, and 3D coordinates."
            )
        else:
            raise ValueError("Could not infer gate dimensionality from where.")

        which_local = (
            which_payload if which_payload is not None else which_default
        )
        is_operator = _is_operator_tensor_network(tn_work)
        operator_which = None
        ind_id_local = ind_id
        if is_operator:
            if which_local is not None:
                operator_which = which_local
                ind_id_local = _operator_ind_id(
                    tn_work, operator_which, arity
                )
            elif ind_id_local is not None:
                operator_which = _operator_which_from_ind_id(
                    tn_work, ind_id_local
                )
        elif which_local is not None:
            ind_id_local = _ind_id_from_which(which_local, arity)

        if ind_id_local is not None:
            _validate_gate_target_inds_exist(tn_work, where_norm, ind_id_local)

        gate_ind_id = None if is_operator else ind_id_local
        gate_calls = ((gate_payload, operator_which, gate_ind_id),)
        sample = _symmray_sample_data_from_tn(tn_work)
        if (
            is_operator
            and operator_which is None
            and ind_id_local is None
            and _is_native_fermionic_array(sample)
        ):
            # Quimb's eager two-site sandwich forms a dense-style product of
            # the upper gate and ``conj(gate)`` before splitting. That loses
            # the graded ordering for native FermionicArray data. Its
            # one-sided operator paths preserve the grading, so realize
            # ``G @ O @ G.H`` as upper ``G`` followed by lower ``conj(G)``.
            gate_calls = (
                (gate_payload, "upper", None),
                (ar.do("conj", gate_payload), "lower", None),
            )

        for gate_one, operator_which_one, ind_id_one in gate_calls:
            with _strict_max_bond_context(strict_max_bond):
                _gate_simple_one(
                    tn_work,
                    gate_one,
                    where_norm,
                    gauges,
                    renorm=renorm,
                    strip_exponent=strip_exponent,
                    smudge=smudge,
                    gate_opts=gate_opts,
                    ind_id=ind_id_one,
                    operator_which=operator_which_one,
                    sequence=sequence,
                    path_canonize=path_canonize,
                    path_canonize_distance=path_canonize_distance,
                    path_canonize_opts=path_canonize_opts,
                    path_compress=path_compress,
                    path_compress_max_bond=path_compress_max_bond,
                    path_compress_cutoff=path_compress_cutoff,
                    path_compress_canonize_distance=path_compress_canonize_distance,
                    path_compress_opts=path_compress_opts,
                    dagger=dagger,
                    transpose=transpose,
                )

    return tn_work


def _flat_fermionic_gate(gate):
    if not _is_native_fermionic_array(gate):
        return gate
    if callable(getattr(gate, "to_blocksparse", None)):
        order = getattr(gate, "order", None)
        if (order is not None
                and all(getattr(index, "num_charges", None) == order for index in gate.indices)
                and gate.num_blocks == order ** (gate.ndim - 1)):
            return gate
        gate = gate.to_blocksparse()
    else:
        gate = gate.copy()
    # Diagonal gates omit off-diagonal zero blocks. Flat fusion expects the
    # complete set of allowed blocks even when the gate is diagonal.
    gate.fill_missing_blocks()
    return gate.to_flat()


def _prepare_fermionic_simple_update_layout(tn, gauges, entries, cutoff):
    """Align native gates and choose sparse storage for dynamic splits."""
    sample = _symmray_sample_data_from_tn(tn)
    if not _is_native_fermionic_array(sample):
        return entries

    reduced_tensors = ()
    if callable(getattr(sample, "to_blocksparse", None)):
        if not all(hasattr(index, "num_charges") for index in sample.indices):
            return entries
        # Flat kernels assume full charge axes and fixed-size splits.
        # Sparse arrays can grow a product bond and truncate sectors by value.
        flat_tensors = tuple(
            tensor for tensor in tn.tensors if hasattr(tensor.data, "order")
            and callable(getattr(tensor.data, "to_blocksparse", None))
        )
        reduced_indices = any(
            getattr(index, "num_charges", tensor.data.order) < tensor.data.order
            for tensor in flat_tensors for index in tensor.data.indices
        )
        dynamic_split = cutoff and any(
            len(getattr(gate, "shape", ())) > 2 for gate, _, _ in entries
        )
        if not (reduced_indices or dynamic_split):
            return tuple((_flat_fermionic_gate(gate), where, which)
                         for gate, where, which in entries)
        reduced_tensors = flat_tensors

    entries = tuple(
        (gate.to_blocksparse() if callable(getattr(gate, "to_blocksparse", None)) else gate,
         where, which)
        for gate, where, which in entries
    )
    if not reduced_tensors:
        return entries

    tensors = [(tensor, tensor.data.to_blocksparse()) for tensor in reduced_tensors]
    converted_gauges = {
        index: gauge.to_blockvector()
        for index, gauge in gauges.items()
        if index in tn.ind_map and callable(getattr(gauge, "to_blockvector", None))
    }
    warnings.warn(
        "Simple update is using sparse Symmray storage for reduced charge axes or cutoff-based splitting.",
        stacklevel=3,
    )
    for tensor, data in tensors:
        tensor.modify(data=data)
    gauges.update(converted_gauges)
    return entries


def gate_loop_cluster(
    tn,
    G,
    where=None,
    gauges=None,
    *,
    boundary_messages=None,
    input_mode: str = "auto",
    run_bp: bool = True,
    bp_runner: str = "plain",
    bp_opts=None,
    message_psd_project: bool = True,
    message_psd_floor: float = 0.0,
    bp_convergence: str = "ignore",
    which=None,
    ind_id=None,
    max_bond=None,
    max_loop_size: int = 0,
    max_cluster_size: int | None = None,
    base_radius: int = 0,
    cluster_mode: str = "graphdistance",
    fillin: bool | int = False,
    include_full_system: bool | None = None,
    autocomplete: bool = True,
    tree_reduction: bool = True,
    psd_project: bool = True,
    psd_floor: float = 0.0,
    optimize="auto-hq",
    loop_cache=None,
    plan_cache=None,
    cost_check: bool = False,
    max_flops_log10: float | None = None,
    max_peak_memory_log2: float | None = None,
    on_budget: str = "raise",
    smudge: float = 0.0,
    als_opts=None,
    regauge_opts=None,
    tracker=None,
    strip_exponent: bool = False,
    inplace=True,
    return_results: bool = False,
    materialize_physical: bool = True,
    fuse_pepo_legs: bool = False,
    step_callback=None,
):
    """Apply a PEPS gate stream with reduced loop-cluster updates.

    This is the gate-stream bridge for
    :func:`pepsy.bp.apply_reduced_loop_cluster_gate`. Adjacent two-site gates
    are updated by the open-leg loop-cluster metric, extracting only their
    active diagonal SU gauge by local QR/LQ and SVD. Exterior gauges and
    spectator core tensors stay fixed; missing initial gauges are identities.
    ``input_mode="su_core"`` makes that
    representation explicit; ``input_mode="physical"`` treats gauges as
    boundary-only closures for an already gauged network. Alternatively, pass
    frozen directed D2BP ``boundary_messages`` keyed by
    ``(bond_index, destination_tid)``;
    these close the omitted cluster boundary and are copied by the reduced
    update and PSD-projected by default. Set ``message_psd_project=False`` for
    diagnostic use with raw matrices. When using messages without gauges, pass
    a mutable ``gauges={}``
    if the returned SU gauges are needed for subsequent updates. One-site
    gates require SU gauges. Long-range routing is not part of this first
    nearest-neighbour TEBD path. Native Symmray two-site updates use the
    graded reduced-compression adapter; dense QR/autodiff refinement is not
    selected for that route.

    ``loop_cache`` optionally reuses generalized-loop geometry for repeated
    updates of the same active bond. A cache is topology-only: contractions,
    tensor values, and boundary messages are always rebuilt.

    Set ``cluster_mode='loopunion', base_radius=4, fillin=True`` for the
    centered six-site square-lattice patch. ``max_loop_size=0`` contracts that
    patch directly. Dense PEPOs require an explicit upper/lower selector,
    including per-entry overrides; lower-leg action follows Quimb's O G^T
    convention. ``optimize`` accepts a Pepsy Cotengra optimizer, and
    ``plan_cache`` reuses contraction trees with current tensor values.

    Pass a :class:`pepsy.bp.LoopClusterUpdateTracker` as ``tracker`` to retain
    scalar fidelity records after each pair fit, across stream chunks. This
    enables ``als_opts['measure_fidelity']`` unless explicitly disabled.
    The product of local fidelities is a heuristic, not global fidelity.
    ``strip_exponent=True`` moves each active gauge's positive RMS scale into
    the network exponent after every pair, preserving amplitude and avoiding
    gauge-scale overflow in long streams. It replaces manual per-pair
    :func:`renorm_gauge` calls. Dense Torch callers may opt into
    ``als_opts={'solver': 'torch'}``, with optional ``torch_backend='aot_eager'``
    inside that dictionary. Existing automatic solver selection is unchanged.
    ``materialize_physical=False`` omits the separate ``physical_tn`` snapshot
    from pair results; the updated core and gauges are unchanged.

    Dense PEPO ``which='both'`` takes ``(upper_gate, lower_gate)`` on two
    sites and performs one fit. ``fuse_pepo_legs=True`` opts into pairing only
    adjacent opposite-leg entries on the same bond, realigning reversed site
    order without reordering entries. Separate fits remain the default.
    Each call is a barrier. ``step_callback(index, result)`` receives the last
    original zero-based entry index of each update, and None for one-site gates.
    """
    if gauges is None and isinstance(where, dict):
        gauges = where
        where = None
    if gauges is None:
        gauges = {}
    if not isinstance(strip_exponent, bool):
        raise TypeError('strip_exponent must be a bool')
    if not isinstance(materialize_physical, bool):
        raise TypeError('materialize_physical must be a bool')
    if not isinstance(fuse_pepo_legs, bool):
        raise TypeError('fuse_pepo_legs must be a bool')
    if fuse_pepo_legs and not _is_operator_tensor_network(tn):
        raise ValueError('fuse_pepo_legs requires a PEPO')
    if tracker is not None:
        from ..bp.cluster_updates import LoopClusterUpdateTracker

        if not isinstance(tracker, LoopClusterUpdateTracker):
            raise TypeError('tracker must be a LoopClusterUpdateTracker or None')
    als_opts_use = {} if als_opts is None else dict(als_opts)
    if tracker is not None:
        als_opts_use.setdefault('measure_fidelity', True)
    tn_work = tn if inplace else (tn.copy() if hasattr(tn, "copy") else tn)
    which_default = _normalize_gate_which(which, allow_both=True)
    entries = ([(G, where, None)] if where is not None and which_default == 'both' else
               _normalize_gate_entries(G, where=where, allow_empty=True, allow_which=True,
                                       allow_both=True))
    results = []
    input_mode_use = input_mode
    regauge_opts_use = {} if regauge_opts is None else dict(regauge_opts)

    native_symmray = any(
        _is_symmray_array(tensor.data)
        for tensor in tn_work.tensor_map.values()
    )
    native_fermionic = any(
        hasattr(tensor.data, "dummy_modes")
        for tensor in tn_work.tensor_map.values()
        if _is_symmray_array(tensor.data)
    )
    if native_symmray and not native_fermionic:
        raise NotImplementedError(
            "gate_loop_cluster currently requires dense PEPS tensor arrays or "
            "native fermionic Symmray tensors; generic block-sparse reduced "
            "updates are not implemented."
        )

    # Missing gauges are identities: initialize the representation without
    # changing spectator tensors or performing a whole-network SU sweep.
    if (
        not native_symmray
        and boundary_messages is None
        and entries
        and any(index not in gauges for index in tn_work.inner_inds())
    ):
        from ..bp.reduced_update import _identity_bond_gauge

        for index in tn_work.inner_inds():
            if index not in gauges:
                gauges[index] = _identity_bond_gauge(tn_work, index)

    # Dense Torch tensors also expose to_dense(). Its presence is not evidence
    # of a symmetry wrapper and must never trigger conversion to NumPy/CPU.
    # Native symmetry capability checks above already select supported routes.
    if fuse_pepo_legs and which_default is None and ind_id is not None:
        which_default = _operator_which_from_ind_id(tn_work, ind_id)
    if fuse_pepo_legs and which_default is None and any(side is None for _, _, side in entries):
        raise ValueError("PEPO loop-cluster gates require which='upper' or 'lower'")
    updates = (_pair_pepo_gate_entries(entries, tn_work, which_default, fuse_pepo_legs=True)
               if fuse_pepo_legs else
               ((i+1, entry, (i+1,)) for i, entry in enumerate(entries)))
    for end, (gate_payload, where_payload, which_payload), original_steps in updates:
        if _is_explicit_index_where(where_payload):
            raise ValueError(
                "gate_loop_cluster() requires lattice site coordinates, not "
                "explicit index-name selectors."
            )

        arity = _infer_where_arity_for_gate(tn_work, where_payload)
        if arity == 1:
            where_norm = _normalize_where_arg_1d(where_payload)
        elif arity == 2:
            where_norm = _normalize_where_arg_2d(where_payload)
        elif arity == 3:
            where_norm = _normalize_where_arg_3d(where_payload)
        elif arity is not None and arity > 3:
            raise NotImplementedError(
                "gate_loop_cluster currently supports only 1D, 2D, and 3D "
                "coordinates."
            )
        else:
            raise ValueError("Could not infer gate dimensionality from where.")

        is_operator = _is_operator_tensor_network(tn_work)
        which_local = _normalize_gate_which(
            which_payload if which_payload is not None else which_default, allow_both=True
        )
        ind_id_local = ind_id
        if is_operator:
            if which_local == 'both' and len(where_norm) != 2:
                raise ValueError('joint upper/lower cluster gates require two sites')
            if which_local is None and ind_id is not None:
                which_local = _operator_which_from_ind_id(tn_work, ind_id)
            if which_local is None:
                raise ValueError("PEPO loop-cluster gates require which='upper' or 'lower'")
            ind_id_local = None
        elif which_local is not None:
            ind_id_local = _ind_id_from_which(which_local, arity)
        if ind_id_local is not None:
            _validate_gate_target_inds_exist(tn_work, where_norm, ind_id_local)

        has_site_ind_id = hasattr(tn_work, "site_ind_id")
        old_site_ind_id = getattr(tn_work, "site_ind_id", None)
        if ind_id_local is not None:
            if not has_site_ind_id:
                raise ValueError(
                    "gate_loop_cluster() can only use ind_id/which on tensor "
                    "networks with a site_ind_id attribute."
                )
            tn_work.site_ind_id = ind_id_local

        try:
            if len(where_norm) == 1:
                if is_operator:
                    # A one-site physical action commutes with all virtual SU
                    # weights. Gate that one leg directly; PEPO gate_simple's
                    # sandwich semantics are not the requested one-sided action.
                    site = where_norm[0]
                    physical_ind = getattr(tn_work, which_local + "_ind")(*site)
                    tn_work.gate_inds_(gate_payload, (physical_ind,), contract=True)
                    if step_callback is not None:
                        step_callback(end-1, None)
                    continue
                if not gauges:
                    raise TypeError(
                        "gate_loop_cluster() one-site gates require SU gauges; "
                        "D2BP boundary_messages only support two-site reduced "
                        "updates."
                    )
                tn_work.gate_simple_(
                    gate_payload,
                    where=where_norm,
                    gauges=gauges,
                    renorm=False,
                    smudge=smudge,
                    inplace=True,
                )
                if step_callback is not None:
                    step_callback(end-1, None)
                continue

            if len(where_norm) != 2:
                raise ValueError(
                    "gate_loop_cluster() supports only one-site and two-site "
                    "gates."
                )

            site_a, site_b = where_norm
            if site_a == site_b:
                raise ValueError("Two-site gate requires distinct coordinates.")
            if not qtn.bonds(
                tn_work[tn_work.site_tag(site_a)],
                tn_work[tn_work.site_tag(site_b)],
            ):
                raise ValueError(
                    "gate_loop_cluster() currently requires adjacent two-site "
                    "gates; route long-range gates before this update."
                )

            from ..bp import apply_reduced_loop_cluster_gate

            result = apply_reduced_loop_cluster_gate(
                tn_work,
                gauges,
                gate_payload,
                where=where_norm,
                which=which_local if is_operator else None,
                boundary_messages=boundary_messages,
                input_mode=input_mode_use,
                run_bp=run_bp,
                bp_runner=bp_runner,
                bp_opts=bp_opts,
                message_psd_project=message_psd_project,
                message_psd_floor=message_psd_floor,
                bp_convergence=bp_convergence,
                max_bond=max_bond,
                max_loop_size=max_loop_size,
                max_cluster_size=max_cluster_size,
                base_radius=base_radius,
                cluster_mode=cluster_mode,
                fillin=fillin,
                include_full_system=include_full_system,
                autocomplete=autocomplete,
                tree_reduction=tree_reduction,
                psd_project=psd_project,
                psd_floor=psd_floor,
                optimize=optimize,
                loop_cache=loop_cache,
                plan_cache=plan_cache,
                cost_check=cost_check,
                max_flops_log10=max_flops_log10,
                max_peak_memory_log2=max_peak_memory_log2,
                on_budget=on_budget,
                smudge=smudge,
                als_opts=als_opts_use,
                regauge_opts=regauge_opts_use,
                inplace=True,
                materialize_physical=materialize_physical,
            )
            if strip_exponent:
                # Preserve amplitude while preventing gauge-scale growth
                # between pairs in a long multigate call.
                renorm_gauge(tn_work, gauges, where_norm, smudge=0.)
            if tracker is not None:
                tracker.record(result)
            result.su_info['original_steps'] = original_steps
            if step_callback is not None:
                step_callback(end-1, result)
            if return_results:
                results.append(result)
            # Pair updates return an SU core plus explicit weights even when
            # the first input was physical. Subsequent gates must insert them.
            input_mode_use = "su_core"
        finally:
            if ind_id_local is not None and has_site_ind_id:
                tn_work.site_ind_id = old_site_ind_id

    if return_results:
        return tn_work, tuple(results)
    return tn_work


def _gate_simple_one(
    tn_work,
    G,
    where,
    gauges,
    *,
    renorm,
    strip_exponent,
    smudge,
    gate_opts,
    ind_id=None,
    operator_which=None,
    sequence=None,
    path_canonize=False,
    path_canonize_distance=1,
    path_canonize_opts=None,
    path_compress=False,
    path_compress_max_bond=None,
    path_compress_cutoff=None,
    path_compress_canonize_distance=0,
    path_compress_opts=None,
    dagger=False,
    transpose=False,
):
    """Apply a single normalized gate through quimb simple update."""
    if not hasattr(tn_work, "gate_simple_"):
        raise TypeError(
            "gate_simple() requires a vector-like tensor network supporting "
            "gate_simple_(); use gate(..., which=...) or gate_nonlocal_opt(...) "
            "for MPO/PEPO operator layers."
        )

    gate_opts = dict(gate_opts)
    if operator_which is not None:
        gate_opts["which"] = operator_which

    has_site_ind_id = hasattr(tn_work, "site_ind_id")
    old_site_ind_id = getattr(tn_work, "site_ind_id", None)
    if ind_id is not None:
        if not has_site_ind_id:
            raise ValueError(
                "gate_simple() can only use ind_id/which on tensor networks "
                "with a site_ind_id attribute."
            )
        tn_work.site_ind_id = ind_id

    try:
        return _gate_simple_one_with_current_site_ind_id(
            tn_work,
            G,
            where,
            gauges,
            renorm=renorm,
            strip_exponent=strip_exponent,
            smudge=smudge,
            gate_opts=gate_opts,
            sequence=sequence,
            path_canonize=path_canonize,
            path_canonize_distance=path_canonize_distance,
            path_canonize_opts=path_canonize_opts,
            path_compress=path_compress,
            path_compress_max_bond=path_compress_max_bond,
            path_compress_cutoff=path_compress_cutoff,
            path_compress_canonize_distance=path_compress_canonize_distance,
            path_compress_opts=path_compress_opts,
            dagger=dagger,
            transpose=transpose,
        )
    finally:
        if ind_id is not None and has_site_ind_id:
            tn_work.site_ind_id = old_site_ind_id


@contextmanager
def _zero_safe_outer_gauges(tn, tags, gauges, smudge):
    """Ungauge dense zero modes by their support projector, not 1 / 0.

    Only external legs of this update are affected. The original weights
    remain the physical representation; no small nonzero weight is clipped.
    Derivatives at changes of the gauge support are not defined by this rule.
    """
    saved = []
    try:
        if smudge == 0 and gauges:
            local = tn.select(tags, which="any")
            for ix in local.outer_inds():
                g = gauges.get(ix)
                if g is None or hasattr(g, "blocks"):
                    continue
                one = ar.do("ones_like", g)
                safe = ar.do("where", g == 0, one, g)
                support = ar.do("where", g == 0, ar.do("zeros_like", g), one)
                tensor = next(t for t in local.tensors if ix in t.inds)
                saved.append((ix, g, tensor, support))
                tensor.multiply_index_diagonal_(ix, support)
                gauges[ix] = safe
        yield
    finally:
        for ix, g, tensor, support in saved:
            # A split can populate null coordinates by roundoff. Keep the
            # Moore-Penrose inverse exactly zero on the excluded support.
            tensor.multiply_index_diagonal_(ix, support)
            gauges[ix] = g


def _gate_simple_adjacent(tn, gate, *, where, gauges, smudge, **opts):
    tags = tuple(tn.site_tag(site) for site in where)
    with _zero_safe_outer_gauges(tn, tags, gauges, smudge):
        return tn.gate_simple_(gate, where=where, gauges=gauges,
                               smudge=smudge, **opts)


def _gate_simple_one_with_current_site_ind_id(
    tn_work,
    G,
    where,
    gauges,
    *,
    renorm,
    strip_exponent,
    smudge,
    gate_opts,
    sequence=None,
    path_canonize=False,
    path_canonize_distance=1,
    path_canonize_opts=None,
    path_compress=False,
    path_compress_max_bond=None,
    path_compress_cutoff=None,
    path_compress_canonize_distance=0,
    path_compress_opts=None,
    dagger=False,
    transpose=False,
):
    """Apply a single gate after selecting its site-index family or side."""
    transform_opts = {}
    if dagger:
        transform_opts["dagger"] = True
    if transpose:
        transform_opts["transpose"] = True

    # One-site gate — no gauge update needed.
    if len(where) == 1:
        operator_which = gate_opts.get("which")
        if operator_which is None:
            tn_work.gate_simple_(
                G, where=where, gauges=gauges,
                renorm=False, smudge=smudge, inplace=True,
                **transform_opts,
            )
        else:
            # Quimb's one-tensor gate_simple shortcut does not forward
            # gate_opts (including ``which``). There is no gauge to update,
            # so use its direct one-sided operator gate instead.
            tn_work.gate_(
                G,
                where=where,
                which=operator_which,
                contract=True,
                inplace=True,
                **transform_opts,
            )
        return tn_work

    # Two-site gate — check if the sites share a bond.
    site_a, site_b = where
    if site_a == site_b:
        raise ValueError("Two-site gate requires distinct coordinates.")

    tag_a = tn_work.site_tag(site_a)
    tag_b = tn_work.site_tag(site_b)
    adjacent = bool(qtn.bonds(tn_work[tag_a], tn_work[tag_b]))

    if adjacent:
        path_pairs = [(site_a, site_b)]
        _maybe_canonize_path(
            tn_work,
            path_pairs,
            path_canonize=path_canonize,
            path_canonize_distance=path_canonize_distance,
            path_canonize_opts=path_canonize_opts,
        )
        _gate_simple_adjacent(
            tn_work, G, where=where, gauges=gauges,
            renorm=renorm, smudge=smudge, inplace=True,
            **transform_opts,
            **gate_opts,
        )
        if strip_exponent:
            renorm_gauge(tn_work, gauges, where, smudge=0.0)
        _maybe_compress_path(
            tn_work,
            path_pairs,
            path_compress=path_compress,
            max_bond=path_compress_max_bond if path_compress_max_bond is not None else gate_opts.get("max_bond"),
            cutoff=path_compress_cutoff if path_compress_cutoff is not None else gate_opts.get("cutoff", 1.0e-12),
            path_compress_canonize_distance=path_compress_canonize_distance,
            path_compress_opts=path_compress_opts,
        )
        return tn_work

    # Non-adjacent: route through a SWAP chain. Each SWAP is built from the
    # live physical dimensions because routed mixed-dimensional sites exchange
    # their physical index sizes as they move along the path.
    symmray_sample = _symmray_sample_data_from_tn(tn_work)
    if symmray_sample is not None:
        backend_sample = next(iter(symmray_sample.blocks.values()), None)
    else:
        backend_sample = resolve_backend_sample_data_from_tn(tn_work)
    inferred_converter = infer_backend_converter_from_sample(
        backend_sample,
        cast_complex_to_real=True,
    )
    swap_ind_id = getattr(tn_work, "site_ind_id", None)
    operator_which = gate_opts.get("which")
    if swap_ind_id is None and operator_which is not None:
        ndim = len(site_a) if isinstance(site_a, (tuple, list)) else 1
        swap_ind_id = _operator_ind_id(tn_work, operator_which, ndim)

    ndim = len(site_a) if isinstance(site_a, (tuple, list)) else 1
    if ndim == 1:
        path_pairs = list(gen_long_range_swap_path_1d(site_a, site_b))
    elif ndim == 2:
        cyclic = bool(getattr(tn_work, "_cyclic", False))
        path_pairs = _select_long_range_swap_path_2d(
            tn_work,
            site_a, site_b, cyclic=cyclic,
            Lx=getattr(tn_work, "Lx", None),
            Ly=getattr(tn_work, "Ly", None),
            sequence=sequence,
        )
    elif ndim == 3:
        cyclic = bool(getattr(tn_work, "_cyclic", False))
        path_pairs = _select_long_range_swap_path_3d(
            tn_work,
            site_a, site_b, cyclic=cyclic,
            Lx=getattr(tn_work, "Lx", None),
            Ly=getattr(tn_work, "Ly", None),
            Lz=getattr(tn_work, "Lz", None),
            sequence=sequence,
        )
    else:
        raise ValueError(f"gate_simple: unsupported dimensionality: {ndim}")

    *swaps, final = path_pairs
    _maybe_canonize_path(
        tn_work,
        path_pairs,
        path_canonize=path_canonize,
        path_canonize_distance=path_canonize_distance,
        path_canonize_opts=path_canonize_opts,
    )

    # Forward SWAPs.
    for pair in swaps:
        swap_gate = _swap_gate_for_site_pair(
            tn_work,
            pair[0],
            pair[1],
            ind_id=swap_ind_id,
            dtype="complex128",
            inferred_converter=inferred_converter,
        )
        _gate_simple_adjacent(
            tn_work, swap_gate, where=pair, gauges=gauges,
            renorm=renorm, smudge=smudge, inplace=True,
            **gate_opts,
        )
        if strip_exponent:
            renorm_gauge(tn_work, gauges, pair, smudge=0.0)

    # Apply the actual gate on the final (now adjacent) pair.
    _gate_simple_adjacent(
        tn_work, G, where=final, gauges=gauges,
        renorm=renorm, smudge=smudge, inplace=True,
        **transform_opts,
        **gate_opts,
    )
    if strip_exponent:
        renorm_gauge(tn_work, gauges, final, smudge=0.0)

    # Reverse SWAPs.
    for pair in reversed(swaps):
        swap_gate = _swap_gate_for_site_pair(
            tn_work,
            pair[0],
            pair[1],
            ind_id=swap_ind_id,
            dtype="complex128",
            inferred_converter=inferred_converter,
        )
        _gate_simple_adjacent(
            tn_work, swap_gate, where=pair, gauges=gauges,
            renorm=renorm, smudge=smudge, inplace=True,
            **gate_opts,
        )
        if strip_exponent:
            renorm_gauge(tn_work, gauges, pair, smudge=0.0)

    _maybe_compress_path(
        tn_work,
        path_pairs,
        path_compress=path_compress,
        max_bond=path_compress_max_bond if path_compress_max_bond is not None else gate_opts.get("max_bond"),
        cutoff=path_compress_cutoff if path_compress_cutoff is not None else gate_opts.get("cutoff", 1.0e-12),
        path_compress_canonize_distance=path_compress_canonize_distance,
        path_compress_opts=path_compress_opts,
    )

    return tn_work


def renorm_gauge(tn, gauges, where, smudge=1e-12):
    """Renormalize the simple-update gauge on the bond between sites in *where*.

    Divides the gauge vector by a positive, detached RMS scale and accumulates
    exactly that scale into ``tn.exponent`` (if present). The RMS is evaluated
    relative to the largest magnitude to avoid squaring extreme weights.
    An all-zero gauge uses scale one, preserving its reconstruction derivative.

    Works for 1D/2D/3D — finds the bond index between the two site tensors.

    Parameters
    ----------
    tn : TensorNetwork
        Must have ``site_tag()`` method and optionally an ``exponent`` attribute.
    gauges : dict[str, array_like]
        Gauge dictionary (mutated in-place).
    where : tuple
        Pair of site coordinates, e.g. ``(3, 4)`` for 1D,
        ``((0,1), (1,1))`` for 2D, ``((0,0,0), (0,0,1))`` for 3D.
    smudge : float
        Nonnegative finite floor for a nonzero RMS scale.
    """
    smudge = float(smudge)
    if not np.isfinite(smudge) or smudge < 0:
        raise ValueError("smudge must be nonnegative and finite")
    site_a, site_b = where
    tag_a = tn.site_tag(site_a)
    tag_b = tn.site_tag(site_b)
    tensor_a = tn[tag_a]
    tensor_b = tn[tag_b]
    bond_ix_set = qtn.bonds(tensor_a, tensor_b)
    if not bond_ix_set:
        raise ValueError(
            f"renorm_gauge: sites {site_a} and {site_b} are not adjacent "
            "(no shared bond)."
        )
    ix = next(iter(bond_ix_set))
    _renorm_gauge_index(tn, gauges, ix, smudge)


def _renorm_gauge_index(tn, gauges, ix, smudge):
    """Extract one gauge's scalar without densifying blocks or detaching data."""
    s = gauges[ix]
    if not hasattr(s, 'blocks'):
        from ._gauge_scale import dense_gauge_scale
        scale = dense_gauge_scale(s, smudge).reshape(())
        if hasattr(tn, 'exponent'):
            tn.exponent = tn.exponent + ar.do('log10', scale)
        gauges[ix] = s / scale
        return
    # Reduce sparse block dictionaries and flat stacks on their array backend.
    # Detaching the Symmray wrapper does not necessarily detach its blocks.
    blocks = s.blocks
    blocks = tuple(blocks.values()) if isinstance(blocks, Mapping) else (blocks,)
    if not blocks:
        return
    magnitudes = tuple(ar.do("abs", _stop_gradient(block)) for block in blocks)
    peak = ar.do("max", ar.do("stack", [ar.do("max", b) for b in magnitudes]))
    peak_safe = ar.do("where", peak > 0, peak, peak * 0 + 1)
    count = sum(ar.size(b) for b in magnitudes)
    square_sum = sum(ar.do("sum", (b / peak_safe) ** 2) for b in magnitudes)
    norm_s = peak * ar.do("sqrt", square_sum / count)
    # A nonzero subnormal RMS can round to zero even after relative scaling.
    norm_s = ar.do("where", norm_s > 0, norm_s, peak_safe)
    scale = ar.do("where", norm_s > smudge, norm_s, norm_s * 0 + smudge)
    scale = ar.do("where", peak > 0, scale, peak * 0 + 1)
    if hasattr(tn, "exponent"):
        tn.exponent = tn.exponent + ar.do("log10", scale)
    gauges[ix] = s / scale


def _apply_gate_2d(
    peps,
    gate,
    where,
    *,
    bond_dim=None,
    max_bond=None,
    bra=False,
    contract="reduce-split",
    tags=None,
    dtype="complex128",
    cutoff=1.0e-12,
    canonize_distance=2,
    sequence="auto",
    cyclic=False,
    Lx=None,
    Ly=None,
    ind_id="k{},{}",
    cutoff_mode="rsum2",
    path_canonize=False,
    path_canonize_distance=1,
    path_canonize_opts=None,
    path_compress=False,
    path_compress_max_bond=None,
    path_compress_cutoff=None,
    path_compress_canonize_distance=0,
    path_compress_opts=None,
    dagger=False,
    transpose=False,
):
    """Apply a single normalized 2D gate, routing long-range pairs with SWAPs."""

    if bra:
        warnings.warn(
            "Unused option in gate(...): 'bra' for 2D gates.",
            RuntimeWarning,
            stacklevel=2,
        )

    if tags is None:
        tags = ["G"]

    G_apply = gate
    split_max_bond = max_bond if max_bond is not None else bond_dim
    split_opts = _local_split_opts(split_max_bond)
    transform_opts = {}
    if dagger:
        transform_opts["dagger"] = True
    if transpose:
        transform_opts["transpose"] = True

    if len(where) == 1:
        ((i, j),) = where
        qtn.tensor_network_gate_inds(
            peps,
            G_apply,
            [_format_ind_id(ind_id, (i, j))],
            contract=contract,
            tags=tags,
            info=None,
            inplace=True,
            cutoff=cutoff,
            cutoff_mode=cutoff_mode,
            **transform_opts,
        )
        return peps

    if len(where) != 2:
        raise ValueError("where must contain one or two site coordinates")

    x, y = where
    if x == y:
        raise ValueError("Two-site gate requires distinct coordinates.")

    # Match 1D behavior:
    # - split / reduce-split: route long-range gates via SWAP chains
    # - split-gate (or others): apply directly to the requested endpoints
    if contract not in ("split", "reduce-split"):
        i, j = x
        m, n = y
        path_pairs = [(x, y)]
        _maybe_canonize_path(
            peps,
            path_pairs,
            path_canonize=path_canonize,
            path_canonize_distance=path_canonize_distance,
            path_canonize_opts=path_canonize_opts,
        )
        qtn.tensor_network_gate_inds(
            peps,
            G_apply,
            [_format_ind_id(ind_id, (i, j)), _format_ind_id(ind_id, (m, n))],
            contract=contract,
            tags=tags,
            info=None,
            inplace=True,
            cutoff=cutoff,
            cutoff_mode=cutoff_mode,
            **transform_opts,
            **split_opts,
        )
        _maybe_compress_path(
            peps,
            path_pairs,
            path_compress=path_compress,
            max_bond=path_compress_max_bond if path_compress_max_bond is not None else split_max_bond,
            cutoff=path_compress_cutoff if path_compress_cutoff is not None else cutoff,
            path_compress_canonize_distance=path_compress_canonize_distance,
            path_compress_opts=path_compress_opts,
        )
        return peps

    backend_sample = resolve_backend_sample_data_from_tn(peps)
    inferred_converter = infer_backend_converter_from_sample(
        backend_sample,
        cast_complex_to_real=True,
    )
    lx_use = Lx
    ly_use = Ly
    if cyclic and (lx_use is None or ly_use is None):
        lx_use = getattr(peps, "Lx", lx_use)
        ly_use = getattr(peps, "Ly", ly_use)

    path_pairs = _select_long_range_swap_path_2d(
        peps,
        x,
        y,
        sequence=sequence,
        cyclic=cyclic,
        Lx=lx_use,
        Ly=ly_use,
    )
    *swaps, final = path_pairs
    _maybe_canonize_path(
        peps,
        path_pairs,
        path_canonize=path_canonize,
        path_canonize_distance=path_canonize_distance,
        path_canonize_opts=path_canonize_opts,
    )

    for pair in swaps:
        x_, y_ = pair
        i_, j_ = x_
        m_, n_ = y_
        swap = _swap_gate_for_site_pair(
            peps,
            x_,
            y_,
            ind_id=ind_id,
            dtype=dtype,
            inferred_converter=inferred_converter,
        )
        qtn.tensor_network_gate_inds(
            peps,
            swap,
            [_format_ind_id(ind_id, (i_, j_)), _format_ind_id(ind_id, (m_, n_))],
            contract=contract,
            tags=tags,
            info=None,
            inplace=True,
            cutoff=cutoff,
            cutoff_mode=cutoff_mode,
            **split_opts,
        )

    x_, y_ = final
    i_, j_ = x_
    m_, n_ = y_
    qtn.tensor_network_gate_inds(
        peps,
        G_apply,
        [_format_ind_id(ind_id, (i_, j_)), _format_ind_id(ind_id, (m_, n_))],
        contract=contract,
        tags=tags,
        info=None,
        inplace=True,
        cutoff=cutoff,
        cutoff_mode=cutoff_mode,
        **transform_opts,
        **split_opts,
    )

    for pair in reversed(swaps):
        x_, y_ = pair
        i_, j_ = x_
        m_, n_ = y_
        swap = _swap_gate_for_site_pair(
            peps,
            x_,
            y_,
            ind_id=ind_id,
            dtype=dtype,
            inferred_converter=inferred_converter,
        )
        qtn.tensor_network_gate_inds(
            peps,
            swap,
            [_format_ind_id(ind_id, (i_, j_)), _format_ind_id(ind_id, (m_, n_))],
            contract=contract,
            tags=tags,
            info=None,
            inplace=True,
            cutoff=cutoff,
            cutoff_mode=cutoff_mode,
            **split_opts,
        )

    _maybe_compress_path(
        peps,
        path_pairs,
        path_compress=path_compress,
        max_bond=path_compress_max_bond if path_compress_max_bond is not None else split_max_bond,
        cutoff=path_compress_cutoff if path_compress_cutoff is not None else cutoff,
        path_compress_canonize_distance=path_compress_canonize_distance,
        path_compress_opts=path_compress_opts,
    )

    return peps


def _is_lattice_coord(value, ndim):
    return (
        isinstance(value, (tuple, list))
        and (len(value) == ndim)
        and all(isinstance(v, Integral) for v in value)
    )


def _normalize_where_arg_2d(where):
    """Normalize one-site and two-site where specs for 2D gate application."""
    if _is_lattice_coord(where, 2):
        i, j = where
        return ((int(i), int(j)),)

    if isinstance(where, (tuple, list)):
        if len(where) == 1 and _is_lattice_coord(where[0], 2):
            i, j = where[0]
            return ((int(i), int(j)),)
        if len(where) == 2 and _is_lattice_coord(where[0], 2) and _is_lattice_coord(where[1], 2):
            i0, j0 = where[0]
            i1, j1 = where[1]
            return ((int(i0), int(j0)), (int(i1), int(j1)))

    raise ValueError(
        "Invalid where specification. Expected (i, j), ((i, j),), or ((i0, j0), (i1, j1))."
    )


def _normalize_where_arg_3d(where):
    """Normalize one-site and two-site where specs for 3D gate application."""
    if _is_lattice_coord(where, 3):
        i, j, k = where
        return ((int(i), int(j), int(k)),)

    if isinstance(where, (tuple, list)):
        if len(where) == 1 and _is_lattice_coord(where[0], 3):
            i, j, k = where[0]
            return ((int(i), int(j), int(k)),)
        if len(where) == 2 and _is_lattice_coord(where[0], 3) and _is_lattice_coord(where[1], 3):
            i0, j0, k0 = where[0]
            i1, j1, k1 = where[1]
            return ((int(i0), int(j0), int(k0)), (int(i1), int(j1), int(k1)))

    raise ValueError(
        "Invalid where specification. Expected (i, j, k), ((i, j, k),), or "
        "((i0, j0, k0), (i1, j1, k1))."
    )


def _apply_chi_compression(tn, *, chi=None, chi_cutoff=1.0e-12):
    """Apply optional final bond compression used by gate streams."""
    if chi is None:
        return

    chi_value = int(chi)
    if chi_value <= 0:
        raise ValueError("chi must be a positive integer when provided.")

    if hasattr(tn, "compress"):
        opts = {"max_bond": chi_value, "cutoff": chi_cutoff}
        if isinstance(tn, qtn.TensorNetwork1D):
            opts["form"] = "left"
        tn.compress(**opts)
    elif hasattr(tn, "compress_all_"):
        tn.compress_all_(max_bond=chi_value, cutoff=chi_cutoff)


def _apply_gate_3d(
    tn,
    gate,
    where,
    *,
    bond_dim=None,
    max_bond=None,
    bra=False,
    contract="reduce-split",
    tags=None,
    dtype="complex128",
    cutoff=1.0e-12,
    canonize_distance=2,
    sequence="auto",
    cyclic=False,
    Lx=None,
    Ly=None,
    Lz=None,
    ind_id="k{},{},{}",
    cutoff_mode="rsum2",
    path_canonize=False,
    path_canonize_distance=1,
    path_canonize_opts=None,
    path_compress=False,
    path_compress_max_bond=None,
    path_compress_cutoff=None,
    path_compress_canonize_distance=0,
    path_compress_opts=None,
    dagger=False,
    transpose=False,
):
    """Apply a single normalized 3D gate, routing long-range pairs with SWAPs."""

    if bra:
        warnings.warn(
            "Unused option in gate(...): 'bra' for 3D gates.",
            RuntimeWarning,
            stacklevel=2,
        )

    if tags is None:
        tags = ["G"]

    G_apply = gate
    split_max_bond = max_bond if max_bond is not None else bond_dim
    split_opts = _local_split_opts(split_max_bond)
    transform_opts = {}
    if dagger:
        transform_opts["dagger"] = True
    if transpose:
        transform_opts["transpose"] = True

    if len(where) == 1:
        ((i, j, k),) = where
        qtn.tensor_network_gate_inds(
            tn,
            G_apply,
            [_format_ind_id(ind_id, (i, j, k))],
            contract=contract,
            tags=tags,
            info=None,
            inplace=True,
            cutoff=cutoff,
            cutoff_mode=cutoff_mode,
            **transform_opts,
        )
        return tn

    if len(where) != 2:
        raise ValueError("where must contain one or two site coordinates")

    x, y = where
    if x == y:
        raise ValueError("Two-site gate requires distinct coordinates.")

    if contract not in ("split", "reduce-split"):
        i, j, k = x
        m, n, p = y
        path_pairs = [(x, y)]
        _maybe_canonize_path(
            tn,
            path_pairs,
            path_canonize=path_canonize,
            path_canonize_distance=path_canonize_distance,
            path_canonize_opts=path_canonize_opts,
        )
        qtn.tensor_network_gate_inds(
            tn,
            G_apply,
            [_format_ind_id(ind_id, (i, j, k)), _format_ind_id(ind_id, (m, n, p))],
            contract=contract,
            tags=tags,
            info=None,
            inplace=True,
            cutoff=cutoff,
            cutoff_mode=cutoff_mode,
            **transform_opts,
            **split_opts,
        )
        _maybe_compress_path(
            tn,
            path_pairs,
            path_compress=path_compress,
            max_bond=path_compress_max_bond if path_compress_max_bond is not None else split_max_bond,
            cutoff=path_compress_cutoff if path_compress_cutoff is not None else cutoff,
            path_compress_canonize_distance=path_compress_canonize_distance,
            path_compress_opts=path_compress_opts,
        )
        return tn

    backend_sample = resolve_backend_sample_data_from_tn(tn)
    inferred_converter = infer_backend_converter_from_sample(
        backend_sample,
        cast_complex_to_real=True,
    )
    lx_use = Lx
    ly_use = Ly
    lz_use = Lz
    if cyclic and ((lx_use is None) or (ly_use is None) or (lz_use is None)):
        lx_use = getattr(tn, "Lx", lx_use)
        ly_use = getattr(tn, "Ly", ly_use)
        lz_use = getattr(tn, "Lz", lz_use)

    path_pairs = _select_long_range_swap_path_3d(
        tn,
        x,
        y,
        sequence=sequence,
        cyclic=cyclic,
        Lx=lx_use,
        Ly=ly_use,
        Lz=lz_use,
    )
    *swaps, final = path_pairs
    _maybe_canonize_path(
        tn,
        path_pairs,
        path_canonize=path_canonize,
        path_canonize_distance=path_canonize_distance,
        path_canonize_opts=path_canonize_opts,
    )

    for pair in swaps:
        x_, y_ = pair
        i_, j_, k_ = x_
        m_, n_, p_ = y_
        swap = _swap_gate_for_site_pair(
            tn,
            x_,
            y_,
            ind_id=ind_id,
            dtype=dtype,
            inferred_converter=inferred_converter,
        )
        qtn.tensor_network_gate_inds(
            tn,
            swap,
            [_format_ind_id(ind_id, (i_, j_, k_)), _format_ind_id(ind_id, (m_, n_, p_))],
            contract=contract,
            tags=tags,
            info=None,
            inplace=True,
            cutoff=cutoff,
            cutoff_mode=cutoff_mode,
            **split_opts,
        )

    x_, y_ = final
    i_, j_, k_ = x_
    m_, n_, p_ = y_
    qtn.tensor_network_gate_inds(
        tn,
        G_apply,
        [_format_ind_id(ind_id, (i_, j_, k_)), _format_ind_id(ind_id, (m_, n_, p_))],
        contract=contract,
        tags=tags,
        info=None,
        inplace=True,
        cutoff=cutoff,
        cutoff_mode=cutoff_mode,
        **transform_opts,
        **split_opts,
    )

    for pair in reversed(swaps):
        x_, y_ = pair
        i_, j_, k_ = x_
        m_, n_, p_ = y_
        swap = _swap_gate_for_site_pair(
            tn,
            x_,
            y_,
            ind_id=ind_id,
            dtype=dtype,
            inferred_converter=inferred_converter,
        )
        qtn.tensor_network_gate_inds(
            tn,
            swap,
            [_format_ind_id(ind_id, (i_, j_, k_)), _format_ind_id(ind_id, (m_, n_, p_))],
            contract=contract,
            tags=tags,
            info=None,
            inplace=True,
            cutoff=cutoff,
            cutoff_mode=cutoff_mode,
            **split_opts,
        )

    _maybe_compress_path(
        tn,
        path_pairs,
        path_compress=path_compress,
        max_bond=path_compress_max_bond if path_compress_max_bond is not None else split_max_bond,
        cutoff=path_compress_cutoff if path_compress_cutoff is not None else cutoff,
        path_compress_canonize_distance=path_compress_canonize_distance,
        path_compress_opts=path_compress_opts,
    )

    return tn


def _native_gate_stream_info(gate_list, *, allow_charged=False):
    """Validate a native Symmray fermionic gate stream and describe its legs."""
    native_flags = [
        _is_block_sparse_array(gate_op)
        and "FermionicArray" in type(gate_op).__name__
        for gate_op in gate_list
    ]
    if not any(native_flags):
        return None
    if not all(native_flags):
        raise TypeError(
            "Native FermionicArray gate builders cannot mix native and dense gates."
        )

    from ..tensors.symmetric import (  # pylint: disable=import-outside-toplevel
        _expanded_index_charges,
        _normalize_group_charge,
        _zero_like_charge,
    )

    first = gate_list[0]
    rank = len(first.indices)
    if rank not in {2, 4}:
        raise ValueError(
            "Native gate builders support one- and two-site FermionicArray gates."
        )
    n_sites = rank // 2
    symmetry = str(getattr(first, "symmetry", ""))
    first_charge = _normalize_group_charge(
        getattr(first, "charge", 0), symmetry
    )
    zero = _zero_like_charge(first_charge)
    gate_charges = [
        _normalize_group_charge(getattr(gate_op, "charge", zero), symmetry)
        for gate_op in gate_list
    ]
    if not allow_charged and any(charge != zero for charge in gate_charges):
        raise ValueError(
            "Native gate builders require charge-neutral gates by default; "
            "pass allow_charged=True to accumulate a charged operator stream."
        )

    output_maps = tuple(
        tuple(_expanded_index_charges(index))
        for index in first.indices[:n_sites]
    )
    input_maps = tuple(
        tuple(_expanded_index_charges(index))
        for index in first.indices[n_sites:]
    )
    if output_maps != input_maps:
        raise ValueError(
            "Native gate builders require matching upper/lower physical charge maps."
        )
    if any(site_map != output_maps[0] for site_map in output_maps[1:]):
        raise ValueError(
            "Native gate builders require one physical charge map per site."
        )

    for gate_op, gate_charge in zip(gate_list[1:], gate_charges[1:]):
        if len(gate_op.indices) != rank:
            raise ValueError("All native gates must act on the same number of sites.")
        if str(getattr(gate_op, "symmetry", "")) != symmetry:
            raise ValueError("All native gates must use the same Abelian symmetry.")
        if not allow_charged and gate_charge != zero:
            raise ValueError("All native gates must be charge-neutral.")
        gate_maps = tuple(
            tuple(_expanded_index_charges(index))
            for index in gate_op.indices
        )
        if gate_maps[:n_sites] != output_maps or gate_maps[n_sites:] != input_maps:
            raise ValueError(
                "All native gates must use the same physical charge maps."
            )

    return {
        "fermionic": True,
        "n_sites": n_sites,
        "phys_map": list(output_maps[0]),
        "symmetry": symmetry,
        "zero": zero,
        "dtype": getattr(first, "dtype", np.dtype("complex128")),
        "gate_charges": tuple(gate_charges),
    }


def _native_identity_mpo(length, info, *, max_bond, cutoff):
    """Build an identity MPO whose tensors use native fermionic sectors."""
    from ._symmetric_mpo import (  # pylint: disable=import-outside-toplevel
        _assemble_symmray_mpo,
    )

    start = ("start",)
    done = ("done",)
    channels = [
        [(start, info["zero"]), (done, info["zero"])]
        for _ in range(max(length - 1, 0))
    ]
    return _assemble_symmray_mpo(
        L=length,
        channels=channels,
        transitions=[[] for _ in range(length)],
        phys_map=info["phys_map"],
        symmetry=info["symmetry"],
        zero=info["zero"],
        dtype=info["dtype"],
        max_bond=max_bond,
        cutoff=cutoff,
        compress=False,
        fermionic=True,
    )


def _validate_native_pepo_compatibility(pepo, info):
    """Validate a supplied native PEPO before applying native gates to it."""
    from ..tensors.symmetric import (  # pylint: disable=import-outside-toplevel
        _expanded_index_charges,
    )

    tensors = tuple(getattr(pepo, "tensors", ()))
    if not tensors:
        raise TypeError(
            "Native FermionicArray gates require a non-empty native Symmray PEPO."
        )

    expected_symmetry = info["symmetry"]
    expected_phys_map = tuple(info["phys_map"])
    for tensor in tensors:
        data = tensor.data
        if not (
            _is_block_sparse_array(data)
            and "FermionicArray" in type(data).__name__
            and bool(getattr(data, "fermionic", False))
        ):
            raise TypeError(
                "Native FermionicArray gates require a native fermionic "
                "Symmray PEPO."
            )
        actual_symmetry = str(getattr(data, "symmetry", ""))
        if actual_symmetry != expected_symmetry:
            raise ValueError(
                "Native gate symmetry "
                f"{expected_symmetry} does not match supplied PEPO symmetry "
                f"{actual_symmetry}."
            )

    try:
        outer_inds = set(pepo.outer_inds())
    except (AttributeError, TypeError) as exc:
        raise TypeError(
            "Native FermionicArray gates require a PEPO with physical outer "
            "indices."
        ) from exc

    for tensor in tensors:
        for axis, ind in enumerate(tensor.inds):
            if ind not in outer_inds:
                continue
            actual_phys_map = tuple(
                _expanded_index_charges(tensor.data.indices[axis])
            )
            if actual_phys_map != expected_phys_map:
                raise ValueError(
                    "Native gate physical charge maps do not match the "
                    "supplied PEPO physical charge maps."
                )


def build_pepo_from_gates(
    gates,
    wheres=None,
    where=None,
    cyclic=False,
    cutoff=1.0e-12,
    pepo_=None,
    dtype="complex128",
    max_bond=16,
    sequence="auto",
    contract="reduce-split",
    ind_id="k{},{}",
    mapper=None,
    allow_charged=False,
    cutoff_mode="rsum2",
):
    """Build a PEPO from gate-style input on top of a PEPO identity.

    Parameters
    ----------
    gates : array_like | sequence | tuple
        Gate payload. Accepted forms are:
        ``build_pepo_from_gates(G, where=...)`` for a single gate,
        ``build_pepo_from_gates(((G1, where1), (G2, where2), ...))`` for the
        canonical bundled stream, and
        ``build_pepo_from_gates([G1, G2], [where1, where2])`` for the legacy
        parallel ``wheres`` form.
    wheres : sequence[tuple] | None, optional
        Legacy parallel where stream aligned with ``gates``.
    where : object, optional
        Single-gate location (gate-style input).
    cyclic : bool, default=False
        If ``True`` and ``pepo_`` is not supplied, periodic bonds are added.
    cutoff : float, default=1e-12
        Truncation cutoff passed to gate application.
    pepo_ : qtn.TensorNetwork | None, optional
        Optional initial PEPO. If omitted, a fresh identity PEPO is created.
    dtype : str, default="complex128"
        Dtype used when creating an identity PEPO.
    max_bond : int, default=16
        Per-gate local split truncation cap and fallback construction
        compression cap.
    sequence : object, optional
        2D SWAP-path preference for long-range two-site gates. Defaults to
        ``"auto"`` for the same lower-bond smart routing used by
        :func:`gate`.
    contract : str, default="reduce-split"
        Gate contraction mode. The default uses quimb's reduced two-site split
        path, which is usually cheaper than ``"split"`` for PEPO/PEPS tensors.
    ind_id : str, default="k{},{}"
        Physical output index format. Gates act on this family in list order.
    mapper : OneDMap | None, optional
        Optional lattice-to-chain mapping used when native Symmray gates are
        supplied. PEPO conversion supports ``snake`` and
        ``snake-row-major`` mappings.
    allow_charged : bool, default=False
        Allow native gates with nonzero operator charge. The returned PEPO
        then carries the accumulated charge of the sequential gate product.
    cutoff_mode : str, default="rsum2"
        Truncation policy used for gate splits and fallback compression.

    Returns
    -------
    qtn.TensorNetwork
        Constructed PEPO operator.
    """
    entries = _normalize_builder_entries(gates, wheres=wheres, where=where, ndim=2)
    gate_list = [g for g, _ in entries]
    where_list = [w for _, w in entries]

    native_info = _native_gate_stream_info(
        gate_list,
        allow_charged=allow_charged,
    )

    coords = [c for w in where_list for c in w]
    if mapper is None:
        Lx = max(i for i, _ in coords) + 1
        Ly = max(j for _, j in coords) + 1
    else:
        if not isinstance(mapper, OneDMap):
            raise TypeError("mapper must be a 2D OneDMap instance or None.")
        try:
            mapper_shape = tuple(mapper.shape)
        except (AttributeError, TypeError, ValueError) as exc:
            raise TypeError("mapper must be a 2D OneDMap instance or None.") from exc
        if len(mapper_shape) != 2:
            raise ValueError("build_pepo_from_gates requires a 2D OneDMap.")
        Lx, Ly = mapper_shape

    if native_info is not None and pepo_ is None:
        from .hamiltonians import ham_tn  # pylint: disable=import-outside-toplevel

        builder = ham_tn(
            Lx=Lx,
            Ly=Ly,
            mapper=mapper,
            max_bond=256 if max_bond is None else max_bond,
            cutoff=cutoff,
            data_type=native_info["dtype"],
        )
        mpo = _native_identity_mpo(
            builder.L,
            native_info,
            max_bond=max_bond,
            cutoff=cutoff,
        )
        pepo = builder.mpo_to_pepo(
            mpo,
            cycle_peps=cyclic,
            cycle_bond_dim=1,
            inplace=True,
        )
    elif native_info is not None:
        pepo = pepo_.copy()
        _validate_native_pepo_compatibility(pepo, native_info)
    else:
        pepo = pepo_.copy() if pepo_ is not None else id_to_pepo(Lx, Ly, dtype=dtype)
        if pepo_ is None and cyclic:
            pepo = add_cycle(pepo, 1)

    if native_info is None:
        for tensor in pepo:
            tensor.modify(data=ar.do("array", tensor.data, like=gate_list[0]))

    for gate_op, where_norm in zip(gate_list, where_list):
        gate(
            pepo, gate_op, where_norm,
            max_bond=max_bond, bra=False, contract=contract,
            tags=[], dtype=dtype, cutoff=cutoff,
            cutoff_mode=cutoff_mode,
            sequence=sequence, cyclic=cyclic, Lx=Lx, Ly=Ly, ind_id=ind_id,
            inplace=True,
        )

        if pepo.max_bond() > max_bond:
            pepo.compress_all(
                inplace=True,
                max_bond=max_bond,
                canonize_distance=4,
                cutoff=cutoff,
                cutoff_mode=cutoff_mode,
            )

    return pepo


def build_mpo_from_gates(
    gates,
    wheres=None,
    where=None,
    cyclic=False,
    cutoff=1.0e-12,
    mpo_=None,
    dtype="complex128",
    max_bond=16,
    contract="reduce-split",
    ind_id="k{}",
    allow_charged=False,
):
    """Build an MPO from gate-style input on top of an MPO identity.

    Parameters
    ----------
    gates : array_like | sequence | tuple
        Gate payload. Accepted forms are:
        ``build_mpo_from_gates(G, where=...)`` for a single gate,
        ``build_mpo_from_gates(((G1, where1), (G2, where2), ...))`` for the
        canonical bundled stream, and
        ``build_mpo_from_gates([G1, G2], [where1, where2])`` for the legacy
        parallel ``wheres`` form.
    wheres : sequence[tuple[int, ...]] | None, optional
        Legacy parallel where stream aligned with ``gates``.
    where : object, optional
        Single-gate location (gate-style input).
    cyclic : bool, default=False
        Whether to create/use cyclic MPO boundary conditions.
    cutoff : float, default=1e-12
        Truncation cutoff passed to gate application.
    mpo_ : qtn.TensorNetwork | None, optional
        Optional initial MPO. If omitted, a fresh identity MPO is created.
    dtype : str, default="complex128"
        Dtype used when creating an identity MPO.
    max_bond : int, default=16
        Per-gate local split truncation cap and fallback construction
        compression cap.
    contract : str, default="reduce-split"
        Gate contraction mode. The default uses quimb's reduced two-site split
        path, which is usually cheaper than ``"split"`` for MPO tensors.
    ind_id : str, default="k{}"
        Physical output index format. Gates act on this family in list order.
    allow_charged : bool, default=False
        Allow native gates with nonzero operator charge. The returned MPO
        then carries the accumulated charge of the sequential gate product.

    Returns
    -------
    qtn.TensorNetwork
        Constructed MPO operator.
    """
    entries = _normalize_builder_entries(gates, wheres=wheres, where=where, ndim=1)
    gate_list = [g for g, _ in entries]
    where_list = [w for _, w in entries]

    native_info = _native_gate_stream_info(
        gate_list,
        allow_charged=allow_charged,
    )

    coords = [int(i) for w in where_list for i in w]
    L = max(coords) + 1

    if native_info is not None and mpo_ is None:
        mpo = _native_identity_mpo(
            L,
            native_info,
            max_bond=max_bond,
            cutoff=cutoff,
        )
    else:
        mpo = mpo_.copy() if mpo_ is not None else id_to_mpo(
            L, phys_dim=2, dtype=dtype, cyclic=cyclic
        )

    if native_info is not None and any(
        not _is_block_sparse_array(tensor.data) for tensor in mpo
    ):
        raise TypeError(
            "Native FermionicArray gates require a native Symmray MPO."
        )
    if native_info is None:
        for tensor in mpo:
            tensor.modify(data=ar.do("array", tensor.data, like=gate_list[0]))

    for gate_op, where_norm in zip(gate_list, where_list):
        gate(
            mpo,
            gate_op,
            where_norm,
            ind_id=ind_id,
            cutoff=cutoff,
            contract=contract,
            max_bond=max_bond,
            inplace=True,
            dtype=dtype,
        )

        if mpo.max_bond() > max_bond:
            mpo.compress(
                form="left",
                max_bond=max_bond,
                cutoff=1e-14,
            )

    return mpo


def _normalize_builder_entries(gates, *, wheres=None, where=None, ndim):
    """Normalize builder input to ``[(gate, normalized_where), ...]``."""
    if (where is not None) and (wheres is not None):
        raise ValueError("Pass either 'where' or 'wheres', not both.")

    if where is not None:
        entries = _normalize_gate_entries(gates, where=where, allow_empty=False)
    elif wheres is None:
        entries = _normalize_gate_entries(gates, where=None, allow_empty=False)
    else:
        gate_list = list(gates)
        where_list = list(wheres)
        if not gate_list:
            raise ValueError("gates must not be empty.")
        if len(gate_list) != len(where_list):
            raise ValueError("gates and wheres must have the same length.")
        entries = list(zip(gate_list, where_list))

    normalized = []
    for gate_i, where_i in entries:
        if _is_explicit_index_where(where_i):
            raise ValueError(
                "Explicit index-name where selectors are not supported by "
                "build_mpo_from_gates/build_pepo_from_gates. "
                "Use integer site coordinates."
            )
        if ndim == 1:
            where_norm = _normalize_where_arg_1d(where_i)
        elif ndim == 2:
            where_norm = _normalize_where_arg_2d(where_i)
        else:
            raise ValueError("ndim must be 1 or 2.")
        normalized.append((gate_i, where_norm))

    return normalized


def _apply_gate_1d(
    tn,
    gate,
    where,
    ind_id="k{}",
    site_tags=None,
    cutoff=1.e-12,
    contract="split-gate",
    inplace=True,
    *,
    dtype="complex128",
    cutoff_mode="rsum2",
    max_bond=None,
    path_canonize=False,
    path_canonize_distance=1,
    path_canonize_opts=None,
    path_compress=False,
    path_compress_max_bond=None,
    path_compress_cutoff=None,
    path_compress_canonize_distance=0,
    path_compress_opts=None,
    dagger=False,
    transpose=False,
):
    """Apply a single normalized 1D gate on one or two sites."""

    if site_tags is None:
        site_tags = getattr(tn, "site_tag_id", "I{}")
    G_apply = gate
    split_opts = _local_split_opts(max_bond)
    transform_opts = {}
    if dagger:
        transform_opts["dagger"] = True
    if transpose:
        transform_opts["transpose"] = True

    if len(where) == 2:
        x, y = where
        x = int(x)
        y = int(y)

        if x == y:
            raise ValueError("where must contain distinct site indices for two-site gates.")

        route_with_swaps = isinstance(contract, str) and (contract in {"split", "reduce-split"})

        if route_with_swaps:
            backend_sample = resolve_backend_sample_data_from_tn(tn)
            inferred_converter = infer_backend_converter_from_sample(
                backend_sample,
                cast_complex_to_real=True,
            )
            path_pairs = list(gen_long_range_swap_path_1d(x, y))
            *swaps, final = path_pairs
            _maybe_canonize_path(
                tn,
                path_pairs,
                path_canonize=path_canonize,
                path_canonize_distance=path_canonize_distance,
                path_canonize_opts=path_canonize_opts,
            )

            for i_, j_ in swaps:
                swap = _swap_gate_for_site_pair(
                    tn,
                    i_,
                    j_,
                    ind_id=ind_id,
                    dtype=dtype,
                    inferred_converter=inferred_converter,
                )
                tn = qtn.tensor_network_gate_inds(
                    tn,
                    swap,
                    [_format_ind_id(ind_id, i_), _format_ind_id(ind_id, j_)],
                    contract=contract,
                    inplace=inplace,
                    cutoff=cutoff,
                    cutoff_mode=cutoff_mode,
                    **split_opts,
                )

            i_, j_ = final
            tn = qtn.tensor_network_gate_inds(
                tn,
                G_apply,
                [_format_ind_id(ind_id, i_), _format_ind_id(ind_id, j_)],
                contract=contract,
                inplace=inplace,
                cutoff=cutoff,
                cutoff_mode=cutoff_mode,
                **transform_opts,
                **split_opts,
            )

            for i_, j_ in reversed(swaps):
                swap = _swap_gate_for_site_pair(
                    tn,
                    i_,
                    j_,
                    ind_id=ind_id,
                    dtype=dtype,
                    inferred_converter=inferred_converter,
                )
                tn = qtn.tensor_network_gate_inds(
                    tn,
                    swap,
                    [_format_ind_id(ind_id, i_), _format_ind_id(ind_id, j_)],
                    contract=contract,
                    inplace=inplace,
                    cutoff=cutoff,
                    cutoff_mode=cutoff_mode,
                    **split_opts,
                )
            _maybe_compress_path(
                tn,
                path_pairs,
                path_compress=path_compress,
                max_bond=path_compress_max_bond if path_compress_max_bond is not None else max_bond,
                cutoff=path_compress_cutoff if path_compress_cutoff is not None else cutoff,
                path_compress_canonize_distance=path_compress_canonize_distance,
                path_compress_opts=path_compress_opts,
            )
        else:
            path_pairs = [(x, y)]
            _maybe_canonize_path(
                tn,
                path_pairs,
                path_canonize=path_canonize,
                path_canonize_distance=path_canonize_distance,
                path_canonize_opts=path_canonize_opts,
            )
            tn = qtn.tensor_network_gate_inds(
                tn,
                G_apply,
                [_format_ind_id(ind_id, x), _format_ind_id(ind_id, y)],
                contract=contract,
                inplace=inplace,
                cutoff=cutoff,
                cutoff_mode=cutoff_mode,
                **transform_opts,
                **split_opts,
            )
            _maybe_compress_path(
                tn,
                path_pairs,
                path_compress=path_compress,
                max_bond=path_compress_max_bond if path_compress_max_bond is not None else max_bond,
                cutoff=path_compress_cutoff if path_compress_cutoff is not None else cutoff,
                path_compress_canonize_distance=path_compress_canonize_distance,
                path_compress_opts=path_compress_opts,
            )

            # Add site tags after the gate has been applied.
            tensor_x = [tn.tensor_map[i] for i in tn.ind_map[_format_ind_id(ind_id, x)]][0]
            tensor_x.add_tag(site_tags.format(x))
            tensor_y = [tn.tensor_map[i] for i in tn.ind_map[_format_ind_id(ind_id, y)]][0]
            tensor_y.add_tag(site_tags.format(y))

    elif len(where) == 1:
        (x,) = where
        tn = qtn.tensor_network_gate_inds(
            tn,
            G_apply,
            [_format_ind_id(ind_id, x)],
            contract=contract,
            inplace=inplace,
            **transform_opts,
            **split_opts,
        )

    else:
        raise ValueError("where must contain one or two site indices.")

    return tn



def gate_with_submpo(
    p,
    submpo,
    where=None,
    which="upper",
    method="direct",
    transpose=False,
    tags=None,
    info=None,
    inplace=False,
    inplace_mpo=True,
    ind_id_k="k{}",
    ind_id_b="b{}",
    mpo_factorization="qr",
    **compress_opts,
):
    """Apply a sub-MPO to the upper (ket) or lower (bra) layer of an MPS/MPO.

    The gate region is canonicalized, the sub-MPO is lazily absorbed, the
    affected region is compressed via ``tensor_network_1d_compress``.
    Quimb preserves the target's physical index names.

    Parameters
    ----------
    p : qtn.MatrixProductState or qtn.MatrixProductOperator
        The target MPS/MPO to apply the sub-MPO to.
    submpo : qtn.MatrixProductOperator
        The sub-MPO to apply.
    where : tuple[int], optional
        The site indices where the sub-MPO acts.
    which : {"upper", "lower"}, default="upper"
        Whether to absorb into the upper (ket) or lower (bra) layer.
    method : str, default="direct"
        Compression method passed to ``tensor_network_1d_compress``.
    transpose : bool, default=False
        Whether to transpose the sub-MPO before application.
    tags : sequence[str] | None, optional
        Tags to add to the gate tensors (currently unused, reserved for
        future alignment with quimb's ``gate_upper``/``gate_lower`` API).
    info : dict | None, optional
        If provided, ``cur_orthog`` is written back after compression.
    inplace : bool, default=False
        Whether to modify ``p`` in place.
    inplace_mpo : bool, default=True
        Whether the applied sub-MPO may be reused without a defensive copy.
        This does not control whether the operator is applied. The target's
        mutation is controlled solely by ``inplace``.
    mpo_factorization : {"qr", "projector"}, default="qr"
        Projector mode uses paired-factor derivatives throughout dense direct
        replay. It removes numerical nulls and requires a locally fixed rank
        and resolved kept/discarded gap. Other backends/methods are rejected.
    ind_id_k, ind_id_b : str, optional
        Compatibility arguments. The target MPO supplies its physical
        index names.
    **compress_opts :
        Additional options forwarded to ``tensor_network_1d_compress``.

    Returns
    -------
    p : qtn.MatrixProductState or qtn.MatrixProductOperator
        The updated MPS/MPO after sub-MPO application and compression.
    """
    which_norm = str(which).strip().lower()
    if which_norm not in ("upper", "lower"):
        raise ValueError("which must be 'upper' or 'lower' (case-insensitive).")

    if mpo_factorization not in {"qr", "projector"}:
        raise ValueError("mpo_factorization must be 'qr' or 'projector'")
    split_method = None
    if mpo_factorization == "projector":
        from ._mpo_factorization import (
            canonicalize_projector, compression_options, projector_method,
        )

        split_method = projector_method(p, method)
        compress_opts = compression_options(compress_opts, split_method)

    p = p if inplace else p.copy()
    if where is None:
        where = tuple(submpo.gen_sites_present())
    si, sf = min(where), max(where)

    # make the region canonical
    if split_method is None:
        p.canonicalize_((si, sf), info=info)
    else:
        canonicalize_projector(p, (si, sf), info, split_method)

    # Quimb's lazy method's inplace flag refers to the target, not submpo.
    # Always absorb into our already selected working target.
    if submpo.site_tag_id != p.site_tag_id:
        submpo_work = submpo.retag_all(p.site_tag_id)
    else:
        submpo_work = submpo if inplace_mpo else submpo.copy()
    if which_norm == "upper":
        p.gate_upper_with_op_lazy_(submpo_work, transpose=transpose)
        acted_ind, spectator_ind = p.upper_ind, p.lower_ind
    else:
        p.gate_lower_with_op_lazy_(submpo_work, transpose=transpose)
        acted_ind, spectator_ind = p.lower_ind, p.upper_ind

    # Lazy application reindexes the whole acted family. A sparse sub-MPO
    # supplies new outer legs only at the sites it contains.
    untouched = set(p.gen_sites_present()).difference(submpo_work.gen_sites_present())
    if untouched:
        outer = set(p.outer_inds())
        restore = {}
        for site in untouched:
            (leg,) = outer.intersection(p[site].inds).difference((spectator_ind(site),))
            restore[leg] = acted_ind(site)
        p.reindex_(restore)

    # split off and compress the affected region
    sub_site_tags = [p.site_tag(s) for s in range(si, sf + 1)]
    _, subpsi = p.partition(sub_site_tags, which="any", inplace=True)
    # Some Quimb wrappers perform a nested compression whose default
    # ``permute_arrays=True`` assumes a complete MPS-like physical-index
    # family. An interior MPO partition contains both ket and bra families,
    # so reproduce those wrappers explicitly with the local site tags and
    # disable permutation at every compression level. This is the same
    # semantic operation as the native wrapper, but remains valid for an MPO
    # layer with the other physical family still present in each tensor.
    method_norm = str(method).strip().lower()
    max_bond = compress_opts.get("max_bond")
    if (
        max_bond is not None
        and method_norm in {"zipup-first", "zipup-oversample"}
    ):
        qtn.tensor_network_1d_compress(
            subpsi,
            method="zipup",
            max_bond=2 * max_bond,
            cutoff=compress_opts.get("cutoff", 0.0),
            site_tags=sub_site_tags,
            canonize=True,
            sweep_reverse=True,
            permute_arrays=False,
            optimize=compress_opts.get("optimize", "auto-hq"),
            inplace=True,
        )
        qtn.tensor_network_1d_compress(
            subpsi,
            method="direct",
            max_bond=max_bond,
            cutoff=compress_opts.get("cutoff", 0.0),
            cutoff_mode=compress_opts.get("cutoff_mode", "rsum2"),
            site_tags=sub_site_tags,
            canonize=False,
            permute_arrays=False,
            optimize=compress_opts.get("optimize", "auto-hq"),
            inplace=True,
        )
    elif max_bond is not None and method_norm in {"fit-zipup", "fit-projector"}:
        guess_method = method_norm.removeprefix("fit-")
        qtn.tensor_network_1d_compress(
            subpsi,
            method="fit",
            max_bond=max_bond,
            cutoff=0.0,
            bsz=1,
            max_iterations=8,
            site_tags=sub_site_tags,
            permute_arrays=False,
            inplace=True,
            tn_fit={
                "method": guess_method,
                "cutoff": compress_opts.get("cutoff", 0.0),
                "canonize": guess_method != "projector",
                "permute_arrays": False,
            },
        )
    else:
        qtn.tensor_network_1d_compress(
            subpsi,
            site_tags=sub_site_tags,
            method=method,
            # the sub TN can't be automatically permuted when missing sites
            permute_arrays=False,
            inplace=True,
            **compress_opts,
        )

    if info is not None:
        if compress_opts.get("sweep_reverse", False):
            info["cur_orthog"] = (sf, sf)
        else:
            info["cur_orthog"] = (si, si)

    p |= subpsi
    return p


# Thin backward-compatible wrappers kept for external callers.
def gate_with_submpo_upper(p, submpo, where=None, method="direct", transpose=False,
                           info=None, inplace=False, inplace_mpo=True, **compress_opts):
    """Apply a sub-MPO to the upper (ket) layer. Delegates to :func:`gate_with_submpo`."""
    return gate_with_submpo(
        p, submpo, where=where, which="upper", method=method, transpose=transpose,
        info=info, inplace=inplace, inplace_mpo=inplace_mpo, **compress_opts,
    )


def gate_with_submpo_lower(p, submpo, where=None, method="direct", transpose=False,
                           info=None, inplace=False, inplace_mpo=True, **compress_opts):
    """Apply a sub-MPO to the lower (bra) layer. Delegates to :func:`gate_with_submpo`."""
    return gate_with_submpo(
        p, submpo, where=where, which="lower", method=method, transpose=transpose,
        info=info, inplace=inplace, inplace_mpo=inplace_mpo, **compress_opts,
    )


def gate_nonlocal_opt(
    p,
    G,
    where,
    dims=None,
    which="upper",
    method="direct",
    tags=None,
    info=None,
    inplace=False,
    ind_id_k="k{}",
    ind_id_b="b{}",
    mpo_factorization="qr",
    gate_cutoff=None,
    **compress_opts,
):
    """Apply a nonlocal gate (dense operator) to an MPO layer via sub-MPO compression.

    The gate ``G`` is converted to a :class:`~quimb.tensor.MatrixProductOperator`,
    absorbed lazily into the requested layer of ``p``, and the affected region is
    compressed using ``tensor_network_1d_compress``.  This keeps bond dimension
    controlled without the unbounded growth that quimb's native ``gate_upper`` /
    ``gate_lower`` can produce.

    Parameters
    ----------
    p : qtn.MatrixProductOperator
        The target MPO to apply the gate to.
    G : array_like
        Dense gate operator with shape ``(d**n, d**n)`` or ``(d,)*2n``.
    where : tuple[int]
        Site indices the gate acts on.
    dims : tuple[int] | None, optional
        Physical dimensions for each site in ``where``.  Inferred from ``p``
        on the selected layer when ``None``.
    which : {"upper", "lower"}, default="upper"
        Which layer to apply the gate to — consistent with quimb's
        ``gate_upper`` / ``gate_lower`` naming.
    method : str, default="direct"
        Compression method passed to ``tensor_network_1d_compress``.
    tags : sequence[str] | None, optional
        Tags forwarded to the sub-MPO tensors (reserved for future use).
    info : dict | None, optional
        If provided, ``cur_orthog`` is written back after compression.
    inplace : bool, default=False
        Whether to modify ``p`` in place.
    ind_id_k, ind_id_b : str, optional
        Compatibility arguments. The target MPO supplies its physical
        index names.
    **compress_opts :
        Additional options forwarded to ``tensor_network_1d_compress``
        (e.g. ``max_bond``, ``cutoff``, ``cutoff_mode``).
    mpo_factorization : {"qr", "projector"}, default="qr"
        Use paired factors in gate construction, canonicalization and direct
        compression. Projector mode has the same derivative-chart limits as
        :func:`gate_with_submpo` and does not change global QR/SVD drivers.
    gate_cutoff : float | None, optional
        Cutoff when splitting the dense gate into an MPO, separate from output
        compression. None retains Quimb's default; use zero for an untruncated
        target, as required by DMT.

    Returns
    -------
    p : qtn.MatrixProductOperator
        The updated MPO after gate application and compression.
    """
    which = str(which).strip().lower()
    if which not in ("upper", "lower"):
        raise ValueError("which must be 'upper' or 'lower' (case-insensitive).")
    if dims is None:
        dims = tuple(p.phys_dim(i, which=which) for i in where)
    split_opts = {} if gate_cutoff is None else {"cutoff": gate_cutoff}
    if mpo_factorization == "projector":
        from ._mpo_factorization import projector_method

        split_opts = {"method": projector_method(p, method), "cutoff": 0.0}
    elif mpo_factorization != "qr":
        raise ValueError("mpo_factorization must be 'qr' or 'projector'")
    submpo = qtn.MatrixProductOperator.from_dense(
        G, dims=dims, sites=where, L=p.L, site_tag_id=p.site_tag_id, **split_opts,
    )
    return gate_with_submpo(
        p,
        submpo,
        where=where,
        which=which,
        method=method,
        tags=tags,
        info=info,
        inplace=inplace,
        inplace_mpo=True,
        ind_id_k=ind_id_k,
        ind_id_b=ind_id_b,
        mpo_factorization=mpo_factorization,
        **compress_opts,
    )
