"""Cooperative direct MPS replay for independent blocked Ising instances.

Only factorizations of equal shape share a Torch call. Neither the physical
Hilbert spaces nor the Schmidt budgets are combined. The optimizer resumes
each replay immediately after its window has been compressed.
"""

from collections import defaultdict
from dataclasses import dataclass
from itertools import batched, zip_longest

import autoray as ar

from pepsy.backends import get_torch_linalg_config

from ._star import StarCompression, _factor, _panels, _select_ranks


@dataclass
class _Window:
    policy: StarCompression
    state: object
    lo: int
    chi: int
    cutoff: float
    blocks: list
    tensors: list
    retained: float | None = None


def _factor_groups(windows, j, svd, stats):
    """Pack equal shapes across instances and sectors without zero padding."""
    groups = defaultdict(list)
    results = [[] for _ in windows]
    for i, window in enumerate(windows):
        for charge, keys, matrix in _panels(window.blocks[j], svd):
            target = results[i]
            groups[tuple(matrix.shape)].append((i, len(target), matrix))
            target.append((charge, keys))

    op = "svd" if svd else "qr"
    config = get_torch_linalg_config()
    pivoted = not svd and config is not None and config.cpu_qr == "scipy_pivoted"
    for group in groups.values():
        stats[op + "_panels"] += len(group)
        # The explicit SciPy pivoted QR policy accepts one CPU matrix.
        if len(group) == 1 or (pivoted and group[0][2].device.type == "cpu"):
            stats[op + "_calls"] += len(group)
            for i, k, matrix in group:
                results[i][k] += (_factor(matrix, svd),)
            continue
        stats[op + "_calls"] += 1
        matrix = ar.do("stack", [entry[2] for entry in group])
        factors = _factor(matrix, svd)
        for idx, (i, k, _) in enumerate(group):
            results[i][k] += (tuple(f[idx] for f in factors),)
    return results


def _copy_group(tensors, device):
    """Move differently shaped matrices and spectra in one Torch copy."""
    import torch

    packed = torch.cat([tensor.reshape(-1) for tensor in tensors]).to(device)
    pieces = packed.split([tensor.numel() for tensor in tensors])
    # Packing promotes real spectra to the complex state dtype.
    restored = [
        (piece if tensor.is_complex() else piece.real).view_as(tensor)
        for piece, tensor in zip(pieces, tensors, strict=True)
    ]
    return restored, packed.numel() * packed.element_size()


def _cpu_splits(windows, j, stats):
    """Transfer one group of panels out and only retained factors back.

    For small CUDA matrices the solver launch overhead can dominate. Keep
    both copies in the Torch graph and use the registered CPU SVD policy.
    """
    panels = [
        (i, charge, keys, matrix)
        for i, window in enumerate(windows)
        for charge, keys, matrix in _panels(window.blocks[j], True)
    ]
    device = panels[0][-1].device
    matrices, sent = _copy_group([panel[-1] for panel in panels], "cpu")
    rows = [[] for _ in windows]
    for (i, charge, keys, _), matrix in zip(panels, matrices, strict=True):
        rows[i].append((charge, keys, _factor(matrix, True)))
    stats["svd_panels"] += len(panels)
    stats["svd_calls"] += len(panels)
    stats["cpu_svd_groups"] += 1

    selections, parts = [], []
    for window, row in zip(windows, rows, strict=True):
        selection = _select_ranks(
            [f[1] for _, _, f in row], window.chi, window.cutoff, window.policy.adaptive
        )
        selections.append(selection)
        for keep, (_, _, (u, s, vh)) in zip(selection[0], row, strict=True):
            parts.extend((u[:, :keep], s[:keep], vh[:keep]))

    retained, received = _copy_group(parts, device)
    if device.type != "cpu":
        stats["svd_bytes_to_cpu"] += sent
        stats["svd_bytes_from_cpu"] += received
    factors = batched(retained, 3)
    for row, selection in zip(rows, selections, strict=True):
        yield [(charge, keys, next(factors)) for charge, keys, _ in row], selection


def _device_splits(windows, j, stats):
    svd = _factor_groups(windows, j, True, stats)
    # One synchronization per group and bond. Dynamic sector shapes
    # are selected separately, keeping all retained factors on device.
    spectra = [f[2][1] for row in svd for f in row]
    host = ar.to_numpy(ar.do("concatenate", spectra))
    stats["spectrum_transfers"] += 1
    pos = 0
    for window, factors in zip(windows, svd, strict=True):
        parts = []
        for _, _, (_, s, _) in factors:
            parts.append(host[pos : pos + len(s)])
            pos += len(s)
        yield factors, _select_ranks(parts, window.chi, window.cutoff, window.policy.adaptive)


def _compress(requests, stats, splits):
    windows = []
    for policy, p, gate, sites, chi, cutoff in requests:
        blocks, tensors = policy.open_window(p, gate, sites)
        windows.append(_Window(policy, p, sites[0], chi, cutoff, blocks, tensors))
    # The scheduler groups equal window lengths. Distinct charge layouts
    # and distinct rank caps are valid within such a group.
    width = len(windows[0].blocks)
    for j in range(width - 1):
        qr = _factor_groups(windows, j, False, stats)
        for window, factors in zip(windows, qr, strict=True):
            window.policy.qr(window.blocks, j, factors)

    for j in reversed(range(1, width)):
        for window, (factors, selection) in zip(windows, splits(windows, j, stats), strict=True):
            window.retained = window.policy.split(
                window.blocks, j, window.lo, factors, selection, window.retained
            )
    for window in windows:
        window.policy.close_window(
            window.state, window.lo, window.blocks, window.tensors, window.retained
        )


def _stream(opt, cutoff, imaginary):
    """Prepare only the direct, control-free streams built by BlockHamiltonian."""
    opt._validate_symmray_mode_support()
    opt._validate_event_stream_for_run(opt.G, opt.where, opt.event_types)
    opt._last_nonunitary_diagnostics = None
    opt._unitary_previous_norm = None
    yield from opt._mpo_steps(
        opt.G,
        opt.where,
        opt.event_types,
        cutoff=cutoff,
        cutoff_mode="rsum2",
        non_unitary=imaginary,
        normalize_every=1 if imaginary else None,
        normalize_final=False,
        stabilize_unitary=not imaginary,
    )
    opt._check_deferred_norm_errors()


def replay_stars(optimizers, cutoffs, stats, *, imaginary=False, svd_device="same"):
    """Advance independent MpsOptimizer queues one star at a time."""
    streams = [_stream(opt, c, imaginary) for opt, c in zip(optimizers, cutoffs, strict=True)]
    for pending in zip_longest(*streams):
        groups = defaultdict(list)
        for item in pending:
            if item is not None:
                groups[len(item[3])].append(item)
        for group in groups.values():
            _compress(group, stats, _cpu_splits if svd_device == "cpu" else _device_splits)
