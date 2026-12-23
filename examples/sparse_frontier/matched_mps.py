"""Conventional mixed-canonical boundary MPS on a SparsePathPlan's strip.

The projected boundary is one-dimensional also for 3D inputs. This baseline
uses standard QR center moves and a left-to-right local SVD after absorption.
"""
import numpy as np
from scipy.sparse import csr_matrix


def _position(cores, center, a, b):
    while center < a:
        x = cores[center]
        q, r = np.linalg.qr(x.reshape(-1, x.shape[-1]))
        cores[center] = q.reshape(x.shape[:2] + (-1,))
        center += 1
        cores[center] = np.tensordot(r, cores[center], axes=1)
    while center >= b:
        x = cores[center]
        q, r = np.linalg.qr(x.reshape(x.shape[0], -1).T)
        cores[center] = q.T.reshape((-1,) + x.shape[1:])
        center -= 1
        cores[center] = cores[center] @ r.T


def boundary_mps(tn, plan, chi, *, trace=None):
    """Contract a connected sweep in the original basis, at fixed bond cap."""
    d = plan.d
    cores = []
    center = 0
    for move in plan.layout:
        a, b = move.left, move.left + move.old
        if not cores:
            block = np.ones((1, 1, 1))
        else:
            if not move.old:
                raise ValueError("This comparison requires a connected order")
            _position(cores, center, a, b)
            block = cores[a]
            for x in cores[a+1:b]:
                block = np.tensordot(block, x, axes=1)
        nl, nr = block.shape[0], block.shape[-1]
        matrix = block.reshape(nl, -1, nr).transpose(1, 0, 2).reshape(d**move.old, -1)
        tensor = tn.tensor_map[move.tid].data.transpose(move.axes)
        weights = tensor.reshape(-1, move.targets.shape[1])[move.sources]
        # Same incoming, outgoing and through-leg permutation as the path update.
        cols = np.repeat(np.arange(len(move.sources)), weights.shape[1])
        transfer = csr_matrix((weights.ravel(), (move.targets.ravel(), cols)),
                              shape=(d**move.new, d**move.old))
        block = (transfer @ matrix).reshape(-1, nl, nr).transpose(1, 0, 2)
        if not move.new:
            if a == 0 and b == len(cores):
                return block[0, 0, 0].item() * 10.**tn.exponent
            bond = block[:, 0, :]
            del cores[a:b]
            if a < len(cores):
                cores[a] = np.tensordot(bond, cores[a], axes=1)
                center = a
            else:
                cores[a-1] = cores[a-1] @ bond
                center = a-1
            continue
        update = []
        for _ in range(move.new - 1):
            u, s, vh = np.linalg.svd(block.reshape(nl*d, -1), full_matrices=False)
            rank = min(len(s), chi)
            update.append(u[:, :rank].reshape(nl, d, rank))
            block = s[:rank, None] * vh[:rank]
            nl = rank
        update.append(block.reshape(nl, d, nr))
        cores[a:b] = update
        center = a + move.new - 1
        if trace is not None:
            trace.append((max(x.shape[2] for x in cores),
                          sum(np.count_nonzero(x) for x in cores)))
    raise ValueError("Expected a single connected scalar network")
