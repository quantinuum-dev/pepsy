"""Collective error handling and row ownership for analytical VMC."""

import numpy as np


def parallel(comm, operation, *, root=False):
    """Finish local work before entering the next collective, even on error."""
    if comm is None:
        return operation()
    result = error = None
    try:
        if not root or comm.rank == 0:
            result = operation()
    except Exception as exc:
        error = f"rank {comm.rank}: {type(exc).__name__}: {exc}"
    for message in comm.allgather(error):
        if message:
            raise RuntimeError(message)
    return comm.bcast(result, root=0) if root else result


def partition_strings(train, validation, heldout, *, ranks, owners):
    """Return rank-ordered rows, a draw-to-row lookup and each rank's row count."""
    all_spins = np.vstack((train, validation, heldout))
    x, first, inv = np.unique(all_spins, axis=0, return_inverse=True, return_index=True)
    inv = inv.ravel()
    if owners is None:
        shards = np.array_split(np.arange(len(x)), ranks)
    else:
        # Assign repeated strings to the first chain's rank. Its cached
        # prefixes and suffixes can be reused at this parameter stage.
        shards = [np.flatnonzero(owners[first] == r) for r in range(ranks)]
        order = np.concatenate(shards)
        x = x[order]
        inv = np.argsort(order)[inv]
    # The shard indices refer to the original sorted rows. Once rows are
    # grouped, only their contiguous lengths apply to the reordered matrix.
    return x, inv, [len(shard) for shard in shards]
