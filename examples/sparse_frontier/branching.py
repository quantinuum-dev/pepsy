"""SVD-free interval compiler with prefix branching and shared suffixes."""
from bisect import bisect_right

from scipy.sparse import csr_matrix


def _insert(layers, powers, d, word, weight, chi, b):
    """Choose one weighted edge, then add its unit-weight prefix and suffix.

    A negative label identifies the prefix already emitted. A positive
    label identifies a suffix still to come. Zero is idle. These three
    namespaces prevent a shared state from splicing unrelated intervals.
    """
    width = len(powers)
    if not 0 < word < powers[-1] * d:
        raise ValueError("Invalid non-vacuum interval label")
    start = width - bisect_right(powers, word)
    # At each interior bond the prefix is required iff the weighted edge
    # lies at or beyond that bond. State availability therefore restricts
    # the edge position to one contiguous range [lo, hi].
    lo = start
    hi = branch_hi = width - 1
    heads, digits, tails = [0], [], []
    rest = word
    head = 0
    for site in range(start, width):
        digit, rest = divmod(rest, powers[width-1-site])
        digits.append(digit)
        tails.append(rest)
        if not rest:
            break
        parent = head
        head = head * d - digit
        heads.append(head)
        target = layers[site+1]
        if chi is not None and len(target) >= chi:
            if rest not in target:
                lo = site + 1
            if head not in target:
                hi = min(hi, site)
        # A saturated prefix row can still use an existing unit edge.
        row = layers[site].get(parent)
        if row and len(row) >= b and (digit, head) not in row:
            branch_hi = min(branch_hi, site)

    hi = min(hi, start + len(digits) - 1)
    if lo > hi:
        return None, (hi + 1, lo)
    # Prefer a central split to control the number of distinct labels on
    # either side. A weighted edge is unique to one interval, so it needs
    # its own slot even when both endpoint states already exist.
    pivot = None
    for site in range(lo, min(hi, branch_hi) + 1):
        if len(layers[site].get(heads[site-start], ())) < b:
            if pivot is None or abs(site-width//2) < abs(pivot-width//2):
                pivot = site
    if pivot is None:
        return None, ()

    state = 0
    for offset, digit in enumerate(digits):
        site = start + offset
        dest = heads[offset + 1] if site < pivot else tails[offset]
        row = layers[site].setdefault(state, {})
        row[digit, dest] = weight if site == pivot else 1.
        state = dest
    return pivot, ()


def _matrix(layer, after, d, previous, cache):
    """CSR rows follow insertion order, with idle first on each bond."""
    indptr, columns, data = [0], [], []
    for row in layer.values():
        for (digit, dest), weight in row.items():
            columns.append(digit * len(after) + after[dest])
            data.append(weight)
        indptr.append(len(data))
    if cache is not None:
        signature = (len(after), tuple(indptr), tuple(columns), tuple(data))
        if signature in previous:
            cache.reused += 1
            cache.matrices[signature] = previous[signature]
            return previous[signature]
    core = csr_matrix((data, columns, indptr), shape=(len(layer), d * len(after)))
    if cache is not None:
        cache.matrices[signature] = core
    return core


def compile_paths(paths, width, d, chi, b, cache=None, *, presorted=False):
    """Pack in priority order, using magnitude by default, subject to both caps."""
    powers = [d**j for j in range(width)]
    layers = [{0: {(0, 0): 1.}} for _ in range(width)] + [{0: {}}]
    kept, pivots, blocked = [], {}, set()
    state_drops = branch_drops = 0
    if not presorted:
        paths = sorted(paths, key=lambda item: (-abs(item[1]), item[0]))
    for code, weight in paths:
        word = int(code)
        pivot, cuts = _insert(layers, powers, d, word, weight, chi, b)
        if pivot is not None:
            kept.append((code, weight))
            pivots[word] = pivot
        elif cuts:
            state_drops += 1
            blocked.update(cuts)
        else:
            branch_drops += 1

    labels = [{key: j for j, key in enumerate(layer)} for layer in layers]
    previous = {}
    if cache is not None:
        previous, cache.matrices = cache.matrices, {}
        cache.reused = 0
        cache.paths, cache.pivots, cache.tails = kept, pivots, labels
        cache.has_prefix = [any(key < 0 for key in layer) for layer in layers]
    cores = [_matrix(layer, labels[i+1], d, previous, cache)
             for i, layer in enumerate(layers[:-1])]
    return cores, kept, state_drops, len(blocked), branch_drops
