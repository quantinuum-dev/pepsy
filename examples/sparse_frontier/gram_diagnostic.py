"""Single-cut diagnostics using exact 6x6 boundaries. Never used by the sweep."""
import numpy as np
from bp_basis import gauges, solve
from dense_reference import decode, encode, layout, prepare
from gram import project
from grid_cases import networks, order_for, write


def exact_cuts(t, order):
    """Independent prefix and suffix contractions in the same BP frame."""
    kernels, zbp = prepare(t, order, gauges(t, solve(t).messages))
    steps = list(zip(kernels, layout(t, order), strict=True))
    right = np.array(1.)
    suffix = []
    for kernel, (perm, spatial, _) in reversed(steps):
        suffix.append(right.transpose(spatial).ravel())
        right = (right.reshape(-1, kernel.shape[1]) @ kernel.T).reshape((3,)*len(perm))
        right = right.transpose(np.argsort(perm))
    exact = float(t.contract(all, optimize="greedy"))
    left = np.array(1.)
    for (kernel, (perm, spatial, _)), future in zip(steps, reversed(suffix), strict=True):
        matrix = left.transpose(perm).reshape(-1, kernel.shape[0])
        left = (matrix @ kernel).reshape((3,)*len(spatial))
        boundary = left.transpose(spatial).ravel()
        assert abs(zbp * (boundary @ future) / exact - 1.) < 1.e-11
        if spatial:
            yield len(spatial), boundary / boundary[0], future


def _decode(paths, width):
    c = np.zeros(3**width)
    c[0] = 1.
    for word, weight in paths:
        c[word] = weight
    return decode(c, width)


def diagnose(seed, t):
    rows = []
    for step, (width, y, future) in enumerate(exact_cuts(t, order_for(6)), 1):
        coeff = encode(y, width)
        ids = np.flatnonzero(coeff[1:]) + 1
        ids = ids[np.argsort(-abs(coeff[ids]), kind="stable")[:511]]
        paths = list(zip(ids, coeff[ids], strict=True))
        args = (paths, width, 3, 256, 16, 16, None, "gram")
        _, kept, *_ = project(*args, False)
        if len(kept) == len(paths):
            continue
        _, fitted, *_, stats = project(*args, True)
        assert list(dict(kept)) == list(dict(fitted))
        target = _decode(paths, width)
        row = dict(seed=seed, step=step, width=width)
        for name, edges in (("before", kept), ("after", fitted)):
            x = _decode(edges, width)
            pool_error = (x-target) @ (x-target)
            assert abs(pool_error - getattr(stats, name)) < 1.e-12
            row[name + "_pool2"] = pool_error
            row[name + "_full2"] = (x-y) @ (x-y)
            row[name + "_relative_z"] = ((x-y) @ future) / (y @ future)
        rows.append(row)
    return rows


def main():
    rows = [r for seed, t in enumerate(networks()) for r in diagnose(seed, t)]
    write("gram_cuts.csv", rows)
    print(len(rows), "cuts with pruning")
    for metric in ("pool2", "full2", "relative_z"):
        x, y = (np.abs([r[name+"_"+metric] for r in rows]) for name in ("before", "after"))
        print(metric, "better", sum(x-y > 1.e-12), "worse", sum(y-x > 1.e-12))
        if metric == "relative_z":
            print("single-cut RMSE percent", *(100*np.sqrt(np.mean(e**2)) for e in (x, y)))
        else:
            print("reduction percent", 100*(1-y.sum()/x.sum()))


if __name__ == "__main__":
    main()
