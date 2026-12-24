"""Paired BP, loop, Gram and Fig. 13(a) partitioned expansion comparison."""

import argparse
import csv
from math import comb, fsum

import cotengra as ctg
import numpy as np
from bp_basis import solve
from matched_3d import loop, random_template, timed
from positive_bench import sample, warm_loop_dispatch

from pepsy.boundary import PatchContract
from pepsy.bp import LoopSeriesCache


def _blocked_tensor(family):
    """Block an infinite square lattice into one rank-four tensor of bond size 16."""
    if family == "ising":
        # Critical square-lattice Ising. Split each edge Boltzmann weight
        # symmetrically across the incident spins, then group 4 by 4 spins.
        beta = np.arcsinh(1.) / 2
        vals, vecs = np.linalg.eigh(np.exp(beta * np.array([[1., -1.], [-1., 1.]])))
        w = (vecs * np.sqrt(vals)) @ vecs.T
        site = np.einsum("si,sj,sk,sl->ijkl", w, w, w, w)
        side = 4
    elif family == "aklt":
        # Spin 2 is the symmetric subspace of four virtual spin-1/2's.
        # A sublattice rotation maps singlets to identity bonds in the norm.
        h = np.indices((2,)*4).sum(axis=0)
        norm = np.sqrt([comb(4, i) for i in range(5)])
        ket = np.eye(5)[h] / norm[h, None]
        double = np.tensordot(ket, ket, axes=(-1, -1))
        site = double.transpose(0, 4, 1, 5, 2, 6, 3, 7).reshape((4,)*4)
        side = 2
    else:
        raise ValueError("Choose ising or aklt")

    # Same digit order on opposite faces, left to right or top to bottom.
    inputs = [(("v", i, j), ("h", i, j+1), ("v", i+1, j), ("h", i, j))
              for i in range(side) for j in range(side)]
    outer = ([("v", 0, i) for i in range(side)] + [("h", i, side) for i in range(side)]
             + [("v", side, i) for i in range(side)] + [("h", i, 0) for i in range(side)])
    tree = ctg.array_contract_tree(inputs, output=outer, shapes=[site.shape]*len(inputs),
                                   optimize="greedy")
    data = tree.contract([site]*len(inputs)).reshape((16,)*4)
    return data / np.max(data)


def _bulk_message(data, family):
    """Select the symmetry-preserving homogeneous BP point for the exterior."""
    m = np.ones(16)/4 if family == "ising" else np.kron(np.eye(2).ravel(), np.eye(2).ravel())/2
    for _ in range(1000):
        y = np.einsum("abcd,b,c,d->a", data, m, m, m, optimize=True)
        if family == "ising":
            y = (y + y[::-1])/2
        y /= np.linalg.norm(y)
        if np.linalg.norm(y-m) < 1.e-14:
            return m
        m = y
    raise RuntimeError("Bulk BP failed to converge")


def blocked_grid(template, family):
    """Insert the infinite-network BP caps on the outer legs of a 5 by 4 patch."""
    block = _blocked_tensor(family)
    m = _bulk_message(block, family)
    tn = template.copy()
    for i, j in tn.gen_site_coos():
        order = [(i-1, j), (i, j+1), (i+1, j), (i, j-1)]
        ports = [tn.bond((i, j), q) if 0 <= q[0] < 5 and 0 <= q[1] < 4 else None
                 for q in order]
        data = block
        for axis in reversed(range(4)):
            if ports[axis] is None:
                data = np.tensordot(data, m, axes=(axis, 0))
        ports = [ix for ix in ports if ix is not None]
        t = tn[i, j]
        t.modify(data=data.transpose([ports.index(ix) for ix in t.inds]))
    return tn


def figure13_cuts(tn):
    """Seven single-index partitions, top to bottom on the 5-by-4 grid."""
    left = [tn.bond((i, 0), (i+1, 0)) for i in (1, 2)]
    middle = [tn.bond((i, 1), (i, 2)) for i in (0, 2, 4)]
    right = [tn.bond((i, 3), (i+1, 3)) for i in (1, 2)]
    return (*left, *middle, *right)


def gram_concentration(tn, messages):
    """Mean share of local excited weight captured by the first r directions."""
    from pepsy.boundary._frontier_basis import rotated_arrays

    sites, _ = rotated_arrays(tn, "bp", messages, {})
    fractions = []
    for ix, pair in tn.ind_map.items():
        rows = []
        for tid in pair:
            tensor = sites[tid]
            axis = tn.tensor_map[tid].inds.index(ix)
            data = np.moveaxis(tensor, axis, 0)[1:]
            rows.append(data.reshape(len(data), -1) / tensor.flat[0])
        x = np.concatenate((rows[0].conj(), rows[1]), axis=1)
        eigs = np.linalg.eigvalsh(x @ x.conj().T)[::-1]
        if eigs.sum() > 0:
            fractions.append(eigs.cumsum()/eigs.sum())
    return np.mean(fractions, axis=0)


class BondExpansion:
    """Reuse the intact path and one tree per single-bond partition."""

    def __init__(self, template, cuts, optimizer):
        self.cuts = cuts
        self.paths = {}
        for cut in (None, *self.cuts):
            inputs = tuple(tuple(ix for ix in t.inds if ix != cut) for t in template.tensors)
            self.paths[cut] = ctg.array_contract_tree(
                inputs, output=(), size_dict=template.ind_sizes(), optimize=optimizer(),
            )

    def exact(self, tn):
        return float(self.paths[None].contract(tn.arrays)) * 10.**tn.exponent

    def terms(self, tn, messages):
        """Contract Q_1 ... Q_(j-1) P_j with the active P_j factored into two caps."""
        arrays = {i: t.data for i, t in tn.tensor_map.items()}
        for ix in self.cuts:
            a, b = tn.ind_map[ix]
            u, v = messages[ix, a], messages[ix, b]
            u = u / (u @ v)
            ax, bx = (tn.tensor_map[i].inds.index(ix) for i in (a, b))
            active = arrays.copy()
            active[a] = np.tensordot(arrays[a], u, axes=(ax, 0))
            active[b] = np.tensordot(arrays[b], v, axes=(bx, 0))
            yield float(self.paths[ix].contract(tuple(active.values()))) * 10.**tn.exponent
            # The next term replaces P_j by I - P_j. Apply it to one
            # endpoint, preserving the original axis order and dimension.
            arrays[b] = arrays[b] - np.expand_dims(active[b], bx) * u.reshape(
                tuple(len(u) if i == bx else 1 for i in range(arrays[b].ndim)))

    def estimate(self, tn, messages):
        return fsum(self.terms(tn, messages))


class Figure13(BondExpansion):
    """The 5 by 4 reference expansion and the slab SVD from Fig. 13."""

    def __init__(self, template):
        super().__init__(template, figure13_cuts(template), ctg.OptimalOptimizer)
        self.slabs = []
        self.center = [(2, j) for j in range(4)]
        terms = [template[p].inds for p in self.center]
        sizes = template.ind_sizes().copy()
        self.d = template.ind_size(self.cuts[0])
        for row, outer, label in ((1, 0, "upper"), (3, 4, "lower")):
            sites = [(i, j) for i in (row, outer) for j in range(4)]
            seam = [template.bond((row, j), (2, j)) for j in range(4)]
            tree = ctg.array_contract_tree([template[p].inds for p in sites], output=seam,
                                           size_dict=sizes, optimize=ctg.OptimalOptimizer())
            self.slabs.append((sites, tree))
            terms.extend([(seam[0], seam[1], label), (label, seam[2], seam[3])])
            sizes[label] = self.d
        self.truncated = ctg.array_contract_tree(terms, output=(), size_dict=sizes,
                                                 optimize=ctg.OptimalOptimizer())

    def svd(self, tn):
        """Fig. 13(b,c) truncates both two-row slabs to rank chi."""
        arrays = [tn[p].data for p in self.center]
        d = self.d
        for sites, tree in self.slabs:
            slab = tree.contract([tn[p].data for p in sites])
            u, s, vh = np.linalg.svd(slab.reshape(d*d, d*d), full_matrices=False)
            arrays.extend([(u[:, :d]*s[:d]).reshape(d, d, d), vh[:d].reshape(d, d, d)])
        return float(self.truncated.contract(arrays)) * 10.**tn.exponent


def network(template, family, seed):
    if family in ("ising", "aklt"):
        return blocked_grid(template, family)
    if family != "signed":
        return sample(template, seed, family)[0]
    rng = np.random.default_rng(seed)
    tn = template.copy()
    for t in tn.tensors:
        t.modify(data=rng.uniform(-.8, 1.2, t.shape))
    return tn


def compare(family, seeds, budgets=(64, 256)):
    """Use a common converged BP point and time only warm evaluation calls."""
    template = random_template((5, 4), 9 if family in ("uniform", "lognormal") else 16)
    ref = Figure13(template)
    patches = [(i,) for i in template.tensor_map]
    plans = {k: PatchContract(patches, boundary="frontier",
                              frontier_options=dict(basis="gram", max_states=k)) for k in budgets}
    cache = LoopSeriesCache()
    order = np.random.default_rng(594)

    def methods(tn, bp):
        return {
            "exact": lambda: ref.exact(tn),
            "bp": lambda: float(bp.contract()),
            "pne7": lambda: ref.estimate(tn, bp.messages),
            "loops8": lambda: loop(tn, bp, 8, cache)[0],
            "svd": lambda: ref.svd(tn),
            **{f"gram{k}": lambda plan=p: plan.contract(tn, messages=bp.messages)
               for k, p in plans.items()},
        }

    warm = network(template, family, 10000)
    for f in methods(warm, solve(warm)).values():
        f()
    for seed in seeds:
        tn = network(template, family, seed)
        bp, setup = timed(solve, tn)
        jobs = methods(tn, bp)
        results = {key: timed(jobs[key]) for key in order.permutation(list(jobs))}
        exact = results["exact"][0]
        for key in jobs:
            z, elapsed = results[key]
            if not np.isfinite(z) or not np.isfinite(exact) or exact == 0:
                raise ValueError(f"Invalid scalar for {family} {seed} {key}")
            yield dict(family=family, seed=seed, method=key, value=z, exact=exact,
                       relative_error=z/exact - 1., bp_ms=setup, eval_ms=elapsed,
                       iterations=bp.iterations, residual=bp.max_mdiff)


def summarize(rows):
    ref = np.array([abs(r["relative_error"]) for r in rows if r["method"] == "pne7"])
    for name in dict.fromkeys(r["method"] for r in rows):
        group = [r for r in rows if r["method"] == name]
        errors = np.array([abs(r["relative_error"]) for r in group])
        elapsed = np.median([r["eval_ms"] for r in group])
        print(f"{name:10} median {np.median(errors):.6g}  RMSE {np.mean(errors**2)**.5:.6g}  "
              f"wins vs PNE {sum(errors < ref)}/{len(ref)}  {elapsed:.3f} ms")
    print("median shared BP setup (ms)", np.median([r["bp_ms"] for r in rows]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=["signed", "ising", "aklt", "uniform", "lognormal"],
                        default="signed")
    parser.add_argument("--samples", type=int, help="Repeats for Ising and AKLT, seeds otherwise")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--budgets", type=int, nargs="+", default=[64, 256])
    parser.add_argument("--output", help="Optional CSV path")
    parser.add_argument("--spectrum", action="store_true",
                        help="Inspect the first sample's cumulative local Gram weights")
    args = parser.parse_args()
    if args.samples is None:
        args.samples = 1 if args.family in ("ising", "aklt") else 100
    if args.samples < 1:
        parser.error("--samples must be positive")
    warm_loop_dispatch()
    rows = list(compare(args.family, range(args.start, args.start + args.samples), args.budgets))
    if args.output:
        with open(args.output, "w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    summarize(rows)
    if args.spectrum:
        dim = 9 if args.family in ("uniform", "lognormal") else 16
        grid = network(random_template((5, 4), dim), args.family, args.start)
        print("Mean cumulative Gram weights", gram_concentration(grid, solve(grid).messages))
