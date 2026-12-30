"""Check the 4x4 quench against a separate gate replay and isolate period five."""

import argparse
import csv
import sys

import cotengra as ctg
import numpy as np
from scipy.linalg import expm

from peps_patch_quench import dense, lattice
from pepsy.optimizers import PepsOptimizer


GRID = np.arange(16).reshape(4, 4)
Z = 1.0 - 2 * ((np.arange(65536) >> np.arange(15, -1, -1)[:, None]) % 2)
M2 = Z.mean(axis=0) ** 2
RX = expm(-0.25j * np.array([[0, 1], [1, 0]]))


def groups(periodic):
    """Construct four matchings, keeping the wrap edges only on the torus."""
    for axis in (0, 1):
        lines = GRID if axis else GRID.T
        for parity in (0, 1):
            yield {
                tuple(sorted((line[k], line[(k + 1) % 4])))
                for line in lines
                for k in range(parity, 4 if periodic else 3, 2)
            }


def check_graph(state, edges):
    ids = {
        next(iter(state.tag_map[state.site_tag(*s)])): int(GRID[s]) for s in state.gen_site_coos()
    }
    actual = [tuple(sorted(ids[t] for t in state.ind_map[ix])) for ix in state.inner_inds()]
    assert set(actual) == edges and len(actual) == len(edges)


def rotate(v):
    for _ in range(16):
        v = (RX @ v.reshape(2, -1)).T.copy()
    return v.ravel()


def phase(edges):
    return np.exp(0.25j * sum(Z[a] * Z[b] for a, b in edges))


def fidelity(v, w):
    return abs(np.vdot(v, w)) ** 2 / (np.vdot(v, v).real * np.vdot(w, w).real)


def readout(state, opt):
    inds = tuple(state.site_ind(*divmod(i, 4)) for i in range(16))
    return state.contract(output_inds=inds, optimize=opt).data.ravel()


def partial(state, maps, active, edges):
    """Apply selected maps by hand and execute all remaining ZZ gates exactly."""
    result = state.copy()
    f = np.array([[1, 1], [1, -1]]) * np.sqrt([np.cos(0.25), 1j * np.sin(0.25)])
    # Only the D=4 -> 8 -> 4 step is needed. Each half-map has a PEPS
    # input index, a split ZZ channel and a retained PEPS output index.
    for site in state.gen_site_coos():
        tensor = state[site]
        (tid,) = state.tag_map[state.site_tag(*site)]
        assert tid == GRID[site] and tensor.inds[-1] == state.site_ind(*site)
        rotated = tensor.data @ RX.T
        spin = []
        for s in (0, 1):
            block = rotated[..., s]
            for k, ix in enumerate(tensor.inds[:-1]):
                ends = tuple(t for t in state.tensor_map if t in state.ind_map[ix])
                if ends not in active:
                    continue
                left, right = maps[ix]
                half = left if ends[0] == tid else right.T
                local = np.einsum("ajb,j->ab", half.reshape(4, 2, 4), f[s])
                block = np.moveaxis(np.tensordot(block, local, axes=(k, 0)), -1, k)
            spin.append(block)
        result[site].modify(data=np.stack(spin, axis=-1))
    return rotate(phase(edges - active) * readout(result, "greedy"))


def metrics(v, exact, prev, target, periodic):
    shift = None
    if periodic:
        x = v.reshape([2] * 16)
        shift = fidelity(x, x.transpose(np.roll(GRID, 1, axis=0).ravel()))
    return dict(
        fidelity=fidelity(v, exact),
        step_fidelity=fidelity(v, target) if target is not None else None,
        norm_ratio=np.linalg.norm(v) / np.linalg.norm(prev) if prev is not None else None,
        relative_squared_error=(
            np.linalg.norm(v - target) ** 2 / np.vdot(target, target).real
            if target is not None
            else None
        ),
        translation_fidelity=shift,
        mz2=abs(v) ** 2 @ M2 / np.vdot(v, v).real,
        exact_mz2=abs(exact) ** 2 @ M2 / np.vdot(exact, exact).real,
    )


def run(periodic, cap, writer):
    sites, links, state, op, y = lattice(4, periodic)
    ref, reference_step, _ = dense(sites, links, y)
    matching = list(groups(periodic))
    edges = set.union(*matching)
    assert len(edges) == (32 if periodic else 24)
    check_graph(state, edges)
    check_graph(op, edges)
    zz = phase(edges)
    one = expm((np.pi / 36) * np.array([[0, -1], [1, 0]]))[:, 0]
    exact = np.array([1.0])
    for _ in range(16):
        exact = np.kron(exact, one)
    prev = exact
    fit = PepsOptimizer(state, chi=cap, contraction_opt="greedy")
    for i in range(1, 7):
        exact = rotate(zz * rotate(exact))
        ref = reference_step(ref)
        assert np.linalg.norm(ref - exact) < 1e-12
        old = fit.state.copy()
        out = fit.run_patch(
            op,
            max_region_size=2,
            warm_start=True,
            retry_iterations=200,
            bp_convergence="raise",
            correction=False,
            steps=5,
            bp_options=dict(tol=1e-10, max_iterations=200, diis=True, update="parallel"),
        )
        check_graph(out, edges)
        info = fit.last_result
        maps = info["bond_maps"]
        assert len(maps) == (0 if i <= 2 else len(edges))
        if cap == 6 and i < 6:
            prev = None
            continue
        opt = (
            "greedy"
            if periodic and cap == 4
            else ctg.RandomGreedyOptimizer(max_repeats=128, parallel=False, seed=42)
        )
        v = readout(out, opt)
        if cap == 6:
            print(
                "All-up probability",
                abs(v[0]) ** 2 / np.vdot(v, v).real,
                file=sys.stderr,
            )
        target = rotate(zz * rotate(prev)) if prev is not None else None
        base = dict(
            geometry="PBC" if periodic else "OBC",
            cap=cap,
            period=i,
            bp_residual=(info["boundary_info"] or {}).get("max_mdiff"),
        )
        writer.writerow(
            dict(
                **base,
                selection="full",
                cuts=len(maps),
                **metrics(v, exact, prev, target, periodic),
            )
        )
        if periodic and cap == 4 and i == 5:
            subsets = [("bulk", {(0, 4)}), ("wrap", {(0, 12)})]
            subsets += [("subset", set.union(*matching[:n])) for n in range(1, 5)]
            for label, subset in subsets:
                trial = partial(old, maps, subset, edges)
                losses = [
                    info["bond_costs"][old.bond(divmod(a, 4), divmod(b, 4))][1] for a, b in subset
                ]
                error = None
                if subset == edges:
                    error = np.linalg.norm(trial - v) / np.linalg.norm(v)
                    assert error < 1e-10
                writer.writerow(
                    dict(
                        **base,
                        selection=label,
                        cuts=len(subset),
                        mean_patch_loss=np.mean(losses),
                        reconstruction_error=error,
                        **metrics(trial, exact, prev, target, periodic),
                    )
                )
        prev = v
        sys.stdout.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--d6-only",
        action="store_true",
        help="Only read the D=6 torus endpoint. Requires tens of GB.",
    )
    args = parser.parse_args()
    fields = (
        "geometry cap period selection cuts bp_residual fidelity step_fidelity norm_ratio "
        "relative_squared_error translation_fidelity mz2 exact_mz2 mean_patch_loss reconstruction_error"
    )
    writer = csv.DictWriter(sys.stdout, fieldnames=fields.split())
    writer.writeheader()
    if args.d6_only:
        run(True, 6, writer)
    else:
        run(True, 4, writer)
        run(False, 4, writer)
