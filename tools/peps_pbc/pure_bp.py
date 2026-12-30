"""Compare parallel L2BP with and without DIIS. Install all maps simultaneously."""

import csv
import sys

from audit import groups, lattice, metrics, phase, readout, rotate, dense
from pepsy.boundary._layered_bonds import LayeredBonds
from pepsy.bp.compression import _bp_message_initial_maps


def projectors(p, layers, messages):
    return {
        ix: _bp_message_initial_maps(
            p, ix, *layers.ends[ix], messages, None, 4, site_sizes=layers.site_sizes
        )
        for ix in p.inner_inds()
    }


def compare(diis, write):
    sites, edges, p, u, y = lattice(4, True)
    exact, _, _ = dense(sites, edges, y)
    prev = exact
    zz = phase(set.union(*groups(True)))
    for i in range(1, 7):
        exact = rotate(zz * rotate(exact))
        layers = LayeredBonds(p, u.apply(p, contract=False, compress=False))
        if i < 3:
            p = layers.project({}, "greedy")
            prev = exact
            continue
        target = rotate(zz * rotate(prev))
        opts = dict(update="parallel", diis=diis, damping=0.0, tol=1e-10, max_iterations=200)
        messages, info = layers.solve("greedy", opts)
        for stage in ("initial", "recovery"):
            if stage == "recovery":
                # Recompute from the same frozen input and use the optimizer's retry policy.
                messages, info = layers.solve("greedy", opts, retry_iterations=600)
            maps = projectors(p, layers, messages)
            assert len(maps) == 32
            out = layers.project(maps, "greedy")
            v = readout(out, "greedy")
            write(
                dict(
                    diis=diis,
                    period=i,
                    stage=stage,
                    iterations=info["iterations"],
                    converged=info["converged"],
                    residual=info["max_mdiff"],
                    **metrics(v, exact, prev, target, True),
                )
            )
            sys.stdout.flush()
            if info["converged"]:
                break
        if not info["converged"]:
            return
        p, prev = out, v


if __name__ == "__main__":
    fields = (
        "diis period stage iterations converged residual fidelity step_fidelity "
        "norm_ratio relative_squared_error translation_fidelity mz2 exact_mz2"
    )
    writer = csv.DictWriter(sys.stdout, fieldnames=fields.split())
    writer.writeheader()
    for use_diis in (True, False):
        compare(use_diis, writer.writerow)
