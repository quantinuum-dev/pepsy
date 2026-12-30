"""Check the periodic gate queue through the first truncation."""

from audit import (
    RX,
    PepsOptimizer,
    dense,
    groups,
    lattice,
    readout,
    fidelity,
    check_graph,
)
import numpy as np


def main():
    sites, edges, p, _, y = lattice(4, True)
    ref, step, _ = dense(sites, edges, y)
    g = np.diag(np.exp(0.25j * np.array([1, -1, -1, 1])))
    one = [(RX, site) for site in sites]
    two = [
        (g, (divmod(int(a), 4), divmod(int(b), 4)))
        for group in groups(True)
        for a, b in sorted(group)
    ]
    driver = PepsOptimizer(p, one + two + one, chi=4, contraction_opt="greedy")
    for i in range(1, 4):
        ref = step(ref)
        out = driver.run_patch(
            boundary="bp",
            max_region_size=2,
            warm_start=True,
            retry_iterations=200,
            bp_options=dict(update="parallel", diis=True, tol=1e-10),
            bp_convergence="raise",
        )
        assert driver.last_result["layered"]
        check_graph(out, set.union(*groups(True)))
        v = readout(out, "greedy")
        print(i, len(driver.last_result["bond_maps"]), fidelity(v, ref))
        assert abs(fidelity(v, ref) - [1.0, 1.0, 0.9988349173][i - 1]) < 1e-7


if __name__ == "__main__":
    main()
