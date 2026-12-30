"""Validate the recorded trajectories and draw the fidelity and moment comparisons."""

from pathlib import Path
import csv
import statistics
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def write(path, data):
    with open(path, "w") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def summarize():
    data = {}
    summary = []
    diag = []
    for name in [
        "su",
        "square",
        "mixed",
        "bands",
        "square_touching",
        "mixed_touching",
        "su_refresh",
        "square_refresh",
        "mixed_refresh",
    ]:
        r = rows(name + "_5.csv")
        assert [int(x["period"]) for x in r] == list(range(1, 7))
        assert all(x["method"] == name for x in r)
        assert all(abs(float(x["fidelity"]) - 1) < 1e-10 for x in r[:2])
        data[name] = r

        def val(i, key):
            return float(r[i - 1][key])

        summary.append(
            dict(
                method=name,
                **{f"F{i}": val(i, "fidelity") for i in range(3, 7)},
                mean_F_3_to_6=statistics.mean(val(i, "fidelity") for i in range(3, 7)),
                step_F6=val(6, "step_fidelity"),
                M2_5=val(5, "mz2"),
                M2_6=val(6, "mz2"),
                MAE_M2_3_to_6=statistics.mean(
                    abs(val(i, "mz2") - val(i, "exact_mz2")) for i in range(3, 7)
                ),
            )
        )
        if name.startswith("su"):
            continue
        g = rows(name + "_5_gates.csv")
        assert [(int(x["period"]), int(x["gate"])) for x in g] == [
            (i, j) for i in range(3, 7) for j in range(32)
        ]
        assert all(0 <= float(x["after"]) <= float(x["before"]) + 1e-10 for x in g)
        for i in range(3, 7):
            part = [x for x in g if int(x["period"]) == i]
            diag.append(
                dict(
                    method=name,
                    period=i,
                    gates_clipped=sum(int(x["clipped"]) > 0 for x in part),
                    mean_clipped_of_64=statistics.mean(int(x["clipped"]) for x in part),
                    minimum_raw=min(float(x["raw_min"]) for x in part),
                    mean_seed_cost=statistics.mean(float(x["before"]) for x in part),
                    mean_fit_cost=statistics.mean(float(x["after"]) for x in part),
                )
            )
    base = [r for r in rows("gates.csv") if r["method"] == "su" and r["reverse"] == "False"]
    for key in ["fidelity", "step_fidelity", "mz2"]:
        np.testing.assert_allclose(
            [float(r[key]) for r in base],
            [float(r[key]) for r in data["su"]],
            atol=1e-11,
            rtol=0,
        )
    c = rows("common.csv")
    assert len(c) == 32
    by_method = {
        m: {(x["period"], x["gate"]): float(x["true_F"]) for x in c if x["method"] == m}
        for m in ("su", "square", "mixed", "exact")
    }
    for m, run in by_method.items():
        print(
            m,
            sum(f > by_method["su"][k] for k, f in run.items()),
            statistics.mean(run.values()),
        )
    checks = rows("checks.csv")
    assert len(checks) == 6
    assert all(
        float(x[key]) < 1e-10 for x in checks for key in ("raw_error", "psd_error", "als_error")
    )
    replay = rows("replay.csv")
    assert len(replay) == 6
    for i in (5, 6):
        for name in ("su", "square", "mixed"):
            (row,) = [x for x in replay if x["method"] == name and int(x["period"]) == i]
            assert 0 <= float(row["step_fidelity"]) <= 1 + 1e-12
            assert abs(float(row["exact_mz2"]) - float(data["su"][i - 1]["exact_mz2"])) < 1e-11
            if name == "su":
                assert float(row["step_fidelity"]) == float(data["su"][i - 1]["step_fidelity"])
    write("summary.csv", summary)
    write("trajectories.csv", [row for run in data.values() for row in run])
    write("clipping.csv", diag)
    return data


def plot(data):
    styles = [
        ("su", "Simple update", "#56586C", "o"),
        ("square", "2×2", "#C26913", "s"),
        ("mixed", "2×3 + 3×2", "#1B6DB2", "D"),
        ("bands", "2×4 + 4×2", "#00836B", "^"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.5))
    fig.subplots_adjust(left=0.065, right=0.975, top=0.75, bottom=0.19, wspace=0.2)
    fig.text(
        0.065,
        0.92,
        "Gate-by-gate compression on a 4×4 torus",
        fontsize=18,
        weight="bold",
        color="#172A3A",
    )
    fig.text(
        0.065,
        0.86,
        "D = 4    /    32 ZZ gates per period    /    Five ALS sweeps for patch fits    /    All periodic windows",
        fontsize=10.5,
        color="#45586B",
    )
    xx = np.arange(3, 7)
    for ax, key, title in zip(
        axes,
        ["fidelity", "mz2"],
        ["Fidelity to dense evolution", "Squared longitudinal magnetization"],
    ):
        ax.set_title(title, loc="left", pad=10, fontsize=12, weight="bold", color="#193044")
        ax.set_xlim(2.9, 6.1)
        ax.set_ylim(-0.025, 1.035)
        ax.set_xticks(xx)
        ax.set_xlabel("Period", color="#45586B")
        ax.tick_params(length=0, pad=7, colors="#45586B")
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.grid(axis="y", color="#DDE3E8", linewidth=0.8)
        if key == "mz2":
            ax.plot(
                xx,
                [float(x["exact_mz2"]) for x in data["su"][2:]],
                color="#151B25",
                lw=1.8,
                ls="--",
                label="Dense reference",
                zorder=5,
            )
        for name, label, color, marker in styles:
            ax.plot(
                xx,
                [float(x[key]) for x in data[name][2:]],
                label=label,
                linewidth=2,
                ms=6.5,
                marker=marker,
                color=color,
            )
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.026),
        ncol=5,
        frameon=False,
        fontsize=10.5,
    )
    fig.savefig(Path("trajectories.png"), dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    plot(summarize())
