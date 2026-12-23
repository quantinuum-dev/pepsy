"""Build a self-contained comparison from the K/chi or branching benchmark."""
import argparse
import csv
from math import log
from pathlib import Path

FIELDS = {
    "rmse_pct": ("Relative RMSE", "%", "Computed against an exact scalar on each sample."),
    "total_ms": ("Time", "ms", "Median wall time including the BP solve when used. One BLAS thread."),
    "peak_mib": ("Peak memory", "MiB", "Traced allocations on one seed per grid. Native workspace may be missing."),
    "transitions": ("Transitions", "", "Peak nonzero entries across all retained cores after one step."),
    "states": ("Bond states", "", "Largest retained state count on one virtual bond, including idle."),
    "retained": ("Patterns", "", "Peak retained patterns including vacuum, or complete assignments for BP + K."),
}
STYLE = """
*{box-sizing:border-box}body{color:#162945;background:#f5f7fb;font:16px/1.45 system-ui;margin:auto;
max-width:1100px;padding:4vw}h1{font-size:clamp(26px,4vw,42px);letter-spacing:-.04em;margin:0}
h2{font-size:19px;margin:22px 0 10px}p{color:#49607a}header{color:#6552a1;font-weight:750;
font-size:12px;letter-spacing:.12em}table{width:100%;text-align:right;border-spacing:4px;
font-variant-numeric:tabular-nums;font-size:14px;white-space:nowrap}th,td{padding:9px;border-radius:5px}
th:first-child{text-align:left}td{background:white}section{display:none}article{overflow:auto}
input{width:1px;height:1px;position:absolute;opacity:0}label{cursor:pointer;display:inline-block;
margin:3px;padding:7px 12px;border-radius:7px;background:white;color:#354b66;font-weight:600}
input:checked+label{background:#443682;color:white}input:focus-visible+label{outline:3px solid #00aa9a}
footer{font-size:14px;color:#49607a;margin-top:22px;border-top:1px solid #ccd6e5;padding-top:14px}
"""


def table(records, field):
    data = {(r["method"], r["k"], r["chi"]): r[field] for r in records}
    sparse = [float(x) for (m, _, _), x in data.items() if m == "sparse"]
    lo, hi = log(max(min(sparse), 1.e-15)), log(max(max(sparse), 1.e-15))
    chis = ["4", "8", "16", "32", "64", ""]
    ks = ["64", "256", "1024", "4096"]

    def cell(key):
        if not data[key]:
            return "<td>—</td>"
        v = float(data[key])
        style = ""
        if key[0] == "sparse":
            fraction = (log(max(v, 1.e-15)) - lo) / max(hi-lo, 1.e-10)
            style = f' style="background:hsl(171 58% {73+25*fraction:.1f}%)"'
        return f"<td{style}>{v:.4g}</td>"

    def row(name, keys):
        return f"<tr><th scope='row'>{name}</th>" + "".join(map(cell, keys)) + "</tr>"

    body = "<table><tr><th>K / χ</th>" + "".join(f"<th>{c or 'No cap'}</th>" for c in chis)
    body += "<th>BP + K</th></tr>"
    for k in ks:
        body += row(k, [("sparse", k, c) for c in chis] + [("strings", k, "")])
    body += row("MPS", [("mps", "", c) for c in chis[:-1]]) + "</table>"
    if field in ("rmse_pct", "total_ms", "peak_mib"):
        body += "<table><tr><th>Other baselines</th><th>BP</th><th>BP loops 4</th><th>BP loops 6</th></tr>"
        body += row(FIELDS[field][1], [(m, "", "") for m in ("bp", "loop4", "loop6")]) + "</table>"
    return "<article>" + body + "</article>"


def branch_table(records, field):
    data = {(r["method"], r["k"], r["chi"], r["b"]): r[field] for r in records}
    values = [float(x) for (method, k, _, _), x in data.items()
              if method == "branch" and k != "4096"]
    lo = log(max(min(values), 1.e-15))
    span = max(log(max(max(values), 1.e-15)) - lo, 1.e-10)

    def cell(key, shade=False):
        value = data[key]
        if value == "":
            return "<td>—</td>"
        v = float(value)
        color = ""
        if shade:
            t = (log(max(v, 1.e-15)) - lo) / span
            color = f' style="background:hsl(171 58% {73+25*t:.1f}%)"'
        return f"<td{color}>{v:.4g}</td>"

    caps = ("2", "4", "8", "16", "32", "96")
    body = "<table><tr><th>K / χ</th>" + "".join(f"<th>b={b}</th>" for b in caps)
    body += "<th>Suffix</th><th>BP + K</th><th>MPS</th></tr>"
    for k in ("256", "1024"):
        for c in ("8", "16", "32"):
            body += f"<tr><th scope='row'>{k} / {c}</th>"
            body += "".join(cell(("branch", k, c, b), True) for b in caps)
            body += cell(("suffix", k, c, "")) + cell(("strings", k, "", ""))
            body += cell(("mps", "", c, "")) + "</tr>"
    body += "</table>"
    if ("branch", "4096", "27", "81") in data:
        body += "<table><tr><th>All patterns, K = 4096</th><th>Branch χ=27, b=81</th>"
        body += "<th>Suffix χ=729</th></tr><tr><th>Full capacity</th>"
        body += cell(("branch", "4096", "27", "81")) + cell(("suffix", "4096", "729", ""))
        body += "</tr></table>"
    return "<article>" + body + "</article>"


def render(records, *, branching=False):
    rules, labels, sections = [], [], []
    title = "Frontier pattern and bond budgets"
    guide = "Rows vary K. Columns vary χ."
    fields = FIELDS.copy()
    builder = table
    if branching:
        title = "Sparse Frontier branching"
        guide = ("Rows fix K and χ. Columns cap outgoing transitions per state, including idle. "
                 "Suffix uses the original deterministic continuation. MPS matches χ, BP + K matches K.")
        fields["peak_states"] = fields.pop("states")
        fields["max_outgoing"] = ("Fan-out", "", "Maximum outgoing transitions in any row, including idle.")
        fields["branching_rows"] = ("Branching rows", "", "Peak number of nonidle rows with multiple transitions.")
        builder = branch_table
    for i, (field, (label, unit, caption)) in enumerate(fields.items()):
        rules.append(f"#m{i}:checked~#s{i}{{display:block}}")
        labels.append(f'<input type="radio" name="metric" id="m{i}" {"checked" if i==0 else ""}>'
                      f'<label for="m{i}">{label}</label>')
        panel = f'<section id="s{i}"><p>{caption}</p>'
        for shape, group in [("6x6", "6 × 6 · 12 samples"), ("3x3x3", "3 × 3 × 3 · 5 samples")]:
            panel += f"<h2>{group} · {label} {unit}</h2>"
            panel += builder([r for r in records if r["case"] == shape], field)
        sections.append(panel + "</section>")
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><style>{STYLE}{''.join(rules)}</style>
<body><header>PEPSY · POSITIVE RANDOM GRIDS · D = 3</header>
<h1>{title}</h1>
<p>{guide} Deeper teal means a smaller value within each grid
on a log scale. White cells are baselines. A dash means the metric does not apply.</p>
{''.join(labels)}{''.join(sections)}
<footer>BP + K retains complete assignments. Sparse Frontier keeps reusable paths and
reserves the idle state. MPS uses local SVD. The sparse prefix beam is fixed at 4096.
Counts are maxima over the sampled sweeps. Peak memory uses seeds 0 and 900.</footer></body></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--branching", action="store_true", help="Use branching_bench.py results")
    args = parser.parse_args()
    name = "branching" if args.branching else "k_chi"
    directory = Path(__file__).with_name("results")
    with (directory / f"{name}_summary.csv").open() as f:
        page = render(list(csv.DictReader(f)), branching=args.branching)
        (directory / f"{name}.html").write_text(page)
