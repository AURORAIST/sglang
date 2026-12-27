"""Render per-user SLO/latency plots and a cross-configuration Pareto frontier."""

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from statistics import median

import labpaths  # noqa: F401

SRC = Path(__file__).resolve().parents[2] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from memledger_lab.plotting.svg import line_chart

GROUPS = {"all", "quiet", "medium", "heavy", "deferred"}

# The Pareto axis: the share of windows in which every tenant was answered.
# Higher is better, it needs no isolated baseline, and unlike a Jain index over
# attainment rates it does not saturate at 1.0 for the whole measurable range.
FAIRNESS_FIELD = "interference_window_reply_rate"


def load_summary(directory):
    path = directory / "summary.json"
    if not path.exists():
        raise ValueError(f"Run report.py first: {path} does not exist")
    return json.loads(path.read_text(encoding="utf8"))


def all_row(payload):
    return next(row for row in payload["rows"] if row["scope"] == "all")


def config_name(directory, payload):
    # experiment-runs/<configuration>/runN/data is the canonical sweep layout;
    # the outer directory distinguishes identical on/off labels across capacities.
    if directory.name == "data" and re.fullmatch(
        r"run\d+", directory.parent.name
    ):
        return directory.parent.parent.name
    label = payload.get("label") or directory.name
    return re.sub(r"-(?:run)?\d+$", "", label)


def plot_run(directory, out=None):
    payload = load_summary(directory)
    overall = all_row(payload)
    if (directory / "plan.json").exists() and json.loads((directory / "plan.json").read_text()).get("timeline"):
        from timeplots import render
        return render(directory, out)
    tenants = sorted(
        (row for row in payload["rows"] if row["scope"] not in GROUPS),
        key=lambda row: row["scope"],
    )
    if not tenants:
        raise ValueError("No per-tenant rows to plot")
    out = out or directory / "plots"
    out.mkdir(parents=True, exist_ok=True)
    names = {row["scope"]: index + 1 for index, row in enumerate(tenants)}

    def points(field):
        return [
            (names[row["scope"]], row[field])
            for row in tenants
            if isinstance(row.get(field), (float, int))
        ]

    label = payload.get("label") or directory.name
    latency = line_chart(
        [
            {"name": "p50", "points": points("ttft_with_wait_p50_ms")},
            {"name": "p95", "points": points("ttft_with_wait_p95_ms")},
        ],
        out / "tenant_latency.svg",
        title=f"{label}: user-observed TTFT by tenant",
        x_label="tenant index (sorted by summary scope)",
        y_label="TTFT + admission wait (ms)",
    )
    attainment = line_chart(
        [{"name": "SLO attainment", "points": points("slo_attainment_rate")}],
        out / "tenant_slo.svg",
        title=(
            f"{label}: SLO attainment; "
            f"window reply={overall[FAIRNESS_FIELD]}, "
            f"worst={overall['fairness_worst_tenant_slo_rate']}"
        ),
        x_label="tenant index (sorted by summary scope)",
        y_label=(
            f"rate (TTFT <= {overall['slo_ttft_target_ms']:g} ms, "
            f"gap p95 <= {overall['slo_gap_target_ms']:g} ms)"
        ),
    )
    mapping = {str(index): name for name, index in names.items()}
    (out / "tenant_index.json").write_text(
        json.dumps(mapping, indent=2) + "\n", encoding="utf8"
    )
    return [latency, attainment]


def dominated(row, others):
    for other in others:
        if other is row:
            continue
        no_worse = (
            other["slo_goodput_qps"] >= row["slo_goodput_qps"]
            and other[FAIRNESS_FIELD] >= row[FAIRNESS_FIELD]
        )
        strictly_better = (
            other["slo_goodput_qps"] > row["slo_goodput_qps"]
            or other[FAIRNESS_FIELD] > row[FAIRNESS_FIELD]
        )
        if no_worse and strictly_better:
            return True
    return False


def pareto_rows(directories):
    configs = {}
    targets = set()
    skipped = []
    for directory in directories:
        payload = load_summary(directory)
        row = all_row(payload)
        name = config_name(directory, payload)
        goodput = row.get("slo_goodput_qps")
        fairness = row.get(FAIRNESS_FIELD)
        if not isinstance(goodput, (float, int)) or not isinstance(
            fairness, (float, int)
        ):
            skipped.append(str(directory))
            continue
        targets.add((row["slo_ttft_target_ms"], row["slo_gap_target_ms"]))
        configs.setdefault(name, []).append(row)
    if len(targets) > 1:
        raise ValueError(f"Pareto inputs use different SLO targets: {sorted(targets)}")
    if not configs:
        detail = f"; skipped {len(skipped)} zero/undefined-fairness runs" if skipped else ""
        raise ValueError("No plottable SLO configurations" + detail)

    fields = (
        "slo_goodput_qps",
        FAIRNESS_FIELD,
        "fairness_worst_tenant_slo_rate",
        "interference_direction_ratio",
        "interference_worst_tenant_p95_ratio",
        "qps",
        "migration_group_bytes",
        "action_observed_seconds",
    )
    rows = []
    for name, items in sorted(configs.items()):
        row = {"config": name, "runs": len(items)}
        for field in fields:
            values = [
                item[field]
                for item in items
                if isinstance(item.get(field), (float, int))
            ]
            row[field] = round(median(values), 6) if values else None
        rows.append(row)
    for row in rows:
        row["pareto"] = not dominated(row, rows)
    return rows, next(iter(targets)), skipped


def plot_pareto(directories, out):
    rows, targets, skipped = pareto_rows(directories)
    out.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with (out / "pareto.csv").open("w", newline="", encoding="utf8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    frontier = sorted(
        (row for row in rows if row["pareto"]),
        key=lambda row: row["slo_goodput_qps"],
    )
    series = [
        {
            "name": row["config"],
            "points": [(row["slo_goodput_qps"], row[FAIRNESS_FIELD])],
        }
        for row in rows
    ]
    series.append(
        {
            "name": "Pareto frontier",
            "points": [
                (row["slo_goodput_qps"], row[FAIRNESS_FIELD])
                for row in frontier
            ],
        }
    )
    path = line_chart(
        series,
        out / "pareto.svg",
        title=f"SLO targets: TTFT {targets[0]:g} ms, gap p95 {targets[1]:g} ms",
        x_label="SLO goodput (attaining queries/s)",
        y_label="Share of scheduled queries answered inside their window",
    )
    metadata = {"slo_targets_ms": {"ttft": targets[0], "gap_p95": targets[1]}}
    if skipped:
        metadata["skipped_zero_or_undefined_fairness"] = skipped
    (out / "pareto.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf8"
    )
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Plot one or more completed run directories")
    run.add_argument("directories", type=Path, nargs="+")
    run.add_argument("--out", type=Path)
    pareto = commands.add_parser("pareto", help="Aggregate configurations and plot Pareto")
    pareto.add_argument("directories", type=Path, nargs="+")
    pareto.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "run":
        for directory in args.directories:
            for path in plot_run(directory, args.out):
                print(path)
    else:
        print(plot_pareto(args.directories, args.out))


if __name__ == "__main__":
    main()
