"""Plot a probe report as relative L2 error against layer index.

The figure exists to answer one question at a glance: how early does a session's
own memory start to matter? A horizontal threshold marks the level at which two
runs stop being numerically interchangeable.
"""

from __future__ import annotations

import json
from pathlib import Path

from memledger_lab.plotting.svg import line_chart

METRICS = ("relative_l2", "cosine", "max_abs")


def series_from(payload, metric="relative_l2"):
    if metric not in METRICS:
        raise ValueError(f"Unknown metric {metric!r}; known: {list(METRICS)}")
    series = []
    for name, rows in payload["pairs"].items():
        series.append(
            {
                "name": name,
                "points": [(row["layer"], row[metric]) for row in rows],
            }
        )
    return series


def plot_report(
    report_path,
    out_path,
    *,
    metric="relative_l2",
    threshold=1e-3,
    log_y=True,
    title=None,
):
    payload = json.loads(Path(report_path).read_text(encoding="utf8"))
    label = {
        "relative_l2": "relative L2 error",
        "cosine": "cosine similarity",
        "max_abs": "max |delta|",
    }[metric]
    name = payload.get("model", "MemT")
    return line_chart(
        series_from(payload, metric),
        out_path,
        title=title or f"{name}: {label} between sessions",
        x_label="layer",
        y_label=label,
        log_y=log_y,
        threshold=threshold if metric != "cosine" else None,
    )


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("report")
    parser.add_argument("out")
    parser.add_argument("--metric", default="relative_l2", choices=METRICS)
    parser.add_argument("--threshold", type=float, default=1e-3)
    parser.add_argument("--linear", action="store_true")
    args = parser.parse_args(argv)
    plot_report(
        args.report,
        args.out,
        metric=args.metric,
        threshold=args.threshold,
        log_y=not args.linear,
    )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
