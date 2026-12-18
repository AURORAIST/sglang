"""Print one table per measured item, from a measure_metrics.sh run.

The report states a measurement and compares systems on it; this mirrors that
by never mixing items. A missing number stays visible as n/a with the reason
rather than being dropped, because an absent recovery column is itself a result.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf8"))
    except (OSError, ValueError):
        return None


def read_summary(path: Path):
    """The `all` row of a bench.py summary.csv, keyed by column."""
    try:
        with path.open(encoding="utf8") as handle:
            for row in csv.DictReader(handle):
                if row.get("scope") == "all":
                    return row
    except OSError:
        return None
    return None


def fmt(value, digits=1):
    if value in (None, "", "None"):
        return "n/a"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def ttft_table(root: Path):
    rows = [("arm", "hit_rate", "ttft_p50", "ttft_p95", "stalls>400", "qps", "kv_resets")]
    found = False
    for arm in sorted((root / "ttft").glob("*")) if (root / "ttft").is_dir() else []:
        summary = read_summary(arm / "run" / "summary.csv")
        if not summary:
            continue
        found = True
        rows.append((
            arm.name,
            fmt(summary.get("kv_hit_rate"), 3),
            fmt(summary.get("ttft_p50_ms")),
            fmt(summary.get("ttft_p95_ms")),
            fmt(summary.get("gaps_over_400ms"), 0),
            fmt(summary.get("qps"), 2),
            fmt(summary.get("kv_resets"), 0),
        ))
    return rows if found else None


def recovery_table(root: Path):
    rows = [("arm", "recovered", "recovery_p50", "resident_p50", "overhead_p50", "mig_ms")]
    found = False
    for arm in sorted((root / "recovery").glob("*")) if (root / "recovery").is_dir() else []:
        summary = read_summary(arm / "run" / "summary.csv")
        if not summary:
            continue
        found = True
        rows.append((
            arm.name,
            fmt(summary.get("recovered_queries"), 0),
            fmt(summary.get("recovery_ttft_p50_ms")),
            fmt(summary.get("resident_ttft_p50_ms")),
            fmt(summary.get("recovery_overhead_p50_ms")),
            fmt(summary.get("migration_ms")),
        ))
    return rows if found else None


def quality_table(root: Path):
    rows = [("mode", "multi_needle", "overwrite", "system_prefix", "failures")]
    found = False
    base = root / "quality"
    for mode in sorted(base.glob("*")) if base.is_dir() else []:
        info = read_json(mode / "run" / "run.json")
        if not info or "scores" not in info:
            continue
        found = True
        scores = info["scores"]

        def acc(category):
            entry = scores.get(category)
            return (
                f"{entry['accuracy'] * 100:.2f}% ({entry['correct']}/{entry['total']})"
                if entry
                else "n/a"
            )

        rows.append((
            mode.name,
            acc("multi_needle"),
            acc("overwrite"),
            acc("system_prefix"),
            fmt(info.get("failures"), 0),
        ))
    return rows if found else None


def chunks_table(root: Path):
    rows = [("arm", "itl_p99", "commit_tps", ">200ms", ">400ms", "qps")]
    found = False
    base = root / "chunks"
    for arm in sorted(base.glob("*")) if base.is_dir() else []:
        summary = read_summary(arm / "run" / "summary.csv")
        if not summary:
            continue
        found = True
        rows.append((
            arm.name,
            fmt(summary.get("itl_p99_ms")),
            fmt(summary.get("commit_tps")),
            fmt(summary.get("gaps_over_200ms"), 0),
            fmt(summary.get("gaps_over_400ms"), 0),
            fmt(summary.get("qps"), 2),
        ))
    return rows if found else None


def shadow_table(root: Path):
    rows = [("arm", "reuse", "reuse_ttft_p50", "ttft_p50", "warm_p50",
             "reuse_rate", "value/gpu_ms", "publish_p50")]
    found = False
    base = root / "shadow"
    for arm in sorted(base.glob("*")) if base.is_dir() else []:
        info = read_json(arm / "run.json")
        if not info:
            continue
        summary = (info.get("summaries") or {}).get("all")
        if not summary:
            continue
        found = True
        publish = []
        episodes = arm / "episodes.jsonl"
        if episodes.is_file():
            for line in episodes.read_text(encoding="utf8").splitlines():
                try:
                    value = json.loads(line).get("c_publish_ms")
                except ValueError:
                    continue
                if isinstance(value, (int, float)):
                    publish.append(value)
        publish.sort()
        rows.append((
            arm.name,
            fmt(summary.get("matched"), 0),
            fmt(summary.get("ttft_reused_p50")),
            fmt(summary.get("ttft_p50")),
            fmt(summary.get("warm_ms_p50")),
            fmt(summary.get("reuse_rate"), 3),
            fmt(summary.get("value_per_gpu_ms"), 3),
            fmt(publish[len(publish) // 2] if publish else None, 2),
        ))
    return rows if found else None


TABLES = (
    ("M1/M3/M6/M7 first token, hit rate, stalls, throughput", ttft_table),
    ("M4 recovery cost", recovery_table),
    ("M9 downstream accuracy", quality_table),
    ("M10 block size / commit depth", chunks_table),
    ("M2/M11 shadow first query and publish latency", shadow_table),
)


def markdown(rows):
    header = rows[0]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    lines.extend("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows[1:])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()

    blocks = []
    for title, builder in TABLES:
        rows = builder(args.directory)
        blocks.append(f"## {title}\n\n" + (markdown(rows) if rows else "n/a (item not measured)"))
    text = "\n\n".join(blocks)
    (args.directory / "metric_table.md").write_text(text + "\n", encoding="utf8")
    print(text)


if __name__ == "__main__":
    main()
