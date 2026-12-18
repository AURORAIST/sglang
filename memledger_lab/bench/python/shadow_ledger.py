"""Join the shadow-on and shadow-off arms into a cost/benefit ledger.

Both arms must have been run by shadow_lab.py with identical parameters. Each
cell (mode, window) is compared as a whole; the ledger never mixes user-visible
latency with GPU milliseconds without saying which is which.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

GROUPS = ("matched", "mismatched", "cold", "no_next_query")


def percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, round(fraction * (len(ordered) - 1))))
    return round(ordered[index], 3)


def load(path):
    run = json.loads((path / "run.json").read_text(encoding="utf8"))
    rows = [
        json.loads(line)
        for line in (path / "episodes.jsonl").read_text(encoding="utf8").splitlines()
        if line.strip()
    ]
    return run, rows


def by_cell(rows):
    cells = {}
    for row in rows:
        cells.setdefault((row["mode"], row["window_ms"]), []).append(row)
    return cells


def author(run, rows_on, rows_off):
    on_cells, off_cells = by_cell(rows_on), by_cell(rows_off)
    cells = []
    for key in sorted(on_cells):
        on = [r for r in on_cells[key] if r["ok"]]
        off = [r for r in off_cells.get(key, []) if r["ok"]]
        publish_off = percentile([r["c_publish_ms"] for r in off], 0.5)
        ttft_off = percentile([r["ttft_ms"] for r in off if r["ttft_ms"] is not None], 0.5)
        entry = {
            "mode": key[0],
            "window_ms": key[1],
            "events": len(on),
            "groups": {group: sum(1 for r in on if r["group"] == group) for group in GROUPS},
            "hit_tokens": sum(r["cached_tokens"] or 0 for r in on),
            "warm_ms": round(sum(r["c_shadow_ms"] or 0 for r in on), 2),
            "publish_on_p50": percentile([r["c_publish_ms"] for r in on], 0.5),
            "publish_on_p95": percentile([r["c_publish_ms"] for r in on], 0.95),
            "publish_on_p99": percentile([r["c_publish_ms"] for r in on], 0.99),
            "publish_off_p50": publish_off,
            "ttft_on_p50": percentile(
                [r["ttft_ms"] for r in on if r["ttft_ms"] is not None], 0.5
            ),
            "ttft_off_p50": ttft_off,
        }
        # Latency ledger, milliseconds of user-visible time.
        match = [r for r in on if r["group"] == "matched" and r["ttft_ms"] is not None]
        entry["saved_ms"] = (
            round(sum(max(0.0, (ttft_off or 0) - r["ttft_ms"]) for r in match), 2)
            if match
            else 0.0
        )
        entry["waste_ms"] = round(
            sum(
                r["c_shadow_ms"] or 0
                for r in on
                if r["group"] in ("mismatched", "cold", "no_next_query")
            ),
            2,
        )
        entry["publish_penalty_ms"] = round(
            sum(
                max(0.0, (r["c_publish_ms"] or 0) - (publish_off or 0)) for r in on
            ),
            2,
        )
        # Every warm-up is paid for, including the ones that hit. Charging only
        # the wasted ones made a hit look free: the old net added the saved
        # latency without ever subtracting the GPU time that bought it.
        entry["net_ms"] = round(
            entry["saved_ms"] - entry["warm_ms"] - entry["publish_penalty_ms"], 2
        )
        # Hits a single warm-up must earn to break even. Above 1.0 the scheme
        # cannot pay for itself with one reuse per warm-up, whatever the policy.
        entry["break_even_hits_per_warm"] = (
            round(entry["warm_ms"] / entry["saved_ms"], 3)
            if entry["saved_ms"] > 0
            else None
        )
        entry["hits"] = entry["groups"]["matched"]
        cells.append(entry)

    totals = {
        key: round(sum(cell[key] for cell in cells), 2)
        for key in ("saved_ms", "waste_ms", "publish_penalty_ms", "net_ms")
    }
    totals["events"] = sum(cell["events"] for cell in cells)
    totals["hit_tokens"] = sum(cell["hit_tokens"] for cell in cells)
    totals["hits"] = sum(cell["hits"] for cell in cells)
    totals["warm_ms"] = round(sum(cell["warm_ms"] for cell in cells), 2)
    totals["break_even_hits_per_warm"] = (
        round(totals["warm_ms"] / totals["saved_ms"], 3)
        if totals["saved_ms"] > 0
        else None
    )
    return {"parameters": run["parameters"], "cells": cells, "totals": totals}


def markdown(ledger):
    lines = [
        "| cell | n | matched | mismatch | cold | no next | hit tok | warm ms | publish p50 on/off | next TTFT on/off | saved | waste | pub penalty | net (all warm paid) | break-even hits/warm |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cell in ledger["cells"]:
        groups = cell["groups"]
        lines.append(
            f"| {cell['mode']}@{cell['window_ms']} | {cell['events']} | "
            f"{groups['matched']} | {groups['mismatched']} | {groups['cold']} | "
            f"{groups['no_next_query']} | {cell['hit_tokens']} | {cell['warm_ms']} | "
            f"{cell['publish_on_p50']}/{cell['publish_off_p50']} | "
            f"{cell['ttft_on_p50']}/{cell['ttft_off_p50']} | "
            f"{cell['saved_ms']} | {cell['waste_ms']} | "
            f"{cell['publish_penalty_ms']} | {cell['net_ms']} | "
            f"{cell['break_even_hits_per_warm']} |"
        )
    total = ledger["totals"]
    lines.append(
        f"| **total** | {total['events']} | | | | | {total['hit_tokens']} | "
        f"{total['warm_ms']} | | | {total['saved_ms']} | {total['waste_ms']} | "
        f"{total['publish_penalty_ms']} | **{total['net_ms']}** | "
        f"{total['break_even_hits_per_warm']} |"
    )
    lines.append("")
    lines.append(
        "net = saved - all warm - publish penalty. waste is a diagnostic subset "
        "of warm and is not subtracted twice. break-even > 1 means one hit per "
        "warm-up cannot repay the warm-up."
    )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--on", type=Path, required=True)
    parser.add_argument("--off", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    run_on, rows_on = load(args.on)
    run_off, rows_off = load(args.off)
    for key in ("episodes", "history_tokens", "fact_tokens", "windows", "modes"):
        if run_on["parameters"].get(key) != run_off["parameters"].get(key):
            raise SystemExit(f"arms differ on {key}; rerun them with one configuration")

    ledger = author(run_on, rows_on, rows_off)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "ledger.json").write_text(json.dumps(ledger, indent=2), encoding="utf8")
    (args.out / "ledger.md").write_text(markdown(ledger) + "\n", encoding="utf8")
    print(markdown(ledger))
    print(json.dumps(ledger["totals"], indent=2))


if __name__ == "__main__":
    main()
