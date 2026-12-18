"""Replay recorded shadow runs through admission policies.

No server, no GPU: each recorded event already carries the warm cost, whether
the next query matched, and how much the control path was delayed. A policy only
decides whether that warm-up would have been allowed.

Three policies are compared. The hint policy is an *oracle* stand-in for a
client hint channel that does not exist yet; it is labelled as such in the
output and must not be read as evidence about real hint accuracy.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from sglang.srt.memory.shadow_admission import (
    MIN_SAMPLES_FOR_PREDICTION,
    estimate_costs,
)

SLOW_MS = 200.0


def load(path):
    return [
        json.loads(line)
        for line in (path / "episodes.jsonl").read_text(encoding="utf8").splitlines()
        if line.strip()
    ]


def baselines(rows):
    """Per-cell medians from the control arm, used to price an exposure."""
    cells = defaultdict(list)
    for row in rows:
        if row["ok"]:
            cells[(row["mode"], row["window_ms"])].append(row)
    publish, commit = {}, {}
    for key, group in cells.items():
        publish[key] = sorted(r["c_publish_ms"] for r in group)[len(group) // 2]
        commit[key] = sorted(r["c_commit_ms"] for r in group)[len(group) // 2]
    return publish, commit


def exposures(row, publish_base, commit_base):
    """Measured user-visible delay the warm-up added to a control point."""
    publish = max(0.0, (row["c_publish_ms"] or 0) - publish_base)
    commit = max(0.0, (row["c_commit_ms"] or 0) - commit_base)
    return publish + commit


def evaluate(rows, decisions, publish_base, commit_base):
    latency = gpu = 0.0
    admitted = hits = exposed = 0
    for row, allow in zip(rows, decisions):
        if not allow:
            continue
        admitted += 1
        warm = row["c_shadow_ms"]
        if warm is None:
            warm, _ = estimate_costs(row["prefix_tokens"] or 0)
        gpu += warm
        delay = exposures(
            row,
            publish_base[(row["mode"], row["window_ms"])],
            commit_base[(row["mode"], row["window_ms"])],
        )
        if delay > SLOW_MS:
            exposed += 1
        if row["group"] == "matched":
            hits += 1
            saved = row.get("_saved_ms") or 0.0
            latency += saved - delay
        else:
            latency -= delay
    return {
        "admitted": admitted,
        "hits": hits,
        "exposures": exposed,
        "g_latency_ms": round(latency, 1),
        "g_gpu_ms": round(gpu, 1),
    }


def policies(rows):
    always = [True] * len(rows)

    # Oracle hint: exactly the events that turned out to be reused. Upper bound.
    oracle = [row["group"] == "matched" for row in rows]

    # Predictive: per-mode EWMA of realised hits, cold until it has samples.
    ewma, seen, predicted = {}, {}, []
    for row in rows:
        key = row["mode"]
        rate = ewma.get(key, 0.0)
        allow = seen.get(key, 0) >= MIN_SAMPLES_FOR_PREDICTION and rate >= 0.5
        predicted.append(allow)
        hit = 1.0 if row["group"] == "matched" else 0.0
        ewma[key] = rate * 0.8 + hit * 0.2
        seen[key] = seen.get(key, 0) + 1
    return {"always-on": always, "explicit-hint(oracle)": oracle, "predictive": predicted}


def attach_savings(rows, off_rows):
    """Per-event saved latency, from the paired control arm."""
    by_cell = defaultdict(list)
    for row in off_rows:
        if row["ok"] and row["ttft_ms"] is not None:
            by_cell[(row["mode"], row["window_ms"])].append(row["ttft_ms"])
    for row in rows:
        base = by_cell.get((row["mode"], row["window_ms"])) or []
        if base and row["ttft_ms"] is not None and row["group"] == "matched":
            median = sorted(base)[len(base) // 2]
            row["_saved_ms"] = max(0.0, median - row["ttft_ms"])
        else:
            row["_saved_ms"] = 0.0


def buckets(rows, decisions, publish_base, commit_base, label):
    table = {}
    for row, allow in zip(rows, decisions):
        key = f"{(row['prefix_tokens'] or 0) // 1024}k"
        table.setdefault(key, ([], []))
        table[key][0].append(row)
        table[key][1].append(allow)
    return {key: evaluate(rows_, allow_, publish_base, commit_base) for key, (rows_, allow_) in table.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--on", type=Path, required=True)
    parser.add_argument("--off", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    on_rows = [r for r in load(args.on) if r["ok"]]
    off_rows = [r for r in load(args.off) if r["ok"]]
    attach_savings(on_rows, off_rows)
    publish_base, commit_base = baselines(off_rows)

    results = {}
    for name, decisions in policies(on_rows).items():
        results[name] = evaluate(on_rows, decisions, publish_base, commit_base)

    length = buckets(
        on_rows, [True] * len(on_rows), publish_base, commit_base, "always-on"
    )

    report = {
        "events": len(on_rows),
        "policies": results,
        "by_prefix_length": length,
        "notes": [
            "hint policy is an oracle upper bound, not measured hint accuracy",
            "latency and GPU columns are separate ledgers and must not be summed",
            f"exposure = control-path delay above {SLOW_MS:.0f} ms versus the control arm",
        ],
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "admission_sim.json").write_text(json.dumps(report, indent=2), encoding="utf8")

    header = f"{'policy':<26}{'admitted':>9}{'hits':>6}{'exposed':>9}{'latency ms':>12}{'gpu ms':>9}"
    print(header)
    for name, row in results.items():
        print(
            f"{name:<26}{row['admitted']:>9}{row['hits']:>6}{row['exposures']:>9}"
            f"{row['g_latency_ms']:>12}{row['g_gpu_ms']:>9}"
        )
    for note in report["notes"]:
        print("note:", note)


if __name__ == "__main__":
    main()
