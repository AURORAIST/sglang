"""Summarize completed benchmark waves as CSV; optionally compare to an isolated run."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

from workload import read_rows


def percentile(values, fraction):
    if not values:
        return None
    return round(sorted(values)[math.ceil(fraction * len(values)) - 1], 3)


def summarize(records, seconds):
    queries = [r for r in records if r["op"] == "query" and r["ok"]]
    commits = [r for r in records if r["op"] != "query" and r["ok"]]
    gaps = [dt for r in queries for dt in r["gaps_ms"]]
    single = [dt for r in queries if not r["coalesced"] for dt in r["gaps_ms"]]
    ttft = [r["ttft_ms"] for r in queries]
    # Recovery is measured inside one run: the same workload, split by whether
    # the session was already resident. Differencing two runs would mix load.
    recovered = [r["ttft_ms"] for r in queries if r.get("recovered")]
    resident = [r["ttft_ms"] for r in queries if r.get("resident_before") is True]
    measured = [r for r in queries if r["cached_tokens"] is not None]
    # Waiting for a GPU slot is capacity pressure the report counts as a stall,
    # so it is reported next to the latency it would otherwise hide inside.
    waits = [r.get("admission_wait_ms") or 0.0 for r in queries]
    inputs = sum(r["input_tokens"] for r in measured)
    complete = sum(r["output_tokens"] for r in queries)
    recovery_p50 = percentile(recovered, 0.5)
    resident_p50 = percentile(resident, 0.5)
    return {
        "queries": len(queries),
        "commits": len(commits),
        "failures": sum(not r["ok"] for r in records),
        "timeouts": sum(r.get("error_type") == "TimeoutError" for r in records),
        "skipped": sum(r.get("skipped", 0) for r in records),
        "qps": round(len(queries) / seconds, 4),
        "output_tps": round(complete / seconds, 3),
        "commit_tps": round(sum(r["input_tokens"] for r in commits) / seconds, 3),
        "ttft_p50_ms": percentile(ttft, 0.5),
        "ttft_p95_ms": percentile(ttft, 0.95),
        "itl_p99_ms": percentile(single, 0.99),
        "stream_gap_p99_ms": percentile(gaps, 0.99),
        "merged_queries": sum(r["coalesced"] for r in queries),
        "gaps_over_200ms": sum(dt > 200 for dt in gaps),
        "gaps_over_400ms": sum(dt > 400 for dt in gaps),
        "stalled_queries": sum(wait > 0 for wait in waits),
        "stalls_over_400ms": sum(wait > 400 for wait in waits),
        "admission_wait_p50_ms": percentile(waits, 0.5),
        "admission_wait_p95_ms": percentile(waits, 0.95),
        "ttft_with_wait_p50_ms": percentile(
            [r["ttft_ms"] + (r.get("admission_wait_ms") or 0.0) for r in queries], 0.5
        ),
        "ttft_with_wait_p95_ms": percentile(
            [r["ttft_ms"] + (r.get("admission_wait_ms") or 0.0) for r in queries], 0.95
        ),
        "commit_p95_ms": percentile([r["duration_ms"] for r in commits], 0.95),
        "start_lag_p95_ms": percentile([r["lag_ms"] for r in records], 0.95),
        "cache_coverage": len(measured),
        "cached_token_fraction": round(
            sum(r["cached_tokens"] for r in measured) / inputs, 6
        )
        if inputs
        else None,
        "recovered_queries": len(recovered),
        "recovery_ttft_p50_ms": recovery_p50,
        "recovery_ttft_p95_ms": percentile(recovered, 0.95),
        "resident_ttft_p50_ms": resident_p50,
        "recovery_overhead_p50_ms": (
            round(recovery_p50 - resident_p50, 3)
            if recovery_p50 is not None and resident_p50 is not None
            else None
        ),
    }


def resource_counters(directory):
    snapshot = json.loads((directory / "after.json").read_text(encoding="utf8"))
    stats = snapshot.get("/memt/stats", {})
    if stats.get("errors"):
        return {}, {}
    ledger = stats.get("ledger") or {}
    return stats.get("sessions", {}), ledger.get("conversations", {})


def migration_totals(records, counters):
    ids = {r["session"] for r in records}
    totals = {"migrations": None, "migration_group_bytes": None, "migration_ms": None}
    if ids.issubset(counters):
        for field in totals:
            key = "migration_seconds" if field == "migration_ms" else field
            values = [counters[sid].get(key) for sid in ids]
            if all(isinstance(x, (float, int)) for x in values):
                totals[field] = round(
                    sum(values) * (1000 if field == "migration_ms" else 1), 3
                )
    return totals


def hit_totals(records, counters, conversations=None):
    """KV hit rate and resets for the sessions in one group.

    Read from the server's counters rather than from ``cached_tokens``: with the
    radix cache disabled the client reports no cached tokens even when MemT
    served the prefix from its own published slot.

    Two rates are reported because they answer different questions:
    ``kv_hit_rate`` is per call (how often a lookup found state) while
    ``token_hit_rate`` is per token (how much of the prompt was served from
    retained state). A workload of one large and many tiny queries makes the
    first look good and the second honest.
    """
    ids = {r["session"] for r in records}
    hits = misses = resets = 0
    for session_id in ids:
        entry = counters.get(session_id)
        if not isinstance(entry, dict):
            continue
        hits += int(entry.get("kv_hits") or 0)
        misses += int(entry.get("kv_misses") or 0)
        resets += int(entry.get("kv_resets") or 0)
    total = hits + misses
    reads = reused = 0
    for session_id in ids:
        entry = (conversations or {}).get(session_id)
        if not isinstance(entry, dict):
            continue
        reads += int(entry.get("tokens_read") or 0)
        reused += int(entry.get("tokens_reused") or 0)
    return {
        "kv_hits": hits,
        "kv_misses": misses,
        "kv_hit_rate": round(hits / total, 4) if total else None,
        "kv_resets": resets,
        "tokens_read": reads or None,
        "tokens_reused": reused or None,
        "token_hit_rate": round(reused / reads, 4) if reads else None,
    }


def summary(directory):
    meta = json.loads((directory / "run.json").read_text(encoding="utf8"))
    if not meta.get("complete"):
        raise ValueError("Run did not complete")
    groups = defaultdict(list)
    for row in read_rows(directory / "events.jsonl"):
        for key in ("all", row["group"], row["tenant"]):
            groups[key].append(row)
    counters, conversations = resource_counters(directory)
    rows = [
        dict(
            scope=k,
            **summarize(v, meta["seconds"]),
            **migration_totals(v, counters),
            **hit_totals(v, counters, conversations),
        )
        for k, v in groups.items()
    ]
    with (directory / "summary.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def compare(shared, isolated):
    info = [
        json.loads((p / "run.json").read_text(encoding="utf8"))
        for p in (shared, isolated)
    ]
    if any(not m.get("complete") or m.get("failures") for m in info):
        raise ValueError("Comparison requires two successful runs")
    tenant = info[1]["parameters"]["only"]
    if not tenant or info[0]["parameters"]["only"]:
        raise ValueError("Expected shared run and isolated --only tenant run")
    for key in ("parameters", "hashes"):
        ignore = (
            {"only", "out", "url", "trace", "label"} if key == "parameters" else set()
        )
        a, b = [{k: v for k, v in m[key].items() if k not in ignore} for m in info]
        if a != b:
            raise ValueError("Trace or workload parameters differ")

    def select(root):
        return {
            (r["wave"], r["source"], r["turn"]): r["ttft_ms"]
            for r in read_rows(root / "events.jsonl")
            if r["tenant"] == tenant and r["op"] == "query"
        }

    left, right = select(shared), select(isolated)
    if not left or left.keys() != right.keys():
        raise ValueError("Cannot pair these runs")
    delta = [left[k] - right[k] for k in left]
    return {
        "tenant": tenant,
        "paired_queries": len(delta),
        "delta_ttft_p50_ms": percentile(delta, 0.5),
        "delta_ttft_p95_ms": percentile(delta, 0.95),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--isolated", type=Path)
    args = parser.parse_args()
    result = (
        compare(args.directory, args.isolated)
        if args.isolated
        else summary(args.directory)
    )
    print(json.dumps(result, indent=2))
