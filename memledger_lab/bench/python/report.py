"""Summarize completed benchmark waves as CSV; optionally compare to an isolated run."""

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from workload import read_rows

# The interference metrics compare two named traffic groups; which ones is a
# deployment choice, so it is read from configs/tenants.yaml, not hardcoded.
import tenants


def percentile(values, fraction):
    if not values:
        return None
    return round(sorted(values)[math.ceil(fraction * len(values)) - 1], 3)


from objective import ttft as end_to_end_ttft, halves


def slo_metrics(records, seconds, ttft_target_ms, gap_target_ms, *, planned=None, profile="fixed"):
    """Count all planned queries. Failed, missing and unmeasurable streams fail."""
    attempted = [r for r in records if r.get("op")=="query"]
    attaining = ttft_ok_count = gap_ok_count = 0
    for row in attempted:
        ttft_ok, gap_ok = halves(row, ttft_target_ms, gap_target_ms,profile)
        ttft_ok_count += bool(ttft_ok)
        gap_ok_count += bool(gap_ok)
        attaining += bool(ttft_ok and gap_ok)
    total = max(len(attempted), planned or 0)
    return {
        "slo_profile": profile,
        "slo_missing_queries": total-len(attempted),
        "slo_ttft_target_ms": ttft_target_ms,
        "slo_gap_target_ms": gap_target_ms,
        "slo_queries": total,
        "slo_attaining_queries": attaining,
        "slo_attainment_rate": round(attaining / total, 4) if total else None,
        "slo_ttft_attainment_rate": (
            round(ttft_ok_count / total, 4) if total else None
        ),
        "slo_gap_attainment_rate": (
            round(gap_ok_count / total, 4) if total else None
        ),
        "slo_goodput_qps": round(attaining / seconds, 4) if seconds > 0 else None,
    }


def _tenant_rows(groups, tenant):
    """A tenant's rows; a caller that passes one tenant as ``all`` means those."""
    return groups.get(tenant) or groups.get("all") or ()


def cost_fairness_report(
    pairs, request_rates=None, high_frequency_qps=1.0, slo_jain=None
):
    """Expose the runtime pair aggregator next to the SLO fairness report."""
    from sglang.srt.memory.ledger.cost_fairness import (
        cost_fairness_report as aggregate,
    )

    return aggregate(pairs, request_rates, high_frequency_qps, slo_jain)


def fairness_metrics(groups, seconds, ttft_target_ms, gap_target_ms, profile="fixed"):
    """How many tenants there are and how the worst one did.

    Attainment-rate Jain and the p95 dispersion indices are gone. The index
    saturates at 1.0 as soon as every tenant meets its target and is biased by
    unequal sample counts (a heavy tenant issues ten times the queries of a
    quiet one); the dispersion indices were absolute milliseconds, which tracks
    trace length more than interference. Both are replaced by
    ``interference_metrics`` for one shared run and by ``compare`` for the
    baseline-relative slowdown.
    """
    tenants = sorted({row["tenant"] for row in groups.get("all", ())})
    if not tenants:
        return {
            "fairness_tenants": 0,
            "fairness_worst_tenant_slo_rate": None,
        }
    # A tenant that only committed, or whose queries never started, has no
    # attainment to be fair about: it is left out rather than counted as zero,
    # which would make the rate depend on how many tenants failed to send work.
    rates = [
        rate
        for tenant in tenants
        if (
            rate := slo_metrics(
                _tenant_rows(groups, tenant), seconds, ttft_target_ms, gap_target_ms, profile=profile
            )["slo_attainment_rate"]
        )
        is not None
    ]
    return {
        "fairness_tenants": len(tenants),
        "fairness_worst_tenant_slo_rate": round(min(rates), 4) if rates else None,
    }


WINDOW_MS = 3000


def _completion_ms(row):
    """Wave-relative arrival of the first token the user actually saw."""
    ttft = end_to_end_ttft(row)
    start = row.get("start_ms")
    if ttft is None or not isinstance(start, (int, float)):
        return None
    return start + ttft


def _group_rows(groups, name):
    rows = groups.get(name)
    if rows:
        return rows
    return [row for row in groups.get("all", ()) if row.get("group") == name]


def _queue_wait_ms(row):
    """How long past its planned arrival a query was accepted.

    A single session serializes its own turns, so the tenant's previous stream
    is inside this number along with any queueing. Comparing the same tenant's
    isolated run (``compare``) is what separates the two.
    """
    due = row.get("at_ms")
    start = row.get("start_ms")
    if not isinstance(due, (int, float)) or not isinstance(start, (int, float)):
        return None
    wait = row.get("admission_wait_ms")
    return start - due + (wait if isinstance(wait, (int, float)) else 0.0)


def _ttft_values(rows):
    return [
        value
        for row in rows
        if row.get("op") == "query"
        and row.get("ok")
        and (value := end_to_end_ttft(row)) is not None
    ]


def _window_replies(records, window_ms):
    """Scheduled queries answered within ``window_ms`` of their planned arrival.

    The clock starts at the arrival the workload asked for, not at the moment
    the client got around to sending. A quiet tenant whose own previous turn is
    still streaming therefore misses its window, which is the interference this
    counts: its pace was set by someone else's load, not by its own plan.
    """
    total = met = 0
    by_group = defaultdict(lambda: [0, 0])
    for row in records:
        if row.get("op") != "query" or row.get("wave") is None:
            continue
        due = row.get("at_ms")
        if not isinstance(due, (int, float)):
            continue
        group = row.get("group")
        total += 1
        by_group[group][0] += 1
        done = _completion_ms(row) if row.get("ok") else None
        if done is not None and done - due <= window_ms:
            met += 1
            by_group[group][1] += 1
    return total, met, by_group


def interference_metrics(groups, window_ms=WINDOW_MS, seconds=None):
    """High-frequency interference on the low-frequency group, within one run.

    Nothing here needs an isolated baseline. The direction ratio says whether
    the heavy group carries the cost it creates; the tail ratio says whether an
    occasional low-frequency user waits far beyond their own median; the window
    rates say whether a query is still answered inside its own window, split by
    frequency group.
    """
    records = groups.get("all", ())
    compared = tenants.interference()
    low_group, high_group = compared["low"], compared["high"]
    low = _ttft_values(_group_rows(groups, low_group))
    high = _ttft_values(_group_rows(groups, high_group))
    per_tenant = {}
    for tenant in sorted(
        {row.get("tenant") for row in records if row.get("op") == "query"}
    ):
        values = _ttft_values(_tenant_rows(groups, tenant))
        if values:
            per_tenant[tenant] = percentile(values, 0.95)
    middle = median(per_tenant.values()) if per_tenant else None
    planned, served, by_group = _window_replies(records, window_ms)
    # Frequency is a time property: compare the interval the plan asked for with
    # the rate the tenant actually achieved. A tenant whose ratio collapses was
    # held back by someone else's load, not by its own schedule.
    ratios = []
    if seconds:
        for tenant in per_tenant:
            rows = _tenant_rows(groups, tenant)
            interval = next(
                (row["interval_ms"] for row in rows if isinstance(row.get("interval_ms"), int)),
                None,
            )
            queries = sum(
                1 for row in rows if row.get("op") == "query" and row.get("ok")
            )
            if interval and queries:
                ratios.append((queries / seconds) / (1000.0 / interval))

    def group_rate(name):
        total, met = by_group.get(name, (0, 0))
        return round(met / total, 4) if total else None

    low_p95 = percentile(low, 0.95)
    high_p95 = percentile(high, 0.95)
    low_p50 = percentile(low, 0.5)
    low_wait = [
        wait
        for row in _group_rows(groups, low_group)
        if row.get("op") == "query"
        and row.get("ok")
        and (wait := _queue_wait_ms(row)) is not None
    ]
    high_wait = [
        wait
        for row in _group_rows(groups, high_group)
        if row.get("op") == "query"
        and row.get("ok")
        and (wait := _queue_wait_ms(row)) is not None
    ]
    return {
        "interference_window_ms": window_ms,
        "interference_window_queries": planned,
        "interference_window_reply_rate": (
            round(served / planned, 4) if planned else None
        ),
        "interference_window_low_rate": group_rate(low_group),
        "interference_window_high_rate": group_rate(high_group),
        "interference_low_p50_ms": low_p50,
        "interference_low_p95_ms": low_p95,
        "interference_low_p99_ms": percentile(low, 0.99),
        "interference_low_max_ms": round(max(low), 3) if low else None,
        "interference_low_wait_p50_ms": percentile(low_wait, 0.5),
        "interference_low_wait_p95_ms": percentile(low_wait, 0.95),
        "interference_high_wait_p95_ms": percentile(high_wait, 0.95),
        "interference_high_p50_ms": percentile(high, 0.5),
        "interference_high_p95_ms": high_p95,
        "interference_direction_ratio": (
            round(high_p95 / low_p95, 3) if high_p95 and low_p95 else None
        ),
        "interference_low_tail_ratio": (
            round(max(low) / low_p50, 3) if low and low_p50 else None
        ),
        "interference_worst_tenant_p95_ratio": (
            round(max(per_tenant.values()) / middle, 3)
            if per_tenant and middle
            else None
        ),
        "frequency_rate_ratio_min": (
            round(min(ratios), 4) if ratios else None
        ),
        "frequency_rate_ratio_median": (
            round(median(ratios), 4) if ratios else None
        ),
    }


def _session_spans(records):
    """Each session's first request and last completion on the run clock."""
    spans = {}
    arrivals = {}
    for row in records:
        session_id = row.get("session")
        start = row.get("start_ms")
        if session_id is None or not isinstance(start, (int, float)):
            continue
        end = start + (row.get("duration_ms") or 0.0)
        if session_id in spans:
            first, last = spans[session_id]
            spans[session_id] = (min(first, start), max(last, end))
        else:
            spans[session_id] = (start, end)
        if isinstance(row.get("arrival_ms"), int):
            arrivals.setdefault(session_id, row["arrival_ms"])
    return spans, arrivals


def timeline_metrics(groups, seconds, plan):
    """Session throughput and concurrency of a timeline run.

    The timeline workload's point is that offered load is an arrival process,
    so the report has to show the process itself: sessions arriving and
    completing per minute, how many were alive at once, how long a session
    lived, and whether each tenant started the sessions its plan asked for.
    """
    records = groups.get("all", ())
    spans, arrivals = _session_spans(records)
    last = [row for row in records if row.get("session_last")]
    completed = [row for row in last if row.get("ok")]
    durations = [
        row["session_duration_ms"]
        for row in completed
        if isinstance(row.get("session_duration_ms"), (int, float))
    ]
    lag = [
        spans[session_id][0] - arrival
        for session_id, arrival in arrivals.items()
        if session_id in spans
    ]
    # Wall clock is arrivals plus however long the last arrivals take to finish,
    # so a run that keeps up with its plan still ends later than its last
    # arrival. Report the two parts separately; ops/s over the arrival window is
    # the throughput the plan actually asks for.
    arrival_span_ms = (max(arrivals.values()) - min(arrivals.values())) if arrivals else 0
    drain_ms = (max(end for _, end in spans.values()) - max(arrivals.values())) if spans and arrivals else 0
    active = []
    if spans:
        horizon = int(max(end for _, end in spans.values()) // 1000) + 1
        buckets = [0] * horizon
        for start, end in spans.values():
            for second in range(int(start // 1000), min(int(end // 1000), horizon - 1) + 1):
                buckets[second] += 1
        active = buckets
    details = plan.get("timeline", {})
    planned = details.get("tenant_sessions", {})
    window_ms = details.get("window_ms") or 0
    actual = Counter(row["tenant"] for row in completed)
    ratios = [
        (actual[tenant] / seconds) / (count * 1000 / window_ms)
        for tenant, count in planned.items()
        if window_ms and seconds
    ]
    return {
        "timeline_sessions_planned": sum(planned.values()) or None,
        "timeline_sessions_started": len(spans),
        "timeline_sessions_unfinished": sum(planned.values()) - len(completed),
        "timeline_queries_planned": plan["counts"]["query"],
        "timeline_queries_unfinished": plan["counts"]["query"] - sum(r["op"] == "query" and r["ok"] for r in records),
        "timeline_planned_ttft_p95_ms": percentile([r["planned_ttft_ms"] for r in records if "planned_ttft_ms" in r], 0.95),
        "timeline_sessions_completed": len(completed),
        "timeline_sessions_active_mean": (
            round(
                sum(end - start for start, end in spans.values()) / 1000 / seconds, 3
            )
            if spans and seconds
            else None
        ),
        "timeline_sessions_active_p50": percentile(active, 0.5),
        "timeline_sessions_active_p95": percentile(active, 0.95),
        "timeline_sessions_active_max": max(active) if active else None,
        "timeline_session_arrivals_per_min": (
            round(len(spans) / seconds * 60, 3) if seconds else None
        ),
        "timeline_session_completions_per_min": (
            round(len(completed) / seconds * 60, 3) if seconds else None
        ),
        "timeline_session_duration_p50_ms": percentile(durations, 0.5),
        "timeline_session_duration_p95_ms": percentile(durations, 0.95),
        "timeline_arrival_lag_p50_ms": percentile(lag, 0.5),
        "timeline_arrival_lag_p95_ms": percentile(lag, 0.95),
        "timeline_arrival_span_ms": round(arrival_span_ms, 1),
        "timeline_drain_ms": round(drain_ms, 1),
        "timeline_ops_per_s_arrival_window": (
            round(len(records) / (arrival_span_ms / 1000), 3) if arrival_span_ms else None
        ),
        "timeline_ops_per_s_wall": (
            round(len(records) / seconds, 3) if seconds else None
        ),
        "timeline_tenant_session_ratio_min": round(min(ratios), 4) if ratios else None,
        "timeline_tenant_session_ratio_median": (
            round(median(ratios), 4) if ratios else None
        ),
    }


def timeline_windows(directory, records, seconds):
    windows = defaultdict(Counter)
    users = defaultdict(set)
    for p in read_rows(directory / "plan.jsonl"):
        windows[p["arrival_ms"] // 60000]["planned_sessions"] += 1
    for r in records:
        if "start_ms" not in r:
            continue
        start = int(r["start_ms"] // 60000)
        end = int((r["start_ms"] + r["duration_ms"]) // 60000)
        if r["op"] == "query":
            windows[start]["attempts"] += 1
            if r["ok"]:
                windows[end]["answers"] += 1
                users[end].add(r["tenant"])
        if r.get("session_last") and r["ok"]:
            windows[end]["completed_sessions"] += 1
    with (directory / "minutes.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["minute", "planned_sessions", "completed_sessions", "attempts", "answers", "served_tenants", "qps"])
        for i in range(math.ceil(seconds / 60)):
            w = windows[i]
            writer.writerow([i, w["planned_sessions"], w["completed_sessions"], w["attempts"], w["answers"], len(users[i]), w["answers"] / min(60, seconds - i * 60)])


def action_seconds(before, after):
    """Delta of scheduler-observed action wall time for this run."""
    first = before.get("/memt/vdq", {}).get("observed_seconds")
    last = after.get("/memt/vdq", {}).get("observed_seconds")
    if not isinstance(first, dict) or not isinstance(last, dict):
        return None
    keys = {k for k in set(first) | set(last) if not ("d" in first and "d" in last and k.startswith("d") and k[1:].isdigit())}
    if any(
        not isinstance(first.get(key), (float, int))
        or not isinstance(last.get(key), (float, int))
        or last[key] < first[key]
        for key in keys
    ):
        return None
    return round(sum(last[key] - first[key] for key in keys), 6)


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
    """Per-session counters for this run, closed lifecycles included.

    ``/memt/stats`` lists a session only while it exists, so the counters of a
    session the run closed are under ``retired``. A run's own snapshot is written
    after every session closed, which is exactly when both halves are needed to
    attribute migrations and KV hits to the sessions in ``events.jsonl``.
    """
    snapshot = json.loads((directory / "after.json").read_text(encoding="utf8"))
    stats = snapshot.get("/memt/stats", {})
    if stats.get("errors"):
        return {}, {}
    counters = dict(stats.get("retired") or {})
    counters.update(stats.get("sessions") or {})
    ledger = stats.get("ledger") or {}
    return counters, ledger.get("conversations", {})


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


def summary(directory, slo_ttft_ms=None, slo_gap_ms=None, window_ms=WINDOW_MS):
    meta = json.loads((directory / "run.json").read_text(encoding="utf8"))
    if not meta.get("complete") and not (
            meta.get("seconds", 0) and (directory / "plan.jsonl").exists()
            and (directory / "after.json").exists()):
        raise ValueError("Incomplete run requires a measured end time, plan and snapshot")
    parameters = meta.get("parameters", {})
    profile=parameters.get("slo_profile") or "fixed"
    if slo_ttft_ms is None:
        slo_ttft_ms = parameters.get("slo_ttft_ms") or 120.0
    if slo_gap_ms is None:
        slo_gap_ms = parameters.get("slo_gap_ms") or (120. if profile=="length" else 55.)
    slo_ttft_ms = float(slo_ttft_ms)
    slo_gap_ms = float(slo_gap_ms)
    groups = defaultdict(list)
    for row in read_rows(directory / "events.jsonl"):
        for key in ("all", row["group"], row["tenant"]):
            groups[key].append(row)
    counters, conversations = resource_counters(directory)
    before = json.loads((directory / "before.json").read_text(encoding="utf8"))
    after = json.loads((directory / "after.json").read_text(encoding="utf8"))
    observed_seconds = action_seconds(before, after)
    plan_meta = {}
    if parameters.get("timeline") and (directory / "plan.json").exists():
        plan_meta = json.loads(
            (directory / "plan.json").read_text(encoding="utf8")
        )
    totals = Counter()
    tenants = Counter()
    if plan_meta.get("timeline") and (directory / "plan.jsonl").exists():
        for session in read_rows(directory / "plan.jsonl"):
            count = sum(e["op"] == "query" for e in session["events"])
            tenants[session["tenant"]] += count
            for key in ("all", session["group"], session["tenant"]):
                totals[key] += count
        if totals["all"] != plan_meta["counts"]["query"]:
            raise ValueError("timeline query count mismatch")
        for key in totals:
            groups.setdefault(key, [])
    rows = []
    for key, records in groups.items():
        row = dict(
            scope=key,
            **summarize(records, meta["seconds"]),
            **slo_metrics(records, meta["seconds"], slo_ttft_ms, slo_gap_ms, planned=totals.get(key), profile=profile),
            **migration_totals(records, counters),
            **hit_totals(records, counters, conversations),
        )
        attaining = row["slo_attaining_queries"]
        migrated = row["migration_group_bytes"]
        row["migration_bytes_per_slo_query"] = (
            round(migrated / attaining, 3) if attaining and migrated is not None else None
        )
        if key == "all":
            row.update(
                **fairness_metrics(
                    groups, meta["seconds"], slo_ttft_ms, slo_gap_ms, profile
                ),
                **interference_metrics(groups, window_ms, meta["seconds"]),
                action_observed_seconds=observed_seconds,
                action_seconds_per_slo_query=(
                    round(observed_seconds / attaining, 6)
                    if attaining and observed_seconds is not None
                    else None
                ),
            )
            if plan_meta.get("timeline"):
                row.update(
                    **timeline_metrics(groups, meta["seconds"], plan_meta)
                )
                row["timeline_slo_rate_all_planned"] = attaining / plan_meta["counts"]["query"]
                timeline_windows(directory, records, meta["seconds"])
        rows.append(row)
    if tenants:
        all_row = next(r for r in rows if r["scope"]=="all")
        rates = [r["slo_attainment_rate"] for r in rows
                 if r["scope"] in tenants and tenants[r["scope"]] > 0]
        all_row.update(fairness_tenants=len(tenants),
                       fairness_worst_tenant_slo_rate=min(rates, default=None))
    with (directory / "summary.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    payload = {
        "schema": "memt-report-v2",
        "objective": ("client-ttft-max-gap-planned-v1" if profile=="fixed" else "client-length-ttft-max-gap-planned-v2"),
        "complete": bool(meta.get("complete")),
        "label": parameters.get("label"),
        "seconds": meta["seconds"],
        "rows": rows,
    }
    (directory / "summary.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf8"
    )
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
        # Only successes carry a first-token time, and only those can be paired:
        # a query that failed in either run says nothing about interference.
        return {
            (r["wave"], r["source"], r["turn"]): value
            for r in read_rows(root / "events.jsonl")
            if r["tenant"] == tenant
            and r["op"] == "query"
            and r.get("ok")
            and (value := end_to_end_ttft(r)) is not None
        }

    left, right = select(shared), select(isolated)
    if not left or left.keys() != right.keys():
        raise ValueError("Cannot pair these runs")
    delta = [left[k] - right[k] for k in left]
    shared_p95 = percentile(list(left.values()), 0.95)
    isolated_p95 = percentile(list(right.values()), 0.95)
    return {
        "tenant": tenant,
        "paired_queries": len(delta),
        "shared_ttft_p50_ms": percentile(list(left.values()), 0.5),
        "shared_ttft_p95_ms": shared_p95,
        "isolated_ttft_p50_ms": percentile(list(right.values()), 0.5),
        "isolated_ttft_p95_ms": isolated_p95,
        "delta_ttft_p50_ms": percentile(delta, 0.5),
        "delta_ttft_p95_ms": percentile(delta, 0.95),
        "delta_ttft_p99_ms": percentile(delta, 0.99),
        "delta_ttft_max_ms": round(max(delta), 3) if delta else None,
        "slowdown_p95": (
            round(shared_p95 / isolated_p95, 3)
            if shared_p95 and isolated_p95
            else None
        ),
        # Queries pushed past twice their own isolated p95 are the "one user
        # waits very long" cases; a fair policy keeps this at zero.
        "delta_over_2x_isolated_p95": (
            sum(value > 2 * isolated_p95 for value in delta)
            if isolated_p95
            else None
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--isolated", type=Path)
    parser.add_argument("--slo-ttft-ms", type=float)
    parser.add_argument("--slo-gap-ms", type=float)
    # The fair window is how long a low-frequency tenant may wait for a reply.
    parser.add_argument("--fair-window-ms", type=int, default=WINDOW_MS)
    args = parser.parse_args()
    result = (
        compare(args.directory, args.isolated)
        if args.isolated
        else summary(
            args.directory, args.slo_ttft_ms, args.slo_gap_ms, args.fair_window_ms
        )
    )
    print(json.dumps(result, indent=2))
