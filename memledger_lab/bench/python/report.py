"""Summarize completed benchmark waves as CSV; optionally compare to an isolated run."""

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from html import escape
from math import isclose, isfinite
from pathlib import Path
from statistics import median
from types import SimpleNamespace

from workload import Objective, Workload
read_rows = Workload.read_rows
is_timeline = Workload.is_timeline
load_plan = Workload.load_plan
planned_timeline = Workload.planned_timeline
from pipeline import Tenants, Versions


SRC = Path(__file__).resolve().parents[2] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from memledger_lab.plotting.svg import line_chart

GROUPS = {"all", "quiet", "medium", "heavy", "deferred"}
FAIRNESS_FIELD = "interference_window_reply_rate"


WINDOW_MS = 3000
PAPER_METRICS_SCHEMA = "memt-paper-metrics-v1"
class Report:
    Counter = Counter
    Path = Path
    Tenants = Tenants
    Workload = Workload
    argparse = argparse
    csv = csv
    defaultdict = defaultdict
    json = json
    math = math
    median = median
    read_rows = read_rows
    WINDOW_MS = WINDOW_MS
    PAPER_METRICS_SCHEMA = PAPER_METRICS_SCHEMA

    @staticmethod
    def percentile(values, fraction):
        if not values:
            return None
        return round(sorted(values)[Report.math.ceil(fraction * len(values)) - 1], 3)





    @staticmethod
    def slo_metrics(records, seconds, ttft_target_ms, gap_target_ms, *, planned=None, profile="fixed", gap_rule="max"):
        """Count all planned queries. Failed, missing and unmeasurable streams fail."""
        attempted = [r for r in records if r.get("op")=="query"]
        attaining = ttft_ok_count = gap_ok_count = 0
        for row in attempted:
            ttft_ok, gap_ok = halves(row, ttft_target_ms, gap_target_ms, profile, gap_rule=gap_rule)
            ttft_ok_count += bool(ttft_ok)
            gap_ok_count += bool(gap_ok)
            attaining += bool(ttft_ok and gap_ok)
        total = max(len(attempted), planned or 0)
        return {
            "slo_profile": profile,
            "slo_gap_rule": gap_rule,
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



    @staticmethod
    def _tenant_rows(groups, tenant):
        """A tenant's rows; a caller that passes one tenant as ``all`` means those."""
        return groups.get(tenant) or groups.get("all") or ()



    @staticmethod
    def cost_fairness_report(
        pairs, request_rates=None, high_frequency_qps=1.0, slo_jain=None
    ):
        """Expose the runtime pair aggregator next to the SLO fairness report."""
        from sglang.srt.memory.ledger.cost_fairness import (
            cost_fairness_report as aggregate,
        )

        return aggregate(pairs, request_rates, high_frequency_qps, slo_jain)



    @staticmethod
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
                rate := Report.slo_metrics(
                    Report._tenant_rows(groups, tenant), seconds, ttft_target_ms, gap_target_ms, profile=profile
                )["slo_attainment_rate"]
            )
            is not None
        ]
        return {
            "fairness_tenants": len(tenants),
            "fairness_worst_tenant_slo_rate": round(min(rates), 4) if rates else None,
        }





    @staticmethod
    def _completion_ms(row):
        """Wave-relative arrival of the first token the user actually saw."""
        ttft = end_to_end_ttft(row)
        start = row.get("start_ms")
        if ttft is None or not isinstance(start, (int, float)):
            return None
        return start + ttft



    @staticmethod
    def _group_rows(groups, name):
        rows = groups.get(name)
        if rows:
            return rows
        return [row for row in groups.get("all", ()) if row.get("group") == name]



    @staticmethod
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



    @staticmethod
    def _ttft_values(rows):
        return [
            value
            for row in rows
            if row.get("op") == "query"
            and row.get("ok")
            and (value := end_to_end_ttft(row)) is not None
        ]



    @staticmethod
    def _window_replies(records, window_ms):
        """Scheduled queries answered within ``window_ms`` of their planned arrival.

        The clock starts at the arrival the workload asked for, not at the moment
        the client got around to sending. A quiet tenant whose own previous turn is
        still streaming therefore misses its window, which is the interference this
        counts: its pace was set by someone else's load, not by its own plan.
        """
        total = met = 0
        by_group = Report.defaultdict(lambda: [0, 0])
        for row in records:
            if row.get("op") != "query" or row.get("wave") is None:
                continue
            due = row.get("at_ms")
            if not isinstance(due, (int, float)):
                continue
            group = row.get("group")
            total += 1
            by_group[group][0] += 1
            done = Report._completion_ms(row) if row.get("ok") else None
            if done is not None and done - due <= window_ms:
                met += 1
                by_group[group][1] += 1
        return total, met, by_group



    @staticmethod
    def interference_metrics(groups, window_ms=WINDOW_MS, seconds=None):
        """High-frequency interference on the low-frequency group, within one run.

        Nothing here needs an isolated baseline. The direction ratio says whether
        the heavy group carries the cost it creates; the tail ratio says whether an
        occasional low-frequency user waits far beyond their own median; the window
        rates say whether a query is still answered inside its own window, split by
        frequency group.
        """
        records = groups.get("all", ())
        compared = Report.Tenants.interference()
        low_group, high_group = compared["low"], compared["high"]
        low = Report._ttft_values(Report._group_rows(groups, low_group))
        high = Report._ttft_values(Report._group_rows(groups, high_group))
        per_tenant = {}
        for tenant in sorted(
            {row.get("tenant") for row in records if row.get("op") == "query"}
        ):
            values = Report._ttft_values(Report._tenant_rows(groups, tenant))
            if values:
                per_tenant[tenant] = Report.percentile(values, 0.95)
        middle = Report.median(per_tenant.values()) if per_tenant else None
        planned, served, by_group = Report._window_replies(records, window_ms)
        # Frequency is a time property: compare the interval the plan asked for with
        # the rate the tenant actually achieved. A tenant whose ratio collapses was
        # held back by someone else's load, not by its own schedule.
        ratios = []
        if seconds:
            for tenant in per_tenant:
                rows = Report._tenant_rows(groups, tenant)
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

        low_p95 = Report.percentile(low, 0.95)
        high_p95 = Report.percentile(high, 0.95)
        low_p50 = Report.percentile(low, 0.5)
        low_wait = [
            wait
            for row in Report._group_rows(groups, low_group)
            if row.get("op") == "query"
            and row.get("ok")
            and (wait := Report._queue_wait_ms(row)) is not None
        ]
        high_wait = [
            wait
            for row in Report._group_rows(groups, high_group)
            if row.get("op") == "query"
            and row.get("ok")
            and (wait := Report._queue_wait_ms(row)) is not None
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
            "interference_low_p99_ms": Report.percentile(low, 0.99),
            "interference_low_max_ms": round(max(low), 3) if low else None,
            "interference_low_wait_p50_ms": Report.percentile(low_wait, 0.5),
            "interference_low_wait_p95_ms": Report.percentile(low_wait, 0.95),
            "interference_high_wait_p95_ms": Report.percentile(high_wait, 0.95),
            "interference_high_p50_ms": Report.percentile(high, 0.5),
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
                round(Report.median(ratios), 4) if ratios else None
            ),
        }



    @staticmethod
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



    @staticmethod
    def timeline_metrics(groups, seconds, plan):
        """Session throughput and concurrency of a timeline run.

        The timeline workload's point is that offered load is an arrival process,
        so the report has to show the process itself: sessions arriving and
        completing per minute, how many were alive at once, how long a session
        lived, and whether each tenant started the sessions its plan asked for.
        """
        records = groups.get("all", ())
        spans, arrivals = Report._session_spans(records)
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
        actual = Report.Counter(row["tenant"] for row in completed)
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
            "timeline_planned_ttft_p95_ms": Report.percentile([r["planned_ttft_ms"] for r in records if "planned_ttft_ms" in r], 0.95),
            "timeline_sessions_completed": len(completed),
            "timeline_sessions_active_mean": (
                round(
                    sum(end - start for start, end in spans.values()) / 1000 / seconds, 3
                )
                if spans and seconds
                else None
            ),
            "timeline_sessions_active_p50": Report.percentile(active, 0.5),
            "timeline_sessions_active_p95": Report.percentile(active, 0.95),
            "timeline_sessions_active_max": max(active) if active else None,
            "timeline_session_arrivals_per_min": (
                round(len(spans) / seconds * 60, 3) if seconds else None
            ),
            "timeline_session_completions_per_min": (
                round(len(completed) / seconds * 60, 3) if seconds else None
            ),
            "timeline_session_duration_p50_ms": Report.percentile(durations, 0.5),
            "timeline_session_duration_p95_ms": Report.percentile(durations, 0.95),
            "timeline_arrival_lag_p50_ms": Report.percentile(lag, 0.5),
            "timeline_arrival_lag_p95_ms": Report.percentile(lag, 0.95),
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
                round(Report.median(ratios), 4) if ratios else None
            ),
        }



    @staticmethod
    def timeline_windows(directory, records, seconds):
        windows = Report.defaultdict(Report.Counter)
        users = Report.defaultdict(set)
        for p in Report.read_rows(directory / "plan.jsonl"):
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
            writer = Report.csv.writer(f)
            writer.writerow(["minute", "planned_sessions", "completed_sessions", "attempts", "answers", "served_tenants", "qps"])
            for i in range(Report.math.ceil(seconds / 60)):
                w = windows[i]
                writer.writerow([i, w["planned_sessions"], w["completed_sessions"], w["attempts"], w["answers"], len(users[i]), w["answers"] / min(60, seconds - i * 60)])



    @staticmethod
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



    @staticmethod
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
        recovery_p50 = Report.percentile(recovered, 0.5)
        resident_p50 = Report.percentile(resident, 0.5)
        return {
            "queries": len(queries),
            "commits": len(commits),
            "failures": sum(not r["ok"] for r in records),
            "timeouts": sum(r.get("error_type") == "TimeoutError" for r in records),
            "skipped": sum(r.get("skipped", 0) for r in records),
            "qps": round(len(queries) / seconds, 4),
            "output_tps": round(complete / seconds, 3),
            "commit_tps": round(sum(r["input_tokens"] for r in commits) / seconds, 3),
            "ttft_p50_ms": Report.percentile(ttft, 0.5),
            "ttft_p95_ms": Report.percentile(ttft, 0.95),
            "itl_p99_ms": Report.percentile(single, 0.99),
            "stream_gap_p99_ms": Report.percentile(gaps, 0.99),
            "merged_queries": sum(r["coalesced"] for r in queries),
            "gaps_over_200ms": sum(dt > 200 for dt in gaps),
            "gaps_over_400ms": sum(dt > 400 for dt in gaps),
            "gaps_over_500ms": sum(dt > 500 for dt in gaps),
            "stream_gap_max_ms": round(max(gaps), 3) if gaps else None,
            "stalled_queries": sum(wait > 0 for wait in waits),
            "stalls_over_400ms": sum(wait > 400 for wait in waits),
            "admission_wait_p50_ms": Report.percentile(waits, 0.5),
            "admission_wait_p95_ms": Report.percentile(waits, 0.95),
            "ttft_with_wait_p50_ms": Report.percentile(
                [r["ttft_ms"] + (r.get("admission_wait_ms") or 0.0) for r in queries], 0.5
            ),
            "ttft_with_wait_p95_ms": Report.percentile(
                [r["ttft_ms"] + (r.get("admission_wait_ms") or 0.0) for r in queries], 0.95
            ),
            "commit_p95_ms": Report.percentile([r["duration_ms"] for r in commits], 0.95),
            "start_lag_p95_ms": Report.percentile([r["lag_ms"] for r in records], 0.95),
            "cache_coverage": len(measured),
            "cached_token_fraction": round(
                sum(r["cached_tokens"] for r in measured) / inputs, 6
            )
            if inputs
            else None,
            "recovered_queries": len(recovered),
            "recovery_ttft_p50_ms": recovery_p50,
            "recovery_ttft_p95_ms": Report.percentile(recovered, 0.95),
            "resident_ttft_p50_ms": resident_p50,
            "recovery_overhead_p50_ms": (
                round(recovery_p50 - resident_p50, 3)
                if recovery_p50 is not None and resident_p50 is not None
                else None
            ),
        }



    @staticmethod
    def resource_counters(directory):
        """Per-session counters for this run, closed lifecycles included.

        ``/memt/stats`` lists a session only while it exists, so the counters of a
        session the run closed are under ``retired``. A run's own snapshot is written
        after every session closed, which is exactly when both halves are needed to
        attribute migrations and KV hits to the sessions in ``events.jsonl``.
        """
        snapshot = Report.json.loads((directory / "after.json").read_text(encoding="utf8"))
        stats = snapshot.get("/memt/stats", {})
        if stats.get("errors"):
            return {}, {}
        counters = dict(stats.get("retired") or {})
        counters.update(stats.get("sessions") or {})
        ledger = stats.get("ledger") or {}
        return counters, ledger.get("conversations", {})



    @staticmethod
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



    @staticmethod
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



    @staticmethod
    def latency_distribution(records, seconds, *, planned):
        """All observable timings. Unseen, failed and collapsed streams are explicit."""
        queries = [r for r in records if r["op"] == "query"]
        commits = [r for r in records if r["op"] == "commit"]
        valid = []
        for r in queries:
            first = end_to_end_ttft(r)
            gaps = r.get("gaps_ms") or []
            if (r.get("ok") and first is not None and Report.math.isfinite(first) and first >= 0
                    and not r.get("coalesced") and r.get("output_tokens", 0) > 0
                    and len(gaps) == r["output_tokens"] - 1
                    and all(Report.math.isfinite(g) and g >= 0 for g in gaps)
                    and Report.math.isfinite(r.get("planned_ttft_ms", Report.math.nan))):
                valid.append(r)
        out = dict(planned_queries=planned, observed_queries=len(queries), valid_queries=len(valid),
                   missing_queries=max(0, planned-len(queries)), invalid_queries=len(queries)-len(valid),
                   committed=sum(bool(x.get("ok")) for x in commits),
                   failures=sum(not r.get("ok") for r in records),
                   valid_queries_per_s=len(valid)/seconds, tokens_per_s=sum(r["output_tokens"] for r in valid)/seconds)
        samples = {
            "ttft": [end_to_end_ttft(r) for r in valid],
            "arrival_ttft": [r["planned_ttft_ms"] for r in valid],
            "maxgap": [max(r["gaps_ms"], default=0.) for r in valid],
            "all_gaps": [v for r in valid for v in r["gaps_ms"]],
            "terminal_gap": [r["gaps_ms"][-1] for r in valid if r["gaps_ms"]],
            "nonterminal_max": [max(r["gaps_ms"][:-1], default=0.) for r in valid],
            "commit": [r["end_ms"]-r["start_ms"] for r in commits if r.get("ok")],
            "completion": [r["end_ms"]-r["at_ms"] for r in valid],
        }
        for label, seq in samples.items():
            a = sorted(seq)
            out[label + "_n"] = len(a)
            for key, q in [("p50", .5), ("p95", .95), ("p99", .99), ("max", 1.)]:
                out[label + "_" + key + "_ms"] = Report.percentile(a, q)
            k = Report.math.ceil(len(a)/100)
            out[label + "_worst_1pct_mean_ms"] = round(sum(a[-k:])/k, 3) if k else None
        return out



    @staticmethod
    def tail_summary(directory, meta):
        groups = Report.defaultdict(list)
        totals = Report.Counter()
        for lane in Report.read_rows(directory / "plan.jsonl"):
            for key in ("all", "tenant/" + lane["tenant"]):
                totals[key] += sum(r["op"] == "query" for r in lane["events"])
        for r in Report.read_rows(directory / "events.jsonl"):
            for key in ("all", "tenant/" + r["tenant"]):
                groups[key].append(r)
        if not totals or not meta.get("seconds", 0) > 0:
            raise ValueError("A measured timeline and its plan are required")
        rows = [dict(group=k, **Report.latency_distribution(groups[k], meta["seconds"], planned=n))
                for k, n in totals.items()]
        counters = conversations = {}
        if (directory / "after.json").is_file():
            counters, conversations = Report.resource_counters(directory)
        parameters = meta.get("parameters", {})
        for row in rows:
            row.update(Report.paper_metrics(
                row["group"], groups.get(row["group"], []), groups,
                counters, conversations, meta["seconds"], parameters, row,
            ))
        payload = dict(schema="memt-tail-v1", objective="tail", thresholds=None,
                       complete=bool(meta.get("complete")), seconds=meta["seconds"],
                       paper_scenario=Report.paper_scenario(parameters), rows=rows)
        (directory/"summary.json").write_text(Report.json.dumps(payload, indent=2, allow_nan=False)+"\n")
        with (directory/"summary.csv").open("w", newline="", encoding="utf8") as f:
            writer = Report.csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        return rows



    @staticmethod
    def paper_scenario(parameters):
        """Paper W1-W5 metadata recorded in run/plan parameters."""
        return Report.Workload.scenario_metadata(parameters or {})

    @staticmethod
    def paper_metrics(scope, records, groups, counters, conversations, seconds, parameters=None, row=None):
        """Map MemLedger paper metrics onto lab replay records.

        Direct aliases use the same units as the existing report; metrics that
        require a counterfactual isolated run are exposed as explicit ``*_proxy``
        fields rather than silently inventing exact paper numbers.
        """
        row = row or {}
        parameters = parameters or {}
        all_records = groups.get("all", records) if groups else records
        quiet_records = (groups or {}).get("quiet") or [
            r for r in all_records if r.get("group") == "quiet"
        ]
        quiet_hit = (
            Report.hit_totals(quiet_records, counters, conversations)
            if quiet_records else {}
        )
        quiet_ttft = Report._ttft_values(quiet_records)
        quiet_wait = [
            wait for r in quiet_records
            if r.get("op") == "query" and r.get("ok")
            and (wait := Report._queue_wait_ms(r)) is not None
        ]
        gaps = [
            dt for r in records
            if r.get("op") == "query" and r.get("ok")
            for dt in (r.get("gaps_ms") or [])
        ]
        post_queries = [
            r for r in records
            if r.get("op") == "query" and r.get("post_publish")
        ]
        post_ttft = [
            value for r in post_queries
            if r.get("ok")
            and (value := end_to_end_ttft(r)) is not None
        ]
        recovered = [
            r for r in records
            if r.get("op") == "query" and r.get("ok") and r.get("recovered")
            and isinstance(r.get("ttft_ms"), (int, float))
        ]
        resident = [
            r.get("ttft_ms") for r in records
            if r.get("op") == "query" and r.get("ok")
            and r.get("resident_before") is True
            and isinstance(r.get("ttft_ms"), (int, float))
        ]
        baseline = row.get("resident_ttft_p50_ms")
        if baseline is None:
            baseline = Report.percentile(resident, 0.5)
        def phi(rows):
            if baseline is None:
                return None
            per_tenant = {}
            for item in rows:
                tenant = item.get("tenant")
                extra = max(0.0, item["ttft_ms"] - baseline)
                per_tenant.setdefault(tenant, []).append(extra)
            means = [sum(values) / len(values) for values in per_tenant.values() if values]
            return Report.percentile(means, 0.95) if means else None
        scenario = Report.paper_scenario(parameters) or {}
        return {
            "paper_schema": Report.PAPER_METRICS_SCHEMA,
            "paper_scope": scope,
            "paper_scenario": scenario.get("id"),
            "paper_scenario_name": scenario.get("name"),
            "paper_kv_hit_rate": row.get("kv_hit_rate"),
            "paper_kv_reset_evictions": row.get("kv_resets"),
            "paper_quiet_kv_hit_rate": quiet_hit.get("kv_hit_rate"),
            "paper_quiet_token_hit_rate": quiet_hit.get("token_hit_rate"),
            "paper_victim_ttft_p50_ms": Report.percentile(quiet_ttft, 0.5),
            "paper_victim_ttft_p95_ms": Report.percentile(quiet_ttft, 0.95),
            "paper_victim_ttft_p99_ms": Report.percentile(quiet_ttft, 0.99),
            "paper_quiet_wait_p95_ms": Report.percentile(quiet_wait, 0.95),
            "paper_phi_proxy_p95_ms": phi(recovered),
            "paper_quiet_phi_proxy_p95_ms": phi([
                r for r in recovered if r.get("group") == "quiet"
            ]),
            "paper_restore_cost_proxy_s": (
                round(sum(r["ttft_ms"] for r in recovered) / 1000.0, 3)
                if recovered else None
            ),
            "paper_recovery_queries": len(recovered),
            "paper_recovery_ttft_p50_ms": row.get("recovery_ttft_p50_ms"),
            "paper_recovery_ttft_p95_ms": row.get("recovery_ttft_p95_ms"),
            "paper_post_publish_queries": len(post_queries),
            "paper_post_publish_ttft_p50_ms": Report.percentile(post_ttft, 0.5),
            "paper_post_publish_ttft_p95_ms": Report.percentile(post_ttft, 0.95),
            "paper_decode_itl_p99_ms": row.get("itl_p99_ms"),
            "paper_decode_stalls_400ms": row.get("gaps_over_400ms"),
            "paper_decode_stalls_500ms": sum(dt > 500 for dt in gaps),
            "paper_decode_stall_max_ms": round(max(gaps), 3) if gaps else None,
            "paper_qps": row.get("qps"),
            "paper_commit_throughput_tok_s": row.get("commit_tps"),
        }

    @staticmethod
    def summary(directory, slo_ttft_ms=None, slo_gap_ms=None, window_ms=WINDOW_MS):
        meta = Report.json.loads((directory / "run.json").read_text(encoding="utf8"))
        if not meta.get("complete") and not (
                meta.get("seconds", 0) and (directory / "plan.jsonl").exists()
                and (directory / "after.json").exists()):
            raise ValueError("Incomplete run requires a measured end time, plan and snapshot")
        parameters = meta.get("parameters", {})
        profile=parameters.get("slo_profile") or "fixed"
        if profile == "off":
            if any(v is not None for v in (slo_ttft_ms, slo_gap_ms, parameters.get("slo_ttft_ms"), parameters.get("slo_gap_ms"))):
                raise ValueError("Refuse to turn tail measurements into binary SLO scores")
            return Report.tail_summary(directory, meta)
        if slo_ttft_ms is None:
            slo_ttft_ms = parameters.get("slo_ttft_ms") or 120.0
        if slo_gap_ms is None:
            slo_gap_ms = parameters.get("slo_gap_ms") or (120. if profile=="length" else 55.)
        slo_ttft_ms = float(slo_ttft_ms)
        slo_gap_ms = float(slo_gap_ms)
        groups = Report.defaultdict(list)
        for row in Report.read_rows(directory / "events.jsonl"):
            for key in ("all", row["group"], row["tenant"]):
                groups[key].append(row)
        counters, conversations = Report.resource_counters(directory)
        before = Report.json.loads((directory / "before.json").read_text(encoding="utf8"))
        after = Report.json.loads((directory / "after.json").read_text(encoding="utf8"))
        observed_seconds = Report.action_seconds(before, after)
        plan_meta = {}
        if parameters.get("timeline") and (directory / "plan.json").exists():
            plan_meta = Report.json.loads(
                (directory / "plan.json").read_text(encoding="utf8")
            )
        totals = Report.Counter()
        tenants = Report.Counter()
        if plan_meta.get("timeline") and (directory / "plan.jsonl").exists():
            for session in Report.read_rows(directory / "plan.jsonl"):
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
                **Report.summarize(records, meta["seconds"]),
                **Report.slo_metrics(records, meta["seconds"], slo_ttft_ms, slo_gap_ms, planned=totals.get(key), profile=profile),
                **Report.migration_totals(records, counters),
                **Report.hit_totals(records, counters, conversations),
            )
            attaining = row["slo_attaining_queries"]
            migrated = row["migration_group_bytes"]
            row["migration_bytes_per_slo_query"] = (
                round(migrated / attaining, 3) if attaining and migrated is not None else None
            )
            if key == "all":
                row.update(
                    **Report.fairness_metrics(
                        groups, meta["seconds"], slo_ttft_ms, slo_gap_ms, profile
                    ),
                    **Report.interference_metrics(groups, window_ms, meta["seconds"]),
                    action_observed_seconds=observed_seconds,
                    action_seconds_per_slo_query=(
                        round(observed_seconds / attaining, 6)
                        if attaining and observed_seconds is not None
                        else None
                    ),
                )
                if plan_meta.get("timeline"):
                    row.update(
                        **Report.timeline_metrics(groups, meta["seconds"], plan_meta)
                    )
                    row["timeline_slo_rate_all_planned"] = attaining / plan_meta["counts"]["query"]
                    Report.timeline_windows(directory, records, meta["seconds"])
            row.update(Report.paper_metrics(
                key, records, groups, counters, conversations,
                meta["seconds"], parameters, row,
            ))
            rows.append(row)
        if tenants:
            all_row = next(r for r in rows if r["scope"]=="all")
            rates = [r["slo_attainment_rate"] for r in rows
                     if r["scope"] in tenants and tenants[r["scope"]] > 0]
            all_row.update(fairness_tenants=len(tenants),
                           fairness_worst_tenant_slo_rate=min(rates, default=None))
        with (directory / "summary.csv").open("w", newline="", encoding="utf8") as f:
            writer = Report.csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        payload = {
            "schema": "memt-report-v2",
            "objective": ("client-ttft-max-gap-planned-v1" if profile=="fixed" else "client-length-ttft-max-gap-planned-v2"),
            "complete": bool(meta.get("complete")),
            "label": parameters.get("label"),
            "seconds": meta["seconds"],
            "paper_scenario": Report.paper_scenario(parameters),
            "rows": rows,
        }
        (directory / "summary.json").write_text(
            Report.json.dumps(payload, indent=2) + "\n", encoding="utf8"
        )
        return rows



    @staticmethod
    def compare(shared, isolated):
        info = [
            Report.json.loads((p / "run.json").read_text(encoding="utf8"))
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
                for r in Report.read_rows(root / "events.jsonl")
                if r["tenant"] == tenant
                and r["op"] == "query"
                and r.get("ok")
                and (value := end_to_end_ttft(r)) is not None
            }

        left, right = select(shared), select(isolated)
        if not left or left.keys() != right.keys():
            raise ValueError("Cannot pair these runs")
        delta = [left[k] - right[k] for k in left]
        shared_p95 = Report.percentile(list(left.values()), 0.95)
        isolated_p95 = Report.percentile(list(right.values()), 0.95)
        return {
            "tenant": tenant,
            "paired_queries": len(delta),
            "shared_ttft_p50_ms": Report.percentile(list(left.values()), 0.5),
            "shared_ttft_p95_ms": shared_p95,
            "isolated_ttft_p50_ms": Report.percentile(list(right.values()), 0.5),
            "isolated_ttft_p95_ms": isolated_p95,
            "delta_ttft_p50_ms": Report.percentile(delta, 0.5),
            "delta_ttft_p95_ms": Report.percentile(delta, 0.95),
            "delta_ttft_p99_ms": Report.percentile(delta, 0.99),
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

    class PlannerGate:

        @staticmethod
        def _need(ok, reason):
            if not ok:
                raise ValueError("joint planner evidence: " + reason)



        @staticmethod
        def _counter(value, name):
            PlannerGate._need(type(value) is int and value >= 0, "invalid " + name)
            return value



        @staticmethod
        def identity(snapshot, contract, *, baseline_arm=None):
            """Fail before sending workload if a FairGuard-only run would be mislabeled."""
            vdq = snapshot.get("/memt/vdq")
            PlannerGate._need(isinstance(vdq, dict) and vdq.get("enabled") is True, "VDQ unavailable")
            plan = vdq.get("service_plan")
            joint = vdq.get("joint")
            PlannerGate._need(isinstance(plan, dict) and isinstance(joint, dict), "missing service_plan/joint (guard-only or legacy)")
            tail = plan.get("objective") == "tail"
            target = ("off", None, None) if tail else ("fixed", 120, 55)
            if baseline_arm is not None:
                from pipeline import Pipeline
                obs = Pipeline.AbcBaseline()
                target = obs.target_for(baseline_arm)
                obs.verify_policy(baseline_arm, plan)
                PlannerGate._need(vdq.get("policy")=="lru" and vdq.get("decode_width")==8, "benchmark policy or width drift")
            PlannerGate._need(tail or plan.get("objective") == "slack_fit", "unexpected objective")
            PlannerGate._need((plan["slo_profile"], plan["ttft_base_ms"], plan["gap_ms"]) == target, "server contract drift")
            PlannerGate._need((contract["evaluation_profile"], contract["evaluation_base_ms"], contract["evaluation_gap_ms"]) == target
                  and contract.get("mismatch") is False, "evaluation contract mismatch")
            guard = vdq.get("fair_guard")
            PlannerGate._need(joint.get("shared_guard") is True and isinstance(guard, dict) and guard.get("enabled") is True,
                  "shared fair guard not active")
            PlannerGate._need((guard["ttft_ms"], guard["gap_ms"]) == target[1:], "guard SLO mismatch")
            PlannerGate._need(isinstance(vdq.get("policy"),str) and vdq["policy"] and
                  type(vdq.get("decode_width")) is int and vdq["decode_width"] > 0, "missing policy or width")
            counters = plan.get("counters")
            PlannerGate._need(isinstance(counters, dict), "no planner counters")
            return dict(objective=plan["objective"], policy=vdq["policy"], width=vdq["decode_width"],
                        admitted=PlannerGate._counter(vdq.get("admitted"), "admitted"),
                        started=PlannerGate._counter(joint.get("started"), "started"),
                        **{k: PlannerGate._counter(counters.get(k, 0), k) for k in ("searches", "prefill", "commit")})



        @staticmethod
        def participation(before, after, contract, *, baseline_arm=None):
            a, b = (PlannerGate.identity(s, contract, baseline_arm=baseline_arm) for s in (before, after))
            PlannerGate._need(all(a[k] == b[k] for k in ("policy", "width", "objective")), "route drift")
            delta = {k: b[k] - a[k] for k in ("admitted", "started", "searches", "prefill", "commit")}
            PlannerGate._need(min(delta.values()) >= 0 and delta["searches"] > 0 and delta["prefill"] > 0,
                  "counters reset or no planner search/prefill")
            PlannerGate._need(delta["started"] == delta["admitted"] == delta["prefill"] + delta["commit"],
                  "dispatch counters disagree")
            return dict(profile=contract["evaluation_profile"], first_ms=contract["evaluation_base_ms"],
                        gap_ms=contract["evaluation_gap_ms"], objective=b["objective"],
                        policy=b["policy"], width=b["width"], observed_delta=delta)


    class Plots:
        Path = Path
        argparse = argparse
        csv = csv
        json = json
        line_chart = line_chart
        median = median
        re = re
        sys = sys
        FAIRNESS_FIELD = FAIRNESS_FIELD
        GROUPS = GROUPS
        Counter = Counter
        Objective = Objective
        client_ttft = Objective.ttft
        defaultdict = defaultdict
        escape = escape
        good = Objective.good
        math = math
        SRC = SRC

        @staticmethod
        def load_summary(directory):
            path = directory / "summary.json"
            if not path.exists():
                raise ValueError(f"Run report.py first: {path} does not exist")
            return Plots.json.loads(path.read_text(encoding="utf8"))



        @staticmethod
        def all_row(payload):
            return next(row for row in payload["rows"] if row["scope"] == "all")



        @staticmethod
        def config_name(directory, payload):
            # experiment-runs/<configuration>/runN/data is the canonical sweep layout;
            # the outer directory distinguishes identical on/off labels across capacities.
            if directory.name == "data" and Plots.re.fullmatch(
                r"run\d+", directory.parent.name
            ):
                return directory.parent.parent.name
            label = payload.get("label") or directory.name
            return Plots.re.sub(r"-(?:run)?\d+$", "", label)



        @staticmethod
        def plot_run(directory, out=None):
            payload = Plots.load_summary(directory)
            overall = Plots.all_row(payload)
            if (directory / "plan.json").exists() and Plots.json.loads((directory / "plan.json").read_text()).get("timeline"):
                return Plots.timeline_render(directory, out)
            tenants = sorted(
                (row for row in payload["rows"] if row["scope"] not in Plots.GROUPS),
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
            latency = Plots.line_chart(
                [
                    {"name": "p50", "points": points("ttft_with_wait_p50_ms")},
                    {"name": "p95", "points": points("ttft_with_wait_p95_ms")},
                ],
                out / "tenant_latency.svg",
                title=f"{label}: user-observed TTFT by tenant",
                x_label="tenant index (sorted by summary scope)",
                y_label="TTFT + admission wait (ms)",
            )
            attainment = Plots.line_chart(
                [{"name": "SLO attainment", "points": points("slo_attainment_rate")}],
                out / "tenant_slo.svg",
                title=(
                    f"{label}: SLO attainment; "
                    f"window reply={overall[Plots.FAIRNESS_FIELD]}, "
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
                Plots.json.dumps(mapping, indent=2) + "\n", encoding="utf8"
            )
            return [latency, attainment]



        @staticmethod
        def dominated(row, others):
            for other in others:
                if other is row:
                    continue
                no_worse = (
                    other["slo_goodput_qps"] >= row["slo_goodput_qps"]
                    and other[Plots.FAIRNESS_FIELD] >= row[Plots.FAIRNESS_FIELD]
                )
                strictly_better = (
                    other["slo_goodput_qps"] > row["slo_goodput_qps"]
                    or other[Plots.FAIRNESS_FIELD] > row[Plots.FAIRNESS_FIELD]
                )
                if no_worse and strictly_better:
                    return True
            return False



        @staticmethod
        def pareto_rows(directories):
            configs = {}
            targets = set()
            skipped = []
            for directory in directories:
                payload = Plots.load_summary(directory)
                row = Plots.all_row(payload)
                name = Plots.config_name(directory, payload)
                goodput = row.get("slo_goodput_qps")
                fairness = row.get(Plots.FAIRNESS_FIELD)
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
                Plots.FAIRNESS_FIELD,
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
                    row[field] = round(Plots.median(values), 6) if values else None
                rows.append(row)
            for row in rows:
                row["pareto"] = not Plots.dominated(row, rows)
            return rows, next(iter(targets)), skipped



        @staticmethod
        def plot_pareto(directories, out):
            rows, targets, skipped = Plots.pareto_rows(directories)
            out.mkdir(parents=True, exist_ok=True)
            fields = list(rows[0])
            with (out / "pareto.csv").open("w", newline="", encoding="utf8") as handle:
                writer = Plots.csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
            frontier = sorted(
                (row for row in rows if row["pareto"]),
                key=lambda row: row["slo_goodput_qps"],
            )
            series = [
                {
                    "name": row["config"],
                    "points": [(row["slo_goodput_qps"], row[Plots.FAIRNESS_FIELD])],
                }
                for row in rows
            ]
            series.append(
                {
                    "name": "Pareto frontier",
                    "points": [
                        (row["slo_goodput_qps"], row[Plots.FAIRNESS_FIELD])
                        for row in frontier
                    ],
                }
            )
            path = Plots.line_chart(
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
                Plots.json.dumps(metadata, indent=2) + "\n", encoding="utf8"
            )
            return path



        @staticmethod
        def main():
            parser = Plots.argparse.ArgumentParser(description=__doc__)
            commands = parser.add_subparsers(dest="command", required=True)
            run = commands.add_parser("run", help="Plot one or more completed run directories")
            run.add_argument("directories", type=Plots.Path, nargs="+")
            run.add_argument("--out", type=Plots.Path)
            pareto = commands.add_parser("pareto", help="Aggregate configurations and plot Pareto")
            pareto.add_argument("directories", type=Plots.Path, nargs="+")
            pareto.add_argument("--out", type=Plots.Path, required=True)
            args = parser.parse_args()
            if args.command == "run":
                for directory in args.directories:
                    for path in Plots.plot_run(directory, args.out):
                        print(path)
            else:
                print(Plots.plot_pareto(args.directories, args.out))



        def timeline_p95(a):
            return sorted(a)[Plots.math.ceil(.95 * len(a))-1] if a else None

        def timeline_render(directory, out=None, seconds_per_bin=None):
            d = Plots.Path(directory)
            out = Plots.Path(out or d/'plots')
            out.mkdir(exist_ok=True, parents=True)
            meta = Plots.json.loads((d/'run.json').read_text())
            params = meta['parameters']
            target = params.get('slo_ttft_ms',120)
            gap = params.get('slo_gap_ms',55)
            duration = meta['seconds']
            step = seconds_per_bin or (60 if duration >= 600 else 5 if duration >= 60 else 1)
            def rows(name):
                with (d/name).open(encoding='utf8') as f:
                    yield from map(Plots.json.loads, f)
            bins = Plots.defaultdict(Plots.Counter)
            tt, gaps, users = Plots.defaultdict(list), Plots.defaultdict(list), Plots.defaultdict(set)
            demand, met = Plots.defaultdict(Plots.Counter), Plots.defaultdict(Plots.Counter)
            def idx(ms):
                return int(ms // (1000 * step))
            for p in rows('plan.jsonl'):
                bins[idx(p['arrival_ms'])]['sessions_due'] += 1
                for e in p['events']:
                    if e['op'] == 'query':
                        demand[idx(e['at_ms'])][p['tenant']] += 1
                        bins[idx(e['at_ms'])]['offered'] += 1
            for r in rows('events.jsonl'):
                if 'start_ms' not in r:
                    continue
                end = idx(r['start_ms']+r['duration_ms'])
                if r.get('session_last') and r['ok']:
                    bins[end]['sessions_done'] += 1
                if not r['ok']:
                    bins[end]['failed_ops'] += 1
                    continue
                if r['op'] != 'query':
                    bins[end]['commits'] += 1
                    continue
                start = idx(r['start_ms'])
                t = Plots.client_ttft(r)
                g = r['gaps_ms']
                tt[start].append(t)
                gaps[start].extend(g)
                users[end].add(r['tenant'])
                bins[end]['answers'] += 1
                if r.get('revisit_ms'):
                    bins[end]['returns'] += 1
                if Plots.good(r,target,gap,params.get("slo_profile","fixed")):
                    bins[end]['good'] += 1
                    met[idx(r['at_ms'])][r['tenant']] += 1
            data = []
            for i in range(max(Plots.math.ceil(duration/step),max(bins,default=0)+1)):
                a = bins[i]
                seconds = min(step,duration-i*step)
                rates = [100*met[i][k]/v for k,v in demand[i].items()]
                data.append(dict(time_s=i*step,window_s=max(0,seconds),
                    **{k:a[k] for k in 'sessions_due sessions_done offered answers good commits returns failed_ops'.split()},
                    tenants=len(users[i]),qps=a['answers']/seconds if seconds>0 else None,
                    goodput=a['good']/seconds if seconds>0 else None,
                    ttft95=Plots.timeline_p95(tt[i]),tbt95=Plots.timeline_p95(gaps[i]),
                    worst_pct=min(rates,default=None),
                    slo_pct=100*sum(met[i].values())/a['offered'] if a['offered'] else None))
            path=out/'time.csv'
            with path.open('w',newline='',encoding='utf8') as f:
                w=Plots.csv.DictWriter(f,fieldnames=list(data[0]))
                w.writeheader()
                w.writerows(data)
            groups=[('服务吞吐 · 请求/秒', [('qps','完成'),('goodput','双达标')]),
                    ('会话 · 每窗口数量',[('sessions_due','计划到达'),('sessions_done','完成'),('returns','复访成功')]),
                    ('用户体验 · P95 (ms)',[('ttft95','首词元'),('tbt95','可见词元间隔')]),
                    ('到达队列 · 双达标率 (%)',[('slo_pct','全部'),('worst_pct','最差租户')]),
                    ('服务覆盖 · 每窗口数量',[('tenants','收到回答的租户'),('commits','提交'),('failed_ops','失败操作')])]
            title=Plots.escape(str(params.get('label') or d.name))
            svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="1230" viewBox="0 0 1080 1230">',
                 '<rect width="100%" height="100%" fill="white"/><g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif" fill="#18324a" font-size="14">',
                 f'<text x="38" y="38" font-size="22" font-weight="bold">{title}   /   多租户服务时间线</text>',
                 f'<text x="38" y="66">每 {step} 秒一个窗口 · 横轴为回放经过时间 · 无样本的分位数和达标率留空</text>']
            scale=60 if duration>=600 else 1
            xmax=max(step,(len(data)-1)*step)
            for j,(name,series) in enumerate(groups):
                top=122+j*219
                high=100 if j==3 else max([1]+[r[k] or 0 for r in data for k,_ in series])
                svg.append(f'<text x="38" y="{top-18}" font-size="17" font-weight="bold">{name}</text>')
                for n in range(5):
                    y=top+132-33*n
                    svg.append(f'<path d="M94 {y}H1030" stroke="#dbe4ed"/><text x="84" y="{y+5}" text-anchor="end">{high*n/4:.3g}</text>')
                for n in range(7):
                    x=94+n*156
                    svg.append(f'<text x="{x}" y="{top+153}" text-anchor="middle">{xmax*n/6/scale:.2f}</text>')
                unit="分钟" if scale==60 else "秒"
                svg.append(f'<text x="560" y="{top+173}" text-anchor="middle">回放时间（{unit}）</text>')
                for z,(k,label) in enumerate(series):
                    color=['#1264a3','#008568','#c05c12'][z]
                    svg.append(f'<text x="{530+z*175}" y="{top-18}" fill="{color}">● {label}</text>')
                    prev=None
                    for r in data:
                        v=r[k]
                        if v is None:
                            prev=None
                            continue
                        x=94+936*r['time_s']/xmax
                        y=top+132-132*v/high
                        if prev:
                            svg.append(f'<path d="M{prev}L{x} {y}" stroke="{color}" stroke-width="2" fill="none"/>')
                        svg.append(f'<circle cx="{x}" cy="{y}" r="3" fill="{color}"><title>{label} {r["time_s"]}s · {v:.3f}</title></circle>')
                        prev=f'{x} {y}'
            svg.append('</g></svg>')
            image=out/'timeline.svg'
            image.write_text('\n'.join(svg),encoding='utf8')
            return [image,path]


    class TailEvaluation:
        Path = Path
        SimpleNamespace = SimpleNamespace
        Versions = Versions
        Workload = Workload
        hashlib = hashlib
        is_timeline = is_timeline
        isclose = isclose
        isfinite = isfinite
        json = json
        load_plan = load_plan
        planned_timeline = planned_timeline
        read_rows = read_rows

        @staticmethod
        def need(ok, reason):
            if not ok:
                raise ValueError(reason)



        @staticmethod
        def read(path):
            return TailEvaluation.json.loads(path.read_bytes())



        @staticmethod
        def data_check(trace, run, meta, events, *, manifest=None, check_sources=True):
            """Match sealed workload identity, source conversations and actual turn content."""
            manifest = manifest or TailEvaluation.Versions.load_trace(trace,"corpus.jsonl")
            plan, sessions = TailEvaluation.load_plan(run, manifest)
            TailEvaluation.need(TailEvaluation.is_timeline(plan) and not plan["counts"].get("burst"), "expected a query/commit timeline")
            TailEvaluation.need(meta["plan"]["sha256"]==plan["plan_sha256"] and
                 meta["hashes"]["corpus.jsonl"]==manifest["hashes"]["corpus.jsonl"] and
                 plan["trace"]["tokenizer"]==manifest["tokenizer"]==meta["tokenizer"], "trace or tokenizer drift")
            hashes=meta["configuration"]["hashes"]
            for file,key in ((run/"plan.json","plan_manifest_sha256"),(run/"plan.jsonl","plan_jsonl_sha256"),
                             (trace/"manifest.json","trace_manifest_sha256")):
                TailEvaluation.need(TailEvaluation.Versions.sha256_file(file)==hashes[key],"changed "+file.name)
            if check_sources:
                # The online path has already loaded exactly these conversations for replay.
                TailEvaluation.planned_timeline(TailEvaluation.SimpleNamespace(trace=trace,plan=run),manifest)
            TailEvaluation.need(len({str(s["source"]) for s in sessions})==len(sessions),"duplicate source")
            return dict(status="verified",counts=plan["counts"],plan_sha256=plan["plan_sha256"],
                        corpus_sha256=manifest["hashes"]["corpus.jsonl"],io_sha256=TailEvaluation.event_digest(run,events))



        @staticmethod
        def modules(before,after,contract,counts,recorded):
            """Require observed deltas. Do not infer successful releases or alternatives from counts."""
            ledger=TailEvaluation.participation(before,after,contract)
            TailEvaluation.need(ledger["objective"]=="tail" and ledger["profile"]=="off","not the main tail model")
            if recorded is not None:
                TailEvaluation.need(ledger==recorded,"planner receipt drift")
            delta=ledger["observed_delta"]
            TailEvaluation.need(delta["prefill"]==counts["query"] and delta["commit"]==counts.get("commit",0),
                 "dispatch does not cover the planned operations")
            va,vb=(s["/memt/vdq"] for s in (before,after))
            pa,pb=va["service_plan"],vb["service_plan"]
            def switches(plan):
                policy=plan.get("runtime_policy")
                if policy is None:
                    return None
                return {k:v for k,v in policy.items() if k!="retirements"}
            TailEvaluation.need(switches(pa)==switches(pb),"runtime switches changed")
            def diff(k):
                value=pb["counters"].get(k,0)-pa["counters"].get(k,0)
                TailEvaluation.need(type(value) is int and value>=0,"invalid planner delta "+k)
                return value
            scans=diff("tail_comparisons")
            pairs=sum(diff(k) for k in ("advance_stream","extend_first","decode_first"))
            TailEvaluation.need(scans>0 and scans==diff("pack")+pairs,"unaccounted tail orders")
            calibrated="heads_priced_for_order" in pb["counters"]
            visible=diff("visible_heads") if calibrated else None
            if calibrated:
                TailEvaluation.need(visible>=scans==diff("heads_priced_for_order") and
                     diff("actions_evaluated")==scans+pairs,"tail head/order accounting mismatch")
            def capacity(v):
                resources=(v.get("tiers") or {}).get("resources") or {}
                return {k:(resources.get(k) or {}).get("capacity_slots") for k in ("gpu","dram")}
            TailEvaluation.need(capacity(va)==capacity(vb),"physical capacity changed")
            return dict(objective="tail",thresholds=None,
                resources=dict(policy=ledger["policy"],capacity_slots=capacity(vb),
                               before_selection_feasibility="unknown"),
                lifecycle=dict(commit_starts=delta["commit"],publish_confirmation="unknown",release="unknown"),
                scheduling=dict(status="verified",width=ledger["width"],ledger=ledger,scans=scans,
                                visible_heads=visible,priced_heads=scans,paired_orders=pairs,
                                scored_orders=scans+pairs,counter_version="separate" if calibrated else "legacy",
                                legacy_actions_reported=None if calibrated else diff("actions_evaluated"),
                                strict_opportunity_rate=None),
                execution=dict(runtime=switches(pb),first_span_accuracy=None,
                               time_model="retained",calibrated_order_advantage=None))



        @staticmethod
        def evaluate_run(trace,run,*,manifest=None,check_sources=True):
            """Three inseparable sections for the main workflow; no acceptance by directory name."""
            trace,run=TailEvaluation.Path(trace),TailEvaluation.Path(run)
            meta=TailEvaluation.read(run/"run.json")
            TailEvaluation.need(meta["complete"] and not meta["failures"] and TailEvaluation.isfinite(meta["seconds"]) and meta["seconds"]>0,
                 "incomplete measured run")
            events=list(TailEvaluation.read_rows(run/"events.jsonl"))
            data=TailEvaluation.data_check(trace,run,meta,events,manifest=manifest,check_sources=check_sources)
            counts=data["counts"]
            model=TailEvaluation.modules(TailEvaluation.read(run/"before.json"),TailEvaluation.read(run/"after.json"),meta["slo_contract"],counts,
                          meta.get("planner_evidence"))
            stats=TailEvaluation.latency_distribution(events,meta["seconds"],planned=counts["query"])
            TailEvaluation.need(stats["valid_queries"]==stats["planned_queries"]==stats["observed_queries"]
                 and stats["committed"]==counts.get("commit",0) and not stats["failures"],
                 "incomplete user outcomes")
            groups={}
            for row in events:
                start,end=row["start_ms"],row["end_ms"]
                TailEvaluation.need(TailEvaluation.isfinite(start) and TailEvaluation.isfinite(end) and end>=start, "invalid request clock")
                if row["op"]=="query":
                    first=row["first_token_ms"]
                    TailEvaluation.need(start<=first<=end+1e-3 and
                         TailEvaluation.isclose(first-row["at_ms"],row["planned_ttft_ms"],abs_tol=1e-3),
                         "inconsistent user endpoints")
                groups.setdefault(row["tenant"],[]).append(row)
            tenants={k:TailEvaluation.latency_distribution(v,meta["seconds"],planned=sum(r["op"]=="query" for r in v))
                     for k,v in groups.items()}
            TailEvaluation.need(len(tenants)==counts["tenants"] and sum(t["valid_queries"] for t in tenants.values())
                 ==counts["query"],"tenant census mismatch")
            worst=max(t["ttft_p99_ms"] for t in tenants.values() if t["valid_queries"])
            names=("valid_queries","committed","valid_queries_per_s","ttft_p99_ms","arrival_ttft_p99_ms",
                   "maxgap_p99_ms","completion_p99_ms","commit_p99_ms","ttft_worst_1pct_mean_ms")
            retries = TailEvaluation.query_retry_breakdown(events)
            if retries is not None:
                model["execution"]["query_retry_timing"] = retries
            return dict(data=data,model=model,evaluation=dict(
                observed={k:stats[k] for k in names},worst_tenant_ttft_p99_ms=worst,
                tenants={k:{x:t[x] for x in names[:7]} for k,t in tenants.items()},
                user_benefit_rate=None,paired_effect="not_established"))



        @staticmethod
        def evaluate(trace, run, against=None):
            result=TailEvaluation.evaluate_run(trace,run)
            if against is not None:
                reference=TailEvaluation.evaluate_run(trace,against)
                TailEvaluation.need(reference["data"]==result["data"],"different plan or input/output")
                TailEvaluation.need(TailEvaluation.Path(against).resolve()!=TailEvaluation.Path(run).resolve(),"duplicate measurement")
                result["evaluation"]["paired_queries"]=TailEvaluation.paired_queries(TailEvaluation.Path(against),TailEvaluation.Path(run))
                result["evaluation"]["paired_effect"]="descriptive_only"
            return result



        @staticmethod
        def event_digest(plan,events):
            """Prove exact plan coverage and compare inputs/outputs independent of completion order."""
            with (plan/"plan.jsonl").open() as fp:
                planned = [(s,e) for s in map(TailEvaluation.json.loads,fp) for e in s["events"]]
            by_id = {(s["session_key"],e["turn"],e["op"]):(s,e) for s,e in planned}
            TailEvaluation.need(len(by_id)==len(planned)==len(events),"plan cardinality")
            observed={}
            for row in events:
                key=(row["session_key"],row["turn"],row["op"])
                TailEvaluation.need(key in by_id and key not in observed and row.get("ok"),"duplicate, missing or failed operation")
                s,e=by_id[key]
                TailEvaluation.need(all(row[k]==s[k] for k in ("source","tenant","weight","arrival_ms"))
                     and all(row[k]==e[k] for k in ("at_ms","tokens")),"event changed")
                fields=("prompt_sha256","output_sha256") if row["op"]=="query" else ("payload_sha256",)
                digest=[row[k] for k in fields]
                TailEvaluation.need(all(isinstance(x,str) and len(x)==64 and all(c in "0123456789abcdef" for c in x) for x in digest),"missing input/output digest")
                observed[key]=digest
            return TailEvaluation.hashlib.sha256(TailEvaluation.json.dumps(sorted(observed.items())).encode()).hexdigest()



        @staticmethod
        def query_retry_breakdown(events):
            """Partition start-to-first-token time. Missing legacy timers are unknown."""
            from math import ceil
            from workload import Objective
            ttft = Objective.ttft
            fields = ("admission_429_ms", "admission_backoff_ms", "admission_other_ms")
            queries = [r for r in events if r.get("op") == "query" and r.get("ok")]
            observed = [r for r in queries if any(k in r for k in (*fields, "admission_retries"))]
            if not observed:
                return None
            TailEvaluation.need(len(observed) == len(queries), "incomplete retry timing coverage")
            def duration(row, key):
                value = row.get(key)
                TailEvaluation.need(type(value) in (int, float) and TailEvaluation.isfinite(value) and value >= 0,
                     "missing or invalid retry timer " + key)
                return value
            for r in observed:
                n = r.get("admission_retries")
                TailEvaluation.need(type(n) is int and n >= 0, "invalid 429 count")
                failed, slept, other = (duration(r, k) for k in fields)
                TailEvaluation.need(n > 0 or failed == slept == 0, "retry time without a refusal")
                TailEvaluation.need(abs(failed + slept + other - duration(r, "admission_wait_ms")) <= 0.000502,
                     "retry timing does not close")
                pre = duration(r, "query_call_ms") - duration(r, "start_ms")
                TailEvaluation.need(pre >= 0 and abs(pre + failed + slept + other + duration(r, "ttft_ms")
                     - ttft(r)) <= 0.000502, "first token timing does not close")
            observed.sort(key=lambda r: (-ttft(r), r["session_key"], r["turn"]))
            def group(rows):
                total = sum(ttft(r) for r in rows)
                parts = {k:sum(r[k] for r in rows) for k in fields}
                parts["pre_call_ms"] = sum(r["query_call_ms"] - r["start_ms"] for r in rows)
                parts["successful_attempt_ms"] = sum(r["ttft_ms"] for r in rows)
                return dict(queries=len(rows), retried_queries=sum(r["admission_retries"] > 0 for r in rows),
                            responses_429=sum(r["admission_retries"] for r in rows),
                            total_ttft_ms=total, parts_ms=parts,
                            shares={k:v/total if total else None for k,v in parts.items()})
            return dict(all_queries=group(observed), worst_one_percent=group(observed[:ceil(len(observed)/100)]))



        @staticmethod
        def query_latency_attribution(events, *, slow_ms=500.0):
            """Attribute every query's start-to-first-token wait without inventing stages.

            ``ttft`` is ``first_token_ms - start_ms`` and equals client pre-call work
            (lease/status), HTTP 429 admission wait, and the in-attempt service TTFT.
            A query that only becomes slow because it retries admission is reported as
            client admission wait. A service that queues capacity itself reports the
            wait on response headers, so ``service_ttft`` is further split into the
            disjoint server-side wait partition (queue, restore, retry attempts,
            other) and model time instead of being reported as model latency.
            """
            from workload import Objective
            ttft = Objective.ttft

            queries = [r for r in events if r.get("op") == "query" and r.get("ok")]
            names = ("ttft_ms", "pre_call_ms", "admission_wait_ms", "service_ttft_ms")
            totals = dict.fromkeys(names, 0.0)
            server_names = (
                "server_admission_wait_ms",
                "server_queue_wait_ms",
                "server_restore_wait_ms",
                "server_capacity_attempt_ms",
                "server_other_wait_ms",
                "model_ttft_ms",
            )
            server_totals = dict.fromkeys(server_names, 0.0)

            def split(row):
                total = ttft(row)
                pre = float(row.get("query_call_ms", row["start_ms"])) - row["start_ms"]
                wait = float(row.get("admission_wait_ms") or 0.0)
                service = float(row.get("ttft_ms") or 0.0)
                TailEvaluation.need(abs(pre + wait + service - total) < 0.02, "unattributed query ttft")
                return total, pre, wait, service

            def server_split(row, service):
                raw = row.get("server_admission_wait_ms")
                if type(raw) not in (int, float) or not TailEvaluation.isfinite(raw) or raw < 0:
                    return None
                server_total = float(raw)
                TailEvaluation.need(server_total <= service + 0.05, "server wait exceeds service ttft")
                queue = float(row.get("server_queue_wait_ms") or 0.0)
                restore = float(row.get("server_restore_wait_ms") or 0.0)
                attempt = float(row.get("server_capacity_attempt_ms") or 0.0)
                TailEvaluation.need(min(queue, restore, attempt) >= 0, "negative server wait")
                if row.get("server_other_wait_ms") is None:
                    other = max(0.0, server_total - queue - restore - attempt)
                else:
                    other = float(row["server_other_wait_ms"])
                    TailEvaluation.need(other >= 0, "negative server wait")
                    TailEvaluation.need(
                        abs(queue + restore + attempt + other - server_total) <= 0.05,
                        "server wait partition does not close",
                    )
                model = max(0.0, service - server_total)
                return server_total, queue, restore, attempt, other, model

            slow = []
            with_server = 0
            partition_ok = True
            for row in queries:
                total, pre, wait, service = split(row)
                for name, value in zip(names, (total, pre, wait, service)):
                    totals[name] += value
                server = server_split(row, service)
                if server is not None:
                    with_server += 1
                    for name, value in zip(server_names, server):
                        server_totals[name] += value
                if total > slow_ms:
                    item = dict(
                        tenant=row.get("tenant"), session_key=row.get("session_key"),
                        turn=row.get("turn"), total_ms=round(total, 3),
                        pre_call_ms=round(pre, 3), admission_wait_ms=round(wait, 3),
                        service_ttft_ms=round(service, 3),
                        resident_before=row.get("resident_before"),
                        recovered=row.get("recovered"),
                        prefix_tokens=row.get("prefix_tokens"),
                    )
                    if server is not None:
                        item.update(
                            server_admission_wait_ms=round(server[0], 3),
                            server_queue_wait_ms=round(server[1], 3),
                            server_restore_wait_ms=round(server[2], 3),
                            server_capacity_attempt_ms=round(server[3], 3),
                            server_other_wait_ms=round(server[4], 3),
                            model_ttft_ms=round(server[5], 3),
                        )
                    elif with_server:
                        partition_ok = False
                    slow.append(item)
            slow.sort(key=lambda x: -x["total_ms"])

            def shares(parts, keys=("pre_call_ms", "admission_wait_ms", "service_ttft_ms")):
                total = parts["ttft_ms"]
                return {
                    name: round(parts[name] / total, 4) if total > 0 else None
                    for name in keys
                }

            slow_parts = dict.fromkeys(names, 0.0)
            for item in slow:
                slow_parts["ttft_ms"] += item["total_ms"]
                slow_parts["pre_call_ms"] += item["pre_call_ms"]
                slow_parts["admission_wait_ms"] += item["admission_wait_ms"]
                slow_parts["service_ttft_ms"] += item["service_ttft_ms"]
            result = dict(
                queries=len(queries),
                parts_ms={name: round(value, 3) for name, value in totals.items()},
                shares=shares(totals),
                slow_threshold_ms=slow_ms,
                slow_queries=len(slow),
                slow_parts_ms={name: round(value, 3) for name, value in slow_parts.items()},
                slow_shares=shares(slow_parts),
                slowest=slow[:5],
            )
            complete = bool(queries) and with_server == len(queries) and partition_ok
            if with_server:
                result["server_partition"] = {
                    "complete": complete,
                    "observed_queries": with_server,
                    "queries": len(queries),
                }
            if complete:
                result["parts_ms"].update(
                    {name: round(value, 3) for name, value in server_totals.items()}
                )
                result["shares"].update(
                    {
                        name: round(server_totals[name] / totals["ttft_ms"], 4)
                        if totals["ttft_ms"] > 0 else None
                        for name in server_names
                    }
                )
                disjoint = (
                    ("pre_call_ms", totals["pre_call_ms"]),
                    ("client_admission_wait_ms", totals["admission_wait_ms"]),
                    ("server_queue_wait_ms", server_totals["server_queue_wait_ms"]),
                    ("server_restore_wait_ms", server_totals["server_restore_wait_ms"]),
                    ("server_capacity_attempt_ms", server_totals["server_capacity_attempt_ms"]),
                    ("server_other_wait_ms", server_totals["server_other_wait_ms"]),
                    ("model_ttft_ms", server_totals["model_ttft_ms"]),
                )
                closed = sum(value for _, value in disjoint)
                TailEvaluation.need(abs(closed - totals["ttft_ms"]) <= max(0.05, 0.0005 * len(queries)),
                     "server wait partition does not close against ttft")
                result["partition_ms"] = {
                    name: round(value, 3) for name, value in disjoint
                }
                result["partition_shares"] = {
                    name: round(value / totals["ttft_ms"], 4)
                    if totals["ttft_ms"] > 0 else None
                    for name, value in disjoint
                }
                slow_server = {name: 0.0 for name in server_names}
                for item in slow:
                    for name in server_names:
                        slow_server[name] += item[name]
                slow_disjoint = {
                    "pre_call_ms": slow_parts["pre_call_ms"],
                    "client_admission_wait_ms": slow_parts["admission_wait_ms"],
                    "server_queue_wait_ms": slow_server["server_queue_wait_ms"],
                    "server_restore_wait_ms": slow_server["server_restore_wait_ms"],
                    "server_capacity_attempt_ms": slow_server["server_capacity_attempt_ms"],
                    "server_other_wait_ms": slow_server["server_other_wait_ms"],
                    "model_ttft_ms": slow_server["model_ttft_ms"],
                }
                result["slow_server_parts_ms"] = {
                    name: round(value, 3) for name, value in slow_server.items()
                }
                result["slow_partition_ms"] = {
                    name: round(value, 3) for name, value in slow_disjoint.items()
                }
                result["slow_partition_shares"] = {
                    name: round(value / slow_parts["ttft_ms"], 4)
                    if slow_parts["ttft_ms"] > 0 else None
                    for name, value in slow_disjoint.items()
                }
            return result



        @staticmethod
        def paired_queries(left,right):
            """Compare the same planned turns. Negative latency deltas favor the right run."""
            import math
            from statistics import median
            from workload import Objective
            ttft = Objective.ttft
            from report import Report
            percentile = Report.percentile
            def queries(folder):
                with (folder/"events.jsonl").open() as fp:
                    rows=[TailEvaluation.json.loads(line) for line in fp if line.strip()]
                lookup={(r["session_key"],r["turn"],r["op"]):r for r in rows if r["op"]=="query"}
                return TailEvaluation.event_digest(folder,rows),lookup
            TailEvaluation.need(TailEvaluation.Versions.sha256_file(left/"plan.jsonl")==TailEvaluation.Versions.sha256_file(right/"plan.jsonl"),"unequal paired plans")
            ha,a=queries(left)
            hb,b=queries(right)
            TailEvaluation.need(ha==hb and a.keys()==b.keys() and len(a)>0,"unequal paired query populations")
            metrics={"service_ttft":ttft,
                "arrival_ttft":lambda r:r["first_token_ms"]-r["at_ms"],
                "before_start":lambda r:r["start_ms"]-r["at_ms"],
                "maxgap":lambda r:max(r["gaps_ms"],default=0.),
                "completion":lambda r:r["end_ms"]-r["at_ms"]}
            def tenant_p99(rows,f):
                groups={}
                for r in rows.values():
                    groups.setdefault(r["tenant"],[]).append(f(r))
                return {k:percentile(v,.99) for k,v in groups.items()}
            result={}
            for name,f in metrics.items():
                deltas=[f(b[k])-f(a[k]) for k in a]
                TailEvaluation.need(all(math.isfinite(x) for x in deltas),"invalid endpoint "+name)
                ta,tb=tenant_p99(a,f),tenant_p99(b,f)
                TailEvaluation.need(ta.keys()==tb.keys(),"mismatched tenants")
                n=math.ceil(len(a)/100)
                def worst(rows):
                    # Stable tie-break by logical key, independent of completion order.
                    return set(sorted(rows,key=lambda k:(-f(rows[k]),k))[:n])
                result[name]=dict(faster=sum(d<0 for d in deltas),slower=sum(d>0 for d in deltas),
                    same=sum(d==0 for d in deltas),median_delta_ms=round(median(deltas),3),
                    worst_set_size=n,worst_set_overlap=len(worst(a)&worst(b)),
                    slower_tenants=sum(tb[t]>ta[t] for t in ta),tenant_count=len(ta),
                    p99_ms=[percentile([f(r) for r in w.values()],.99) for w in (a,b)])
            return result



from workload import Objective

end_to_end_ttft = Objective.ttft

halves = Objective.halves






Plots = Report.Plots
PlannerGate = Report.PlannerGate
TailEvaluation = Report.TailEvaluation
Report.TailEvaluation.PlannerGate = Report.PlannerGate
Report.TailEvaluation.Report = Report
Report.TailEvaluation.latency_distribution = Report.latency_distribution
Report.TailEvaluation.participation = Report.PlannerGate.participation
latency_distribution = Report.latency_distribution
participation = Report.PlannerGate.participation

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

        Report.compare(args.directory, args.isolated)

        if args.isolated

        else Report.summary(

            args.directory, args.slo_ttft_ms, args.slo_gap_ms, args.fair_window_ms

        )

    )

    print(json.dumps(result, indent=2))
