"""Turn events into the handful of numbers a policy comparison needs.

Percentiles use the nearest-rank definition, which is what the serving stack's
Prometheus histogram reports; mixing definitions between the simulator and the
live benchmark would make the two curves look different for no reason.
"""

from __future__ import annotations


def percentile(values, fraction):
    if not values:
        return 0.0
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, -(-int(fraction * len(ordered)) - 1)))
    return ordered[index]


def mean(values):
    return sum(values) / len(values) if values else 0.0


def summarize(result):
    queries = result.queries()
    latencies = [event.ttft_ms for event in queries]
    recoveries = [event.recovery_ms for event in queries]
    publishes = [event.publish_ms for event in queries]
    hits = sum(event.source == "kv" for event in queries)
    service_total = sum(event.service_ms for event in result.events)
    makespan = result.makespan_ms or 1.0
    prompt_tokens = sum(event.tokens for event in queries)
    cached_tokens = sum(event.cached_tokens for event in queries)
    return {
        "policy": result.policy,
        "gpu_slots": result.config.gpu_slots,
        "queries": len(queries),
        "commits": len(result.events) - len(queries),
        "ttft_p50_ms": percentile(latencies, 0.5),
        "ttft_p95_ms": percentile(latencies, 0.95),
        "ttft_p99_ms": percentile(latencies, 0.99),
        "ttft_mean_ms": mean(latencies),
        "wait_p50_ms": percentile(
            [event.start_ms - event.at_ms for event in queries], 0.5
        ),
        "wait_p95_ms": percentile(
            [event.start_ms - event.at_ms for event in queries], 0.95
        ),
        "recovery_mean_ms": mean(recoveries),
        "recovery_total_ms": sum(recoveries),
        "publish_mean_ms": mean(publishes),
        "publish_total_ms": sum(publishes),
        "evictions": result.evictions,
        "migrations": result.migrations,
        "prefills": result.prefills,
        "kv_evictions": result.kv_evictions,
        # Two rates, two questions: how often a lookup found state, and how much
        # of the prompt was served from it. The live ledger reports both under
        # the same names, so a simulated and a measured run are comparable.
        "kv_hit_rate": hits / len(queries) if queries else 0.0,
        "token_hit_rate": cached_tokens / prompt_tokens if prompt_tokens else 0.0,
        "cached_token_fraction": (
            cached_tokens / prompt_tokens if prompt_tokens else 0.0
        ),
        "gpu_busy": service_total / makespan if makespan else 0.0,
        "makespan_s": makespan / 1000.0,
        "d2h_ms": result.d2h_ms,
    }


def per_tenant(result):
    grouped = {}
    for event in result.events:
        entry = grouped.setdefault(
            event.tenant,
            {
                "tenant": event.tenant,
                "group": event.group,
                "queries": 0,
                "commits": 0,
                "latencies": [],
                "recovery": [],
                "prefills": 0,
                "migrations": 0,
            },
        )
        if event.op == "query":
            entry["queries"] += 1
            entry["latencies"].append(event.ttft_ms)
            entry["recovery"].append(event.recovery_ms)
            entry["prefills"] += int(event.source == "prefill")
            entry["migrations"] += int(event.recovery_ms > 0 and event.source == "kv")
        else:
            entry["commits"] += 1
    rows = []
    for entry in sorted(grouped.values(), key=lambda item: item["tenant"]):
        rows.append(
            {
                "tenant": entry["tenant"],
                "group": entry["group"],
                "queries": entry["queries"],
                "commits": entry["commits"],
                "ttft_p50_ms": percentile(entry["latencies"], 0.5),
                "ttft_p99_ms": percentile(entry["latencies"], 0.99),
                "recovery_mean_ms": mean(entry["recovery"]),
                "recovery_total_ms": sum(entry["recovery"]),
                "prefills": entry["prefills"],
            }
        )
    return rows


HEADER = (
    f"{'slots':>5}{'policy':>12}{'ttft p50':>10}{'ttft p99':>10}{'recov/req':>11}"
    f"{'pub/req':>9}{'evict':>8}{'migr':>7}{'prefill':>9}{'kv hit':>8}{'busy':>7}"
)


def row(summary):
    return (
        f"{summary['gpu_slots']:>5}{summary['policy']:>12}"
        f"{summary['ttft_p50_ms']:>10.1f}{summary['ttft_p99_ms']:>10.1f}"
        f"{summary['recovery_mean_ms']:>11.1f}{summary['publish_mean_ms']:>9.1f}"
        f"{summary['evictions']:>8}"
        f"{summary['migrations']:>7}{summary['prefills']:>9}"
        f"{summary['kv_hit_rate']:>8.1%}{summary['gpu_busy']:>7.1%}"
    )


def tenant_table(rows):
    lines = [
        f"  {'tenant':<12}{'group':<10}{'queries':>8}{'p50':>9}{'p99':>9}"
        f"{'recov/req':>11}{'prefills':>9}"
    ]
    for item in rows:
        lines.append(
            f"  {item['tenant']:<12}{item['group']:<10}{item['queries']:>8}"
            f"{item['ttft_p50_ms']:>9.1f}{item['ttft_p99_ms']:>9.1f}"
            f"{item['recovery_mean_ms']:>11.1f}{item['prefills']:>9}"
        )
    return "\n".join(lines)
