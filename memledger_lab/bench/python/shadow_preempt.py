"""Urgent-submit latency while a low-priority shadow warm-up holds the token.

The episode matrix is the one from shadow_matrix.sh (24 episodes spread over the
client publish windows 0/400/1200, 8k prefix, seed 1211), with one addition: in
every N-th episode a second tenant's commit arrives *inside* the warm-up. That
is the §5.2 inversion - the urgent commit's admission token is stuck behind a
speculative prefill - and the measured number is its latency.

Run once per server configuration (shadow off, unchunked warm, chunked warm).
An unchunked warm-up blocks the urgent commit for the rest of its prefill; a
chunk-bounded one blocks it for at most one chunk.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from uuid import uuid4

from client import Engine, Session, check_result, ms, open_sessions
from shadow_utils import (
    tokenizer_for, ids_for, windows, percentile, 
    audit_payload, shadow_details, audit_totals, commit_segment
)


async def episode(engine, args, index, window_ms):
    """One tenant warms in its publish window; every N-th one is interrupted."""
    # Window 0 publishes immediately, so there is no interval an urgent submit
    # could land in; it stays a pure shadow-off/on publish measurement.
    # Collision is keyed on the round, not the episode index: keying it on the
    # index would pin every collision to the same window.
    rounds_per_collision = args.collide_every
    collides = (
        rounds_per_collision > 0
        and (index // len(args.window_list)) % rounds_per_collision == 0
        and window_ms > 0
    )
    warm_history = ids_for(args.tokenizer, args.seed + index, args.history_words, args.history_tokens)
    urgent_history = ids_for(
        args.tokenizer, args.seed + 500 + index, args.history_words, args.history_tokens
    )
    warm_fact = ids_for(args.tokenizer, args.seed + 10_000 + index, 60, args.fact_tokens)
    urgent_fact = ids_for(args.tokenizer, args.seed + 20_000 + index, 60, args.fact_tokens)

    warm = Session(engine, f"preempt-warm-{index}", args.retain)
    urgent = Session(engine, f"preempt-urgent-{index}", args.retain)
    record = {
        "episode": index,
        "window_ms": window_ms,
        "collided": collides,
        "warm_session": warm.id,
        "c_warm_commit_ms": None,
        "c_urgent_begin_ms": None,
        "c_urgent_commit_ms": None,
        "c_urgent_total_ms": None,
        "c_urgent_publish_ms": None,
        "c_warm_publish_ms": None,
        "warm_ready_after_urgent": False,
        "warm_ms": None,
        "preempted_delta": None,
        "decisions_delta": {},
        "shadow_warmed_tokens": 0,
        "urgent_itls": [],
        "ok": False,
    }
    try:
        async with open_sessions([warm, urgent]), warm.lease(), urgent.lease():
            await urgent.commit([urgent_history])
            await urgent.query(urgent_history, 1)
            await warm.commit([warm_history])
            await warm.query(warm_history, 1)

            # A collided episode opens the urgent transaction only when the
            # request really arrives. Opening it early would move its admission
            # wait outside the measured interval and hide the blocking.
            urgent_transaction = uuid4().hex
            started = ms()
            await urgent.control("begin", transaction=urgent_transaction)
            record["c_urgent_begin_ms"] = round(ms() - started, 3)

            before = audit_totals(await audit_payload(engine))

            # Warm tenant: finish a commit, leave the candidate unpublished. Its
            # shadow warm-up becomes eligible and starts at that boundary.
            transaction = uuid4().hex
            await warm.control("begin", transaction=transaction)
            started = ms()
            await commit_segment(engine, warm, warm_fact, transaction, max_new_tokens=0)
            record["c_warm_commit_ms"] = round(ms() - started, 3)

            # The publish window is client time after the commit reply. No
            # control message may be issued inside it before the urgent request:
            # every one of them would queue behind the warm-up.
            elapsed_ms = 0.0
            if collides:
                delay = min(args.warm_delay_ms, window_ms - 1)
                await asyncio.sleep(max(delay, 0) / 1000)
                # The urgent tenant's whole path is measured: the admission
                # control message can be queued behind the warm-up just like the
                # generate call that follows it.
                started = ms()
                await urgent.control("begin", transaction=urgent_transaction)
                record["c_urgent_begin_ms"] = round(ms() - started, 3)
                started = ms()
                # The native protocol streams queries only; a commit is one
                # complete prefill, so its latency is the measured number.
                await commit_segment(engine, urgent, urgent_fact, urgent_transaction)
                record["c_urgent_commit_ms"] = round(ms() - started, 3)
                record["c_urgent_total_ms"] = round(
                    record["c_urgent_begin_ms"] + record["c_urgent_commit_ms"], 3
                )
                elapsed_ms = delay + record["c_urgent_total_ms"]
            else:
                started = ms()
                # The native protocol streams queries only; a commit is one
                # complete prefill, so its latency is the measured number.
                await commit_segment(engine, urgent, urgent_fact, urgent_transaction)
                record["c_urgent_commit_ms"] = round(ms() - started, 3)
                record["c_urgent_total_ms"] = round(
                    record["c_urgent_begin_ms"] + record["c_urgent_commit_ms"], 3
                )
            remaining_ms = max(0.0, window_ms - elapsed_ms)
            await asyncio.sleep(remaining_ms / 1000)

            for details in shadow_details(await audit_payload(engine)):
                record["warm_ms"] = (details.get("warm_ms") or {}).get(warm.id)
                record["warm_ready_after_urgent"] = bool(
                    (details.get("ready") or {}).get(warm.id)
                )

            started = ms()
            await warm.control("publish", transaction=transaction)
            record["c_warm_publish_ms"] = round(ms() - started, 3)
            started = ms()
            await urgent.control("publish", transaction=urgent_transaction)
            record["c_urgent_publish_ms"] = round(ms() - started, 3)

            after = audit_totals(await audit_payload(engine))
            record["shadow_history"] = after.get("history") or []
            record["preempted_delta"] = (
                after["preempted_warmups"] - before["preempted_warmups"]
            )
            record["shadow_warmed_tokens"] = (
                after["total_warmed_tokens"] - before["total_warmed_tokens"]
            )
            record["decisions_delta"] = {
                reason: count - before["decisions"].get(reason, 0)
                for reason, count in after["decisions"].items()
                if count - before["decisions"].get(reason, 0)
            }
            record["ok"] = True
    except Exception as error:  # noqa: BLE001 - one episode must not kill the run
        record.update(ok=False, error_type=type(error).__name__, error=str(error)[:400])
    return record


def summarize(records, baseline_p50=None):
    done = [r for r in records if r["ok"]]
    collided = [r for r in done if r["collided"]]
    # The tenant experiences begin + generate, so the total is the metric; the
    # two parts stay visible to attribute where a wait landed.
    urgent = [
        r.get("c_urgent_total_ms") or r.get("c_urgent_commit_ms") for r in collided
    ]
    urgent = [value for value in urgent if value is not None]
    all_itls = [itl for r in collided for itl in r.get("urgent_itls", ())]
    summary = {
        "episodes": len(records),
        "failures": sum(not r["ok"] for r in records),
        "collided_episodes": len(collided),
        "urgent_commit_p50_ms": percentile(urgent, 0.5),
        "urgent_commit_p95_ms": percentile(urgent, 0.95),
        "urgent_commit_max_ms": round(max(urgent), 3) if urgent else None,
        "urgent_itl_p50_ms": percentile(all_itls, 0.5),
        "urgent_itl_p99_ms": percentile(all_itls, 0.99),
        "urgent_begin_p50_ms": percentile(
            [r["c_urgent_begin_ms"] for r in collided if r["c_urgent_begin_ms"] is not None],
            0.5,
        ),
        "warm_ready_after_urgent": sum(
            1 for r in collided if r["warm_ready_after_urgent"]
        ),
        "preempted_warmups": sum((r["preempted_delta"] or 0) for r in collided),
        "total_shadow_tokens": sum(r.get("shadow_warmed_tokens", 0) for r in done),
        "warm_ms_p50": percentile(
            [r["warm_ms"] for r in collided if r["warm_ms"] is not None], 0.5
        ),
        "publish_p50_ms": percentile(
            [r["c_warm_publish_ms"] for r in done if r["c_warm_publish_ms"] is not None],
            0.5,
        ),
    }
    if baseline_p50 is not None:
        threshold = baseline_p50 + 100
        summary["blocked_episodes"] = sum(1 for value in urgent if value > threshold)
        summary["blocked_overhead_ms"] = round(
            sum(max(0.0, value - baseline_p50) for value in urgent), 3
        )
    return summary


def by_window(records):
    grouped = {}
    for record in records:
        if record["ok"] and record["collided"]:
            grouped.setdefault(str(record["window_ms"]), []).append(record)
    return grouped


async def run(args):
    args.out.mkdir(parents=True, exist_ok=False)
    args.tokenizer = tokenizer_for(args.model)
    info = {
        "label": args.label,
        "timing_version": 2,
        "parameters": {
            key: value
            for key, value in vars(args).items()
            if key not in {"tokenizer", "out"}
        },
        "complete": False,
    }
    path = args.out / "run.json"
    path.write_text(json.dumps(info, indent=2, default=str), encoding="utf8")

    schedule = [
        (index, args.window_list[index % len(args.window_list)])
        for index in range(args.episodes)
    ]
    async with Engine.connect(args.url, args.timeout) as engine:
        info["capabilities"] = engine.caps
        info["before"] = audit_totals(await audit_payload(engine))
        records = []
        with (args.out / "episodes.jsonl").open("w", encoding="utf8") as handle:
            for position, (index, window_ms) in enumerate(schedule):
                record = await episode(engine, args, index, window_ms)
                records.append(record)
                handle.write(json.dumps(record) + "\n")
                handle.flush()
                print(
                    f"[{args.label}] {position + 1}/{len(schedule)} "
                    f"window={window_ms} collided={record['collided']} "
                    f"urgent_begin={record['c_urgent_begin_ms']} "
                    f"urgent_commit={record['c_urgent_commit_ms']} "
                    f"urgent_total={record['c_urgent_total_ms']} "
                    f"publish={record['c_warm_publish_ms']} "
                    f"warm_ready={record['warm_ready_after_urgent']} "
                    f"preempted={record['preempted_delta']}",
                    flush=True,
                )
        info["after"] = audit_totals(await audit_payload(engine))

    baseline = None
    if args.baseline:
        baseline_run = json.loads(
            (Path(args.baseline) / "run.json").read_text(encoding="utf8")
        )
        baseline = baseline_run["summaries"]["all"]["urgent_commit_p50_ms"]
    info["summaries"] = {
        "all": summarize(records, baseline),
        "by_window": {
            window: summarize(group, baseline)
            for window, group in by_window(records).items()
        },
    }
    info["baseline_p50_ms"] = baseline
    info["complete"] = True
    path.write_text(json.dumps(info, indent=2, default=str), encoding="utf8")
    print(json.dumps(info["summaries"]["all"], indent=2))
    return 1 if info["summaries"]["all"]["failures"] else 0


def compare(args):
    arms = []
    for item in args.runs:
        label, _, directory = item.partition("=")
        run_info = json.loads(
            (Path(directory) / "run.json").read_text(encoding="utf8")
        )
        episodes = [
            json.loads(line)
            for line in (Path(directory) / "episodes.jsonl").read_text(
                encoding="utf8"
            ).splitlines()
            if line.strip()
        ]
        arms.append((label, directory, run_info, episodes))

    def urgent_values(rows):
        values = [
            r.get("c_urgent_total_ms") or r.get("c_urgent_commit_ms")
            for r in rows
            if r["ok"] and r["collided"]
        ]
        return [value for value in values if value is not None]

    # The off arm is the reference for every window it measured.
    baselines = {}
    if arms:
        # Check timing version. Version 2 uses total_ms for everything.
        v2 = arms[0][2].get("timing_version") == 2
        for row in arms[0][3]:
            if row["ok"] and row["collided"]:
                val = row.get("c_urgent_total_ms") if v2 else row.get("c_urgent_commit_ms")
                baselines.setdefault(str(row["window_ms"]), []).append(val)
    baselines = {window: percentile(values, 0.5) for window, values in baselines.items()}

    rows = []
    for label, directory, run_info, episodes in arms:
        for window, group in sorted(
            by_window(episodes).items(), key=lambda item: int(item[0])
        ):
            values = urgent_values(group)
            base = baselines.get(window)
            threshold = (base or 0) + 100
            rows.append(
                {
                    "label": label,
                    "window_ms": int(window),
                    "episodes": len(group),
                    "p50": percentile(values, 0.5),
                    "p95": percentile(values, 0.95),
                    "max": round(max(values), 3) if values else None,
                    "blocked": sum(1 for value in values if value > threshold)
                    if base is not None
                    else None,
                    "overhead": round(
                        sum(max(0.0, value - base) for value in values), 3
                    )
                    if base is not None
                    else None,
                    "preempted": sum((r["preempted_delta"] or 0) for r in group),
                    "warm_ready": sum(1 for r in group if r["warm_ready_after_urgent"]),
                    "publish_p50": percentile(
                        [r["c_warm_publish_ms"] for r in group], 0.5
                    ),
                }
            )

    def cell(value):
        if value is None:
            return "—"
        return f"{value:.1f}" if isinstance(value, float) else str(value)

    header = (
        "arm", "window", "n", "p50", "p95", "max", "blocked", "overhead",
        "preempted", "ready", "publish",
    )
    print(
        "{:<14}{:>7}{:>4}{:>9}{:>9}{:>9}{:>9}{:>10}{:>11}{:>7}{:>9}".format(*header)
    )
    for row in rows:
        print(
            "{:<14}{:>7}{:>4}{:>9}{:>9}{:>9}{:>9}{:>10}{:>11}{:>7}{:>9}".format(
                row["label"],
                row["window_ms"],
                row["episodes"],
                cell(row["p50"]),
                cell(row["p95"]),
                cell(row["max"]),
                cell(row["blocked"]),
                cell(row["overhead"]),
                cell(row["preempted"]),
                cell(row["warm_ready"]),
                cell(row["publish_p50"]),
            )
        )
    Path(args.out).write_text(
        json.dumps({"baselines": baselines, "arms": rows}, indent=2), encoding="utf8"
    )
    return 0


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    go = commands.add_parser("run")
    go.add_argument("--url", default="http://127.0.0.1:30000")
    go.add_argument("--out", type=Path, required=True)
    go.add_argument("--label", required=True)
    go.add_argument(
        "--model", type=Path, default=Path("/home/lxy/infra/1211/models/MemT-1.0-Nano")
    )
    # Same matrix as shadow_matrix.sh: 24 episodes spread over the windows.
    go.add_argument("--episodes", type=int, default=24)
    go.add_argument("--windows", type=windows, default=[0, 400, 1200])
    go.add_argument("--history-tokens", type=int, default=8192)
    go.add_argument("--history-words", type=int, default=8000)
    go.add_argument("--fact-tokens", type=int, default=96)
    go.add_argument(
        "--warm-delay-ms",
        type=float,
        default=80.0,
        help="let the warm-up reach the GPU before the urgent commit arrives",
    )
    go.add_argument(
        "--collide-every",
        type=int,
        default=3,
        help="inject the urgent commit every N-th episode; 0 disables it",
    )
    go.add_argument("--retain", action=argparse.BooleanOptionalAction, default=True)
    go.add_argument("--baseline", type=Path, default=None)
    go.add_argument("--seed", type=int, default=1211)
    go.add_argument("--timeout", type=int, default=300)
    back = commands.add_parser("compare")
    back.add_argument("--runs", nargs="+", required=True)
    back.add_argument("--out", type=Path, required=True)
    parsed = parser.parse_args()
    if parsed.command == "run" and parsed.episodes < 1:
        parser.error("episodes must be positive")
    if parsed.command == "run":
        parsed.window_list = parsed.windows
    return parsed


if __name__ == "__main__":
    parsed = arguments()
    if parsed.command == "compare":
        raise SystemExit(compare(parsed))
    raise SystemExit(asyncio.run(run(parsed)))
