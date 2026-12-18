"""Shadow KV publish-window experiment against a MemT service.

One episode builds a session with a long history, commits one new fact inside a
transaction, waits out a configurable publish window (the only interval in which
the low-priority shadow prefill can run), publishes, then issues the next turn
and measures how much of the history had to be re-prefilled.

The same driver serves both arms: run it once against a server started with
MEMT_SHADOW_KV=0 and once with MEMT_SHADOW_KV=1, then build the report.

Run ids and token content are derived only from the episode index and seed, so
both arms replay identical tokens.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
from pathlib import Path
from uuid import uuid4

import aiohttp
from client import Engine, Session, check_result, ms, open_sessions
from shadow_utils import (
    tokenizer_for, ids_for, windows, percentile, fingerprint,
    commit_segment
)

async def warm_cost(engine, session_id):
    """Exact warm duration the server recorded for this session, if any."""
    try:
        snapshot_data = await engine.snapshot()
    except Exception:
        return None
    audit = snapshot_data.get("/memt/audit") or snapshot_data
    for rank in audit.get("ranks") or ():
        warm = (rank.get("sessions") or {}).get("shadow_kv", {}).get("warm_ms") or {}
        if session_id in warm:
            return warm[session_id]
    return None


async def poll_shadow(session, window_ms, interval_ms=25):
    """Wait up to the publish window for a completed candidate shadow.

    A zero window must not probe at all: the status control reply is served by
    the scheduler, so a probe issued while the shadow prefill is running would
    block until that prefill finishes and silently become the window.
    """
    if window_ms <= 0:
        return None, {}
    start = ms()
    while True:
        await asyncio.sleep(interval_ms / 1000)
        status = await session.control("status")
        kv = status.get("kv") or {}
        if kv.get("shadow_resident"):
            return round(ms() - start, 3), status
        if ms() - start >= window_ms:
            return None, status


async def snapshot(engine):
    return await engine.snapshot()


def extract(meta):
    details = meta.get("cached_tokens_details") or {}
    return {
        "cached_tokens": meta.get("cached_tokens", details.get("device", 0)),
        "prompt_tokens": meta.get("prompt_tokens"),
    }


async def episode(engine, args, index, window_ms, mode):
    history = ids_for(args.tokenizer, args.seed + index, args.history_words, args.history_tokens)
    fact = ids_for(args.tokenizer, args.seed + 10_000 + index, 60, args.fact_tokens)
    question = ids_for(args.tokenizer, args.seed + 20_000 + index, 12, args.question_tokens)

    record = {
        "episode": index,
        "mode": mode,
        "window_ms": window_ms,
        "history_tokens": len(history),
        "fact_tokens": len(fact),
        "question_tokens": len(question),
        "setup_ms": None,
        "c_commit_ms": None,
        "ready_ms": None,
        "ready": False,
        "c_publish_ms": None,
        "c_shadow_ms": None,
        "prefix_tokens": None,
        "prefix_hash": None,
        "next_query_tokens": 0,
        "has_next_query": mode != "none",
        "prefix_match": None,
        "group": None,
        "ttft_ms": None,
        "cached_tokens": None,
        "prompt_tokens": None,
        "resident_after": None,
        "shadow_resident_after": None,
        "ok": False,
    }
    session = Session(engine, f"shadow-{args.label}-{index}", args.retain)
    try:
        async with open_sessions([session]), session.lease():
            # Establish published memory and a native KV prefix over the history.
            setup = ms()
            await session.commit([history])
            await session.query(history, 1)
            record["setup_ms"] = round(ms() - setup, 3)

            transaction = uuid4().hex
            await session.control("begin", transaction=transaction)
            started = ms()
            await commit_segment(engine, session, fact, transaction)
            record["c_commit_ms"] = round(ms() - started, 3)

            if args.sleep_only:
                # A status probe is served by the scheduler, so it blocks until
                # the warm-up batch ends and silently turns any window into
                # "wait for completion". Sleeping measures the real window, so
                # the probe must not run at all on this path.
                ready_ms, during = None, {}
                if window_ms > 0:
                    await asyncio.sleep(window_ms / 1000)
            else:
                ready_ms, during = await poll_shadow(session, window_ms)
            record["ready_ms"] = ready_ms
            record["ready"] = ready_ms is not None
            record["shadow_during"] = {
                "resident": (during.get("kv") or {}).get("resident"),
                "shadow_resident": (during.get("kv") or {}).get("shadow_resident"),
                "cached_tokens": (during.get("kv") or {}).get("cached_tokens"),
            }
            if ready_ms is not None and window_ms > ready_ms:
                await asyncio.sleep((window_ms - ready_ms) / 1000)

            started = ms()
            await session.control("publish", transaction=transaction)
            record["c_publish_ms"] = round(ms() - started, 3)

            after = await session.control("status")
            kv = after.get("kv") or {}
            record["resident_after"] = kv.get("resident")
            record["shadow_resident_after"] = kv.get("shadow_resident")
            record["prefix_tokens"] = kv.get("prefix_tokens")
            record["prefix_hash"] = kv.get("prefix_hash")
            record["c_shadow_ms"] = await warm_cost(engine, session.id)

            if mode == "none":
                # The trace simply ends here: the warm-up had no consumer.
                record["group"] = "no_next_query"
                record["ok"] = True
            else:
                # Publish rebuilds the native session, so its token history is
                # gone. A client that wants the warmed rows back has to resend.
                turn = history + question if mode == "resend" else question
                record["next_query_tokens"] = len(turn)
                wanted = fingerprint(turn[: record["prefix_tokens"] or 0])
                record["prefix_match"] = bool(
                    record["prefix_tokens"]
                    and wanted["prefix_hash"] == record["prefix_hash"]
                )
                record["group"] = (
                    "matched"
                    if record["prefix_match"]
                    # No warmed rows at all: cold, not a prefix mismatch.
                    else ("cold" if not record["prefix_tokens"] else "mismatched")
                )
                result, metrics = await session.query(turn, args.output_tokens)
                record["ttft_ms"] = round(metrics["ttft_ms"], 3)
                record["cached_tokens"] = metrics.get("cached_tokens") or 0
                record["prompt_tokens"] = extract(result["meta_info"])["prompt_tokens"]
                record["ok"] = True
    except (aiohttp.ClientError, RuntimeError, OSError, ValueError, KeyError) as error:
        record.update(ok=False, error_type=type(error).__name__, error=str(error)[:400])
    finally:
        record["done_ms"] = ms()
    return record


def summarize(records):
    def arm(rows):
        done = [r for r in rows if r["ok"]]
        ttft = [r["ttft_ms"] for r in done if r["ttft_ms"] is not None]
        cached = [r["cached_tokens"] for r in done if r["cached_tokens"] is not None]
        prompt = [r["prompt_tokens"] for r in done if r["prompt_tokens"]]
        warned = [r["c_shadow_ms"] for r in done if r["c_shadow_ms"] is not None]
        publish = [r["c_publish_ms"] for r in done if r["c_publish_ms"] is not None]
        commit = [r["c_commit_ms"] for r in done if r["c_commit_ms"] is not None]
        waste = [
            r["c_shadow_ms"]
            for r in done
            if r["group"] != "matched" and r["c_shadow_ms"] is not None
        ]
        return {
            "episodes": len(rows),
            "failures": sum(not r["ok"] for r in rows),
            "shadow_completed": sum(1 for r in done if r["prefix_tokens"]),
            "matched": sum(1 for r in done if r["group"] == "matched"),
            "mismatched": sum(1 for r in done if r["group"] == "mismatched"),
            "no_next_query": sum(1 for r in done if r["group"] == "no_next_query"),
            "hit_tokens_sum": sum(cached),
            "warm_ms_sum": round(sum(warned), 2),
            "waste_ms_sum": round(sum(waste), 2),
            "ttft_p50_ms": percentile(ttft, 0.5),
            "ttft_p95_ms": percentile(ttft, 0.95),
            "ttft_mean_ms": round(sum(ttft) / len(ttft), 3) if ttft else None,
            "cached_tokens_mean": round(sum(cached) / len(cached), 1) if cached else None,
            "prompt_tokens_mean": round(sum(prompt) / len(prompt), 1) if prompt else None,
            "c_commit_p50_ms": percentile(commit, 0.5),
            "c_publish_p50_ms": percentile(publish, 0.5),
            "c_publish_p95_ms": percentile(publish, 0.95),
            "c_publish_p99_ms": percentile(publish, 0.99),
            "c_shadow_p50_ms": percentile(warned, 0.5),
            "ready_ms_p50": percentile(
                [r["ready_ms"] for r in done if r["ready_ms"] is not None], 0.5
            ),
        }

    def index(key):
        table = {}
        for record in records:
            table.setdefault(key(record), []).append(record)
        return {name: arm(rows) for name, rows in sorted(table.items())}

    return {
        "all": arm(records),
        "by_window": index(lambda r: str(r["window_ms"])),
        "by_group": index(lambda r: r["group"] or "failed"),
        "by_mode": index(lambda r: r["mode"]),
        "cells": index(lambda r: f"{r['mode']}@{r['window_ms']}"),
    }


async def run(args):
    args.out.mkdir(parents=True, exist_ok=False)
    args.tokenizer = tokenizer_for(args.model)
    info = {
        "label": args.label,
        "parameters": {
            key: value
            for key, value in vars(args).items()
            if key not in {"tokenizer", "out", "command"}
        },
        "started": None,
        "complete": False,
    }
    path = args.out / "run.json"
    path.write_text(json.dumps(info, indent=2, default=str), encoding="utf8")

    async with Engine.connect(args.url, args.timeout) as engine:
        info["capabilities"] = engine.caps
        info["before"] = await snapshot(engine)
        cells = [(w, m) for w in args.window_list for m in args.mode_list]
        schedule = [cells[index % len(cells)] for index in range(args.episodes)]
        records = []
        with (args.out / "episodes.jsonl").open("w", encoding="utf8") as handle:
            for index, (window, mode) in enumerate(schedule):
                record = await episode(engine, args, index, window, mode)
                records.append(record)
                handle.write(json.dumps(record) + "\n")
                handle.flush()
                print(
                    f"[{args.label}] {index + 1}/{args.episodes} {mode}@{window} "
                    f"ready={record['ready']} ttft={record['ttft_ms']} "
                    f"cached={record['cached_tokens']}",
                    flush=True,
                )
        info["after"] = await snapshot(engine)

    info.update(summaries=summarize(records), complete=True)
    path.write_text(json.dumps(info, indent=2, default=str), encoding="utf8")
    print(json.dumps(info["summaries"]["all"], indent=2))
    return 1 if info["summaries"]["all"]["failures"] else 0


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    go = commands.add_parser("run")
    go.add_argument("--url", default="http://127.0.0.1:30000")
    go.add_argument("--out", type=Path, required=True)
    go.add_argument("--label", default="shadow-off")
    go.add_argument("--model", type=Path, default=Path("/home/lxy/infra/1211/models/MemT-1.0-Nano"))
    go.add_argument("--episodes", type=int, default=9)
    go.add_argument("--history-tokens", type=int, default=4096)
    go.add_argument("--history-words", type=int, default=6000)
    go.add_argument("--fact-tokens", type=int, default=96)
    go.add_argument("--question-tokens", type=int, default=24)
    go.add_argument("--output-tokens", type=int, default=1)
    go.add_argument("--windows", type=windows, default=[0, 400, 1200])
    go.add_argument(
        "--modes",
        default="resend,tail",
        help="resend replays the warm prefix, tail sends only the new turn, "
        "none ends the trace after publish",
    )
    go.add_argument("--retain", action=argparse.BooleanOptionalAction, default=True)
    go.add_argument(
        "--sleep-only",
        action="store_true",
        help="wait the window without probing status, so a probe cannot turn it "
        "into 'wait for the warm-up to finish'",
    )
    go.add_argument("--seed", type=int, default=1211)
    go.add_argument("--timeout", type=int, default=300)
    parsed = parser.parse_args()
    if parsed.command == "run":
        parsed.window_list = parsed.windows
        parsed.mode_list = [m.strip() for m in parsed.modes.split(",") if m.strip()]
        if not set(parsed.mode_list) <= {"resend", "tail", "none"}:
            parser.error("modes must be resend, tail and/or none")
        if parsed.episodes < 1:
            parser.error("episodes must be positive")
    return parsed


if __name__ == "__main__":
    raise SystemExit(asyncio.run(run(arguments())))
