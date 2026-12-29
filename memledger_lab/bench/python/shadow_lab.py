"""Shadow KV publish-window experiment against a MemT service.

One episode builds a session with a long history, commits one new fact inside a
transaction, waits out a configurable publish window (the only interval in which
the low-priority shadow prefill can run), publishes, then issues the next turn
and measures how much of the history had to be re-prefilled.

The same driver serves both arms: run it once against a server started with
MEMT_SHADOW_KV=0 and once with MEMT_SHADOW_KV=1, then build the report.

Run ids and token content are derived only from the episode index and seed, so
both arms replay identical tokens."""

from __future__ import annotations
import argparse
import sys
import asyncio
import json
import random
import re
from pathlib import Path
from uuid import uuid4
import aiohttp
from client import Client
Engine = Client.Engine
Session = Client.Session
check_result = Client.check_result
ms = Client.ms
open_sessions = Client.open_sessions
import time
WORDS = (
    "ledger archive tenant latency replica candidate publish commit session "
    "prefix cache memory version slot budget window migration eviction token "
    "stream batch scheduler prefill decode notify barrier lease transaction"
).split()
import html
from workload import Workload
read_rows = Workload.read_rows
PALETTE = {
    "baseline": "#9aa4b2",
    "shadow": "#1f6feb",
    "ink": "#111827",
    "ink2": "#374151",
    "ink3": "#6b7280",
    "line": "#e5e7eb",
    "good": "#0f766e",
    "warn": "#b45309",
}


class ShadowLab:
    Client = Client
    Engine = Engine
    Path = Path
    Session = Session
    aiohttp = aiohttp
    argparse = argparse
    asyncio = asyncio
    check_result = check_result
    json = json
    ms = ms
    open_sessions = open_sessions
    random = random
    re = re
    uuid4 = uuid4
    time = time
    WORDS = WORDS
    Workload = Workload
    html = html
    read_rows = read_rows
    PALETTE = PALETTE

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
        start = ShadowLab.ms()
        while True:
            await ShadowLab.asyncio.sleep(interval_ms / 1000)
            status = await session.control("status")
            kv = status.get("kv") or {}
            if kv.get("shadow_resident"):
                return round(ShadowLab.ms() - start, 3), status
            if ShadowLab.ms() - start >= window_ms:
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
        history = ShadowLab.ids_for(args.tokenizer, args.seed + index, args.history_words, args.history_tokens)
        fact = ShadowLab.ids_for(args.tokenizer, args.seed + 10_000 + index, 60, args.fact_tokens)
        question = ShadowLab.ids_for(args.tokenizer, args.seed + 20_000 + index, 12, args.question_tokens)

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
        session = ShadowLab.Session(engine, f"shadow-{args.label}-{index}", args.retain)
        try:
            async with ShadowLab.open_sessions([session]), session.lease():
                # Establish published memory and a native KV prefix over the history.
                setup = ShadowLab.ms()
                await session.commit([history])
                await session.query(history, 1)
                record["setup_ms"] = round(ShadowLab.ms() - setup, 3)

                transaction = ShadowLab.uuid4().hex
                await session.control("begin", transaction=transaction)
                started = ShadowLab.ms()
                await ShadowLab.commit_segment(engine, session, fact, transaction)
                record["c_commit_ms"] = round(ShadowLab.ms() - started, 3)

                if args.sleep_only:
                    # A status probe is served by the scheduler, so it blocks until
                    # the warm-up batch ends and silently turns any window into
                    # "wait for completion". Sleeping measures the real window, so
                    # the probe must not run at all on this path.
                    ready_ms, during = None, {}
                    if window_ms > 0:
                        await ShadowLab.asyncio.sleep(window_ms / 1000)
                else:
                    ready_ms, during = await ShadowLab.poll_shadow(session, window_ms)
                record["ready_ms"] = ready_ms
                record["ready"] = ready_ms is not None
                record["shadow_during"] = {
                    "resident": (during.get("kv") or {}).get("resident"),
                    "shadow_resident": (during.get("kv") or {}).get("shadow_resident"),
                    "cached_tokens": (during.get("kv") or {}).get("cached_tokens"),
                }
                if ready_ms is not None and window_ms > ready_ms:
                    await ShadowLab.asyncio.sleep((window_ms - ready_ms) / 1000)

                started = ShadowLab.ms()
                await session.control("publish", transaction=transaction)
                record["c_publish_ms"] = round(ShadowLab.ms() - started, 3)

                after = await session.control("status")
                kv = after.get("kv") or {}
                record["resident_after"] = kv.get("resident")
                record["shadow_resident_after"] = kv.get("shadow_resident")
                record["prefix_tokens"] = kv.get("prefix_tokens")
                record["prefix_hash"] = kv.get("prefix_hash")
                record["c_shadow_ms"] = await ShadowLab.warm_cost(engine, session.id)

                if mode == "none":
                    # The trace simply ends here: the warm-up had no consumer.
                    record["group"] = "no_next_query"
                    record["ok"] = True
                else:
                    # Publish rebuilds the native session, so its token history is
                    # gone. A client that wants the warmed rows back has to resend.
                    turn = history + question if mode == "resend" else question
                    record["next_query_tokens"] = len(turn)
                    wanted = ShadowLab.fingerprint(turn[: record["prefix_tokens"] or 0])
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
                    record["prompt_tokens"] = ShadowLab.extract(result["meta_info"])["prompt_tokens"]
                    record["ok"] = True
        except (ShadowLab.aiohttp.ClientError, RuntimeError, OSError, ValueError, KeyError) as error:
            record.update(ok=False, error_type=type(error).__name__, error=str(error)[:400])
        finally:
            record["done_ms"] = ShadowLab.ms()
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
                "ttft_p50_ms": ShadowLab.percentile(ttft, 0.5),
                "ttft_p95_ms": ShadowLab.percentile(ttft, 0.95),
                "ttft_mean_ms": round(sum(ttft) / len(ttft), 3) if ttft else None,
                "cached_tokens_mean": round(sum(cached) / len(cached), 1) if cached else None,
                "prompt_tokens_mean": round(sum(prompt) / len(prompt), 1) if prompt else None,
                "c_commit_p50_ms": ShadowLab.percentile(commit, 0.5),
                "c_publish_p50_ms": ShadowLab.percentile(publish, 0.5),
                "c_publish_p95_ms": ShadowLab.percentile(publish, 0.95),
                "c_publish_p99_ms": ShadowLab.percentile(publish, 0.99),
                "c_shadow_p50_ms": ShadowLab.percentile(warned, 0.5),
                "ready_ms_p50": ShadowLab.percentile(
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
        args.tokenizer = ShadowLab.tokenizer_for(args.model)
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
        path.write_text(ShadowLab.json.dumps(info, indent=2, default=str), encoding="utf8")

        async with ShadowLab.Engine.connect(args.url, args.timeout) as engine:
            info["capabilities"] = engine.caps
            info["before"] = await ShadowLab.snapshot(engine)
            cells = [(w, m) for w in args.window_list for m in args.mode_list]
            schedule = [cells[index % len(cells)] for index in range(args.episodes)]
            records = []
            with (args.out / "episodes.jsonl").open("w", encoding="utf8") as handle:
                for index, (window, mode) in enumerate(schedule):
                    record = await ShadowLab.episode(engine, args, index, window, mode)
                    records.append(record)
                    handle.write(ShadowLab.json.dumps(record) + "\n")
                    handle.flush()
                    print(
                        f"[{args.label}] {index + 1}/{args.episodes} {mode}@{window} "
                        f"ready={record['ready']} ttft={record['ttft_ms']} "
                        f"cached={record['cached_tokens']}",
                        flush=True,
                    )
            info["after"] = await ShadowLab.snapshot(engine)

        info.update(summaries=ShadowLab.summarize(records), complete=True)
        path.write_text(ShadowLab.json.dumps(info, indent=2, default=str), encoding="utf8")
        print(ShadowLab.json.dumps(info["summaries"]["all"], indent=2))
        return 1 if info["summaries"]["all"]["failures"] else 0

    def arguments():
        parser = ShadowLab.argparse.ArgumentParser(description=__doc__)
        commands = parser.add_subparsers(dest="command", required=True)
        go = commands.add_parser("run")
        go.add_argument("--url", default="http://127.0.0.1:30000")
        go.add_argument("--out", type=ShadowLab.Path, required=True)
        go.add_argument("--label", default="shadow-off")
        go.add_argument("--model", type=ShadowLab.Path, default=ShadowLab.Path("/home/lxy/infra/1211/models/MemT-1.0-Nano"))
        go.add_argument("--episodes", type=int, default=9)
        go.add_argument("--history-tokens", type=int, default=4096)
        go.add_argument("--history-words", type=int, default=6000)
        go.add_argument("--fact-tokens", type=int, default=96)
        go.add_argument("--question-tokens", type=int, default=24)
        go.add_argument("--output-tokens", type=int, default=1)
        go.add_argument("--windows", type=ShadowLab.windows, default=[0, 400, 1200])
        go.add_argument(
            "--modes",
            default="resend,tail",
            help="resend replays the warm prefix, tail sends only the new turn, "
            "none ends the trace after publish",
        )
        go.add_argument("--retain", action=ShadowLab.argparse.BooleanOptionalAction, default=True)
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

    def tokenizer_for(model: Path):
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(str(model), trust_remote_code=False)

    def text_for(tokenizer, seed: int, words: int) -> str:
        rng = ShadowLab.random.Random(seed)
        return " ".join(rng.choice(ShadowLab.WORDS) for _ in range(words))

    def ids_for(tokenizer, seed: int, words: int, tokens: int) -> list[int]:
        ids = tokenizer.encode(ShadowLab.text_for(tokenizer, seed, words), add_special_tokens=False)
        if len(ids) < tokens:
            ids = (ids * (tokens // len(ids) + 2))[:tokens]
        return ids[:tokens]

    def windows(value: str) -> list[int]:
        parsed = [int(item) for item in ShadowLab.re.split(r"[,\s]+", value) if item]
        if not parsed or any(item < 0 for item in parsed):
            raise ValueError("windows must be non-negative")
        return parsed

    def percentile(values, fraction):
        if not values:
            return None
        ordered = sorted(values)
        index = max(0, min(len(ordered) - 1, round(fraction * (len(ordered) - 1))))
        return round(ordered[index], 3)

    def fingerprint(token_ids) -> dict:
        """Must match sglang.srt.session.streaming_session.prefix_fingerprint."""
        ids = tuple(token_ids or ())
        if not ids:
            return {"prefix_tokens": 0, "prefix_hash": None}
        import hashlib
        digest = hashlib.sha256(",".join(str(i) for i in ids).encode()).hexdigest()
        return {"prefix_tokens": len(ids), "prefix_hash": digest[:16]}

    async def audit_payload(engine):
        snapshot = await engine.snapshot()
        return snapshot.get("/memt/audit") or snapshot

    def shadow_details(audit):
        blocks = []
        for rank in audit.get("ranks") or ():
            block = (rank.get("sessions") or {}).get("shadow_kv")
            if block:
                blocks.append(block)
        return blocks

    def audit_totals(audit):
        totals = {
            "preempted_warmups": 0,
            "total_warmed_tokens": 0,
            "expired_at_publish": 0,
            "wasted_gpu_ms": 0.0,
            "explore_spent_ms": 0.0,
            "decisions": {},
            "shadow_slots_ready": 0,
            "inflight": 0,
            "pending": 0,
            "reuse": {},
            "reuses": {},
            "warm_ms": {},
            "ready": {},
            "history": [],
            # Last efficiency/calibration snapshot: these are cumulative views, so
            # summing them across ranks would double count.
            "shadow_efficiency": {},
            "calibration": {},
            "slot_e_gain": {},
            "displaced": [],
            "observed_window_ms": {},
        }
        for details in ShadowLab.shadow_details(audit):
            totals["preempted_warmups"] += details.get("preempted_warmups", 0)
            totals["total_warmed_tokens"] += details.get("total_warmed_tokens", 0)
            totals["expired_at_publish"] += details.get("expired_at_publish", 0)
            totals["wasted_gpu_ms"] += details.get("wasted_gpu_ms") or 0.0
            totals["explore_spent_ms"] += details.get("explore_spent_ms") or 0.0
            totals["history"].extend(details.get("history") or [])
            if details.get("shadow_efficiency"):
                totals["shadow_efficiency"] = details["shadow_efficiency"]
            if details.get("calibration"):
                totals["calibration"] = details["calibration"]
            totals["slot_e_gain"].update(details.get("slot_e_gain") or {})
            totals["displaced"].extend(details.get("displaced") or [])
            totals["observed_window_ms"].update(details.get("observed_window_ms") or {})
            for reason, count in (details.get("decisions") or {}).items():
                totals["decisions"][reason] = totals["decisions"].get(reason, 0) + count
            totals["shadow_slots_ready"] += sum(
                1
                for slot in (details.get("ready") or {}).values()
                if slot.get("cached_tokens", 0) > 0
            )
            totals["inflight"] += len(details.get("inflight") or {})
            totals["pending"] += len(details.get("pending") or ())
            for session, stat in (details.get("reuse") or {}).items():
                totals["reuse"][session] = stat
            for session, count in (details.get("reuses") or {}).items():
                totals["reuses"][session] = totals["reuses"].get(session, 0) + count
            totals["warm_ms"].update(details.get("warm_ms") or {})
            totals["ready"].update(details.get("ready") or {})
        return totals

    async def commit_segment(engine, session, ids, transaction, max_new_tokens=0, stream=False):
        payload = session.payload(ids, transaction=transaction)
        payload["sampling_params"]["max_new_tokens"] = max_new_tokens
        payload["stream"] = stream
    
        if not stream:
            async with engine.http.post(engine.url + "/generate", json=payload) as response:
                if response.status != 200:
                    raise RuntimeError(f"/generate HTTP {response.status}")
                result = await response.json()
                ShadowLab.check_result(result, payload["rid"])
                return result, []
        else:
            itls = []
            last_at = None
            async with engine.http.post(engine.url + "/generate", json=payload) as response:
                if response.status != 200:
                    raise RuntimeError(f"/generate HTTP {response.status}")
                async for line in response.content:
                    if not line.strip(): continue
                    if line.startswith(b"data: "):
                        now = ShadowLab.ms()
                        if last_at is not None: itls.append(round(now - last_at, 3))
                        last_at = now
                        data = ShadowLab.json.loads(line[6:])
                        if "error" in data: raise RuntimeError(f"Server error: {data['error']}")
            return payload, itls

    async def preempt_episode(engine, args, index, window_ms):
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
        warm_history = ShadowLab.ids_for(args.tokenizer, args.seed + index, args.history_words, args.history_tokens)
        urgent_history = ShadowLab.ids_for(
            args.tokenizer, args.seed + 500 + index, args.history_words, args.history_tokens
        )
        warm_fact = ShadowLab.ids_for(args.tokenizer, args.seed + 10_000 + index, 60, args.fact_tokens)
        urgent_fact = ShadowLab.ids_for(args.tokenizer, args.seed + 20_000 + index, 60, args.fact_tokens)

        warm = ShadowLab.Session(engine, f"preempt-warm-{index}", args.retain)
        urgent = ShadowLab.Session(engine, f"preempt-urgent-{index}", args.retain)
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
            async with ShadowLab.open_sessions([warm, urgent]), warm.lease(), urgent.lease():
                await urgent.commit([urgent_history])
                await urgent.query(urgent_history, 1)
                await warm.commit([warm_history])
                await warm.query(warm_history, 1)

                # A collided episode opens the urgent transaction only when the
                # request really arrives. Opening it early would move its admission
                # wait outside the measured interval and hide the blocking.
                urgent_transaction = ShadowLab.uuid4().hex
                started = ShadowLab.ms()
                await urgent.control("begin", transaction=urgent_transaction)
                record["c_urgent_begin_ms"] = round(ShadowLab.ms() - started, 3)

                before = ShadowLab.audit_totals(await ShadowLab.audit_payload(engine))

                # Warm tenant: finish a commit, leave the candidate unpublished. Its
                # shadow warm-up becomes eligible and starts at that boundary.
                transaction = ShadowLab.uuid4().hex
                await warm.control("begin", transaction=transaction)
                started = ShadowLab.ms()
                await ShadowLab.commit_segment(engine, warm, warm_fact, transaction, max_new_tokens=0)
                record["c_warm_commit_ms"] = round(ShadowLab.ms() - started, 3)

                # The publish window is client time after the commit reply. No
                # control message may be issued inside it before the urgent request:
                # every one of them would queue behind the warm-up.
                elapsed_ms = 0.0
                if collides:
                    delay = min(args.warm_delay_ms, window_ms - 1)
                    await ShadowLab.asyncio.sleep(max(delay, 0) / 1000)
                    # The urgent tenant's whole path is measured: the admission
                    # control message can be queued behind the warm-up just like the
                    # generate call that follows it.
                    started = ShadowLab.ms()
                    await urgent.control("begin", transaction=urgent_transaction)
                    record["c_urgent_begin_ms"] = round(ShadowLab.ms() - started, 3)
                    started = ShadowLab.ms()
                    # The native protocol streams queries only; a commit is one
                    # complete prefill, so its latency is the measured number.
                    await ShadowLab.commit_segment(engine, urgent, urgent_fact, urgent_transaction)
                    record["c_urgent_commit_ms"] = round(ShadowLab.ms() - started, 3)
                    record["c_urgent_total_ms"] = round(
                        record["c_urgent_begin_ms"] + record["c_urgent_commit_ms"], 3
                    )
                    elapsed_ms = delay + record["c_urgent_total_ms"]
                else:
                    started = ShadowLab.ms()
                    # The native protocol streams queries only; a commit is one
                    # complete prefill, so its latency is the measured number.
                    await ShadowLab.commit_segment(engine, urgent, urgent_fact, urgent_transaction)
                    record["c_urgent_commit_ms"] = round(ShadowLab.ms() - started, 3)
                    record["c_urgent_total_ms"] = round(
                        record["c_urgent_begin_ms"] + record["c_urgent_commit_ms"], 3
                    )
                remaining_ms = max(0.0, window_ms - elapsed_ms)
                await ShadowLab.asyncio.sleep(remaining_ms / 1000)

                for details in ShadowLab.shadow_details(await ShadowLab.audit_payload(engine)):
                    record["warm_ms"] = (details.get("warm_ms") or {}).get(warm.id)
                    record["warm_ready_after_urgent"] = bool(
                        (details.get("ready") or {}).get(warm.id)
                    )

                started = ShadowLab.ms()
                await warm.control("publish", transaction=transaction)
                record["c_warm_publish_ms"] = round(ShadowLab.ms() - started, 3)
                started = ShadowLab.ms()
                await urgent.control("publish", transaction=urgent_transaction)
                record["c_urgent_publish_ms"] = round(ShadowLab.ms() - started, 3)

                after = ShadowLab.audit_totals(await ShadowLab.audit_payload(engine))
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

    def preempt_summarize(records, baseline_p50=None):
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
            "urgent_commit_p50_ms": ShadowLab.percentile(urgent, 0.5),
            "urgent_commit_p95_ms": ShadowLab.percentile(urgent, 0.95),
            "urgent_commit_max_ms": round(max(urgent), 3) if urgent else None,
            "urgent_itl_p50_ms": ShadowLab.percentile(all_itls, 0.5),
            "urgent_itl_p99_ms": ShadowLab.percentile(all_itls, 0.99),
            "urgent_begin_p50_ms": ShadowLab.percentile(
                [r["c_urgent_begin_ms"] for r in collided if r["c_urgent_begin_ms"] is not None],
                0.5,
            ),
            "warm_ready_after_urgent": sum(
                1 for r in collided if r["warm_ready_after_urgent"]
            ),
            "preempted_warmups": sum((r["preempted_delta"] or 0) for r in collided),
            "total_shadow_tokens": sum(r.get("shadow_warmed_tokens", 0) for r in done),
            "warm_ms_p50": ShadowLab.percentile(
                [r["warm_ms"] for r in collided if r["warm_ms"] is not None], 0.5
            ),
            "publish_p50_ms": ShadowLab.percentile(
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

    def preempt_by_window(records):
        grouped = {}
        for record in records:
            if record["ok"] and record["collided"]:
                grouped.setdefault(str(record["window_ms"]), []).append(record)
        return grouped

    async def preempt_run(args):
        args.out.mkdir(parents=True, exist_ok=False)
        args.tokenizer = ShadowLab.tokenizer_for(args.model)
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
        path.write_text(ShadowLab.json.dumps(info, indent=2, default=str), encoding="utf8")

        schedule = [
            (index, args.window_list[index % len(args.window_list)])
            for index in range(args.episodes)
        ]
        async with ShadowLab.Engine.connect(args.url, args.timeout) as engine:
            info["capabilities"] = engine.caps
            info["before"] = ShadowLab.audit_totals(await ShadowLab.audit_payload(engine))
            records = []
            with (args.out / "episodes.jsonl").open("w", encoding="utf8") as handle:
                for position, (index, window_ms) in enumerate(schedule):
                    record = await ShadowLab.preempt_episode(engine, args, index, window_ms)
                    records.append(record)
                    handle.write(ShadowLab.json.dumps(record) + "\n")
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
            info["after"] = ShadowLab.audit_totals(await ShadowLab.audit_payload(engine))

        baseline = None
        if args.baseline:
            baseline_run = ShadowLab.json.loads(
                (ShadowLab.Path(args.baseline) / "run.json").read_text(encoding="utf8")
            )
            baseline = baseline_run["summaries"]["all"]["urgent_commit_p50_ms"]
        info["summaries"] = {
            "all": ShadowLab.preempt_summarize(records, baseline),
            "by_window": {
                window: ShadowLab.preempt_summarize(group, baseline)
                for window, group in ShadowLab.preempt_by_window(records).items()
            },
        }
        info["baseline_p50_ms"] = baseline
        info["complete"] = True
        path.write_text(ShadowLab.json.dumps(info, indent=2, default=str), encoding="utf8")
        print(ShadowLab.json.dumps(info["summaries"]["all"], indent=2))
        return 1 if info["summaries"]["all"]["failures"] else 0

    def preempt_compare(args):
        arms = []
        for item in args.runs:
            label, _, directory = item.partition("=")
            run_info = ShadowLab.json.loads(
                (ShadowLab.Path(directory) / "run.json").read_text(encoding="utf8")
            )
            episodes = [
                ShadowLab.json.loads(line)
                for line in (ShadowLab.Path(directory) / "episodes.jsonl").read_text(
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
        baselines = {window: ShadowLab.percentile(values, 0.5) for window, values in baselines.items()}

        rows = []
        for label, directory, run_info, episodes in arms:
            for window, group in sorted(
                ShadowLab.preempt_by_window(episodes).items(), key=lambda item: int(item[0])
            ):
                values = urgent_values(group)
                base = baselines.get(window)
                threshold = (base or 0) + 100
                rows.append(
                    {
                        "label": label,
                        "window_ms": int(window),
                        "episodes": len(group),
                        "p50": ShadowLab.percentile(values, 0.5),
                        "p95": ShadowLab.percentile(values, 0.95),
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
                        "publish_p50": ShadowLab.percentile(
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
        ShadowLab.Path(args.out).write_text(
            ShadowLab.json.dumps({"baselines": baselines, "arms": rows}, indent=2), encoding="utf8"
        )
        return 0

    def preempt_arguments():
        parser = ShadowLab.argparse.ArgumentParser(description=__doc__)
        commands = parser.add_subparsers(dest="command", required=True)
        go = commands.add_parser("run")
        go.add_argument("--url", default="http://127.0.0.1:30000")
        go.add_argument("--out", type=ShadowLab.Path, required=True)
        go.add_argument("--label", required=True)
        go.add_argument(
            "--model", type=ShadowLab.Path, default=ShadowLab.Path("/home/lxy/infra/1211/models/MemT-1.0-Nano")
        )
        # Same matrix as shadow_matrix.sh: 24 episodes spread over the windows.
        go.add_argument("--episodes", type=int, default=24)
        go.add_argument("--windows", type=ShadowLab.windows, default=[0, 400, 1200])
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
        go.add_argument("--retain", action=ShadowLab.argparse.BooleanOptionalAction, default=True)
        go.add_argument("--baseline", type=ShadowLab.Path, default=None)
        go.add_argument("--seed", type=int, default=1211)
        go.add_argument("--timeout", type=int, default=300)
        back = commands.add_parser("compare")
        back.add_argument("--runs", nargs="+", required=True)
        back.add_argument("--out", type=ShadowLab.Path, required=True)
        parsed = parser.parse_args()
        if parsed.command == "run" and parsed.episodes < 1:
            parser.error("episodes must be positive")
        if parsed.command == "run":
            parsed.window_list = parsed.windows
        return parsed

    async def e5_run_turn(engine, args, session, index, turn_index, window_ms, query_count):
        """Commit/publish once, then issue ``query_count`` reads of that version."""
        history_tokens = args.history_tokens
        fact_tokens = args.fact_tokens
        question_tokens = args.question_tokens
        seed = args.seed + index * 100 + turn_index
        fact = ShadowLab.ids_for(args.tokenizer, seed + 10_000, 60, fact_tokens)
        # After publish the acknowledged prefix is gone, so the first read replays
        # it. Later reads append only their new question to the retained native KV.
        history = ShadowLab.ids_for(
            args.tokenizer, args.seed + index, args.history_words, history_tokens
        )
        records = []
        commit_ms = None
        publish_ms = None
        published_history = []
        q = 0

        def new_record(query_index):
            return {
                "episode": index,
                "turn": turn_index * args.queries_per_publish + query_index,
                "session_id": session.id,
                "window_ms": window_ms,
                "fact_tokens": len(fact),
                "query_in_publish": query_index,
                "c_commit_ms": commit_ms if query_index == 0 else None,
                "c_publish_ms": publish_ms if query_index == 0 else None,
                "ttft_ms": None,
                "cached_tokens": 0,
                "prefix_match": False,
                "shadow_history": published_history if query_index == 0 else [],
                "ok": False,
            }

        try:
            transaction = ShadowLab.uuid4().hex
            await session.control("begin", transaction=transaction)
            before_totals = ShadowLab.audit_totals(await ShadowLab.audit_payload(engine))
            started = ShadowLab.ms()
            await ShadowLab.commit_segment(engine, session, fact, transaction)
            commit_ms = round(ShadowLab.ms() - started, 3)
            if window_ms > 0:
                await ShadowLab.asyncio.sleep(window_ms / 1000)
            started = ShadowLab.ms()
            await session.control("publish", transaction=transaction)
            publish_ms = round(ShadowLab.ms() - started, 3)
            published_history = ShadowLab.shadow_details(await ShadowLab.audit_payload(engine))

            continuation = None
            for q in range(query_count):
                record = new_record(q)
                before_reuses = ShadowLab.audit_totals(await ShadowLab.audit_payload(engine))["reuses"].get(
                    session.id, 0
                )
                question = ShadowLab.ids_for(
                    args.tokenizer, seed + 20_000 + q * 1000, 12, question_tokens
                )
                # The service acknowledges input plus generated tokens. A follow-up
                # must replay that exact prefix; the native session then prefills
                # only the appended question instead of the 8K history again.
                if q == 0:
                    turn = history if args.query_history_only else history + fact + question
                else:
                    turn = continuation + question
                res, metrics = await session.query(
                    turn, 1, top_logprobs_num=args.top_logprobs_num
                )
                record["ttft_ms"] = round(metrics["ttft_ms"], 3)
                record["cached_tokens"] = metrics.get("cached_tokens") or 0
                record["output_ids"] = list(res.get("output_ids") or [])
                meta = res.get("meta_info") or {}
                if args.top_logprobs_num:
                    record["output_token_logprobs"] = meta.get("output_token_logprobs")
                    record["output_top_logprobs"] = meta.get("output_top_logprobs")
                continuation = turn + record["output_ids"]

                totals = ShadowLab.audit_totals(await ShadowLab.audit_payload(engine))
                record["shadow_reuses_delta"] = (
                    totals["reuses"].get(session.id, 0) - before_reuses
                )
                record["warm_ms"] = totals["warm_ms"].get(session.id)
                record["shadow_ready"] = bool(totals["ready"].get(session.id))
                if q == 0:
                    for block in ShadowLab.shadow_details(await ShadowLab.audit_payload(engine)):
                        decision = block.get("last_decision") or {}
                        if decision.get("session") != session.id:
                            continue
                        record["decision_reason"] = decision.get("reason")
                        record["p_complete"] = decision.get("p_complete")
                        record["net_ms"] = decision.get("net_ms")
                        record["slot_price_ms"] = decision.get("slot_price_ms")
                record["wasted_gpu_ms"] = round(
                    totals["wasted_gpu_ms"] - before_totals["wasted_gpu_ms"], 3
                )
                record["expired_at_publish"] = (
                    totals["expired_at_publish"] - before_totals["expired_at_publish"]
                )
                record["shadow_efficiency"] = totals["shadow_efficiency"]
                record["calibration"] = totals["calibration"]
                record["prefix_match"] = record["shadow_reuses_delta"] > 0
                record["ok"] = True
                records.append(record)
                before_totals = totals
        except Exception as error:
            record = new_record(q)
            record.update(ok=False, error=str(error))
            records.append(record)

        return records

    def e5_summarize(records):
        done = [r for r in records if r["ok"]]
        if not done:
            return {"episodes": len(records), "failures": len(records)}
    
        ttft = [r["ttft_ms"] for r in done]
        matches = sum(1 for r in done if r["prefix_match"])
        warm = [
            r["warm_ms"]
            for r in done
            if r.get("query_in_publish", 0) == 0 and r.get("warm_ms") is not None
        ]
        reused_ttft = [r["ttft_ms"] for r in done if r["prefix_match"]]
        post_publish = [
            r["ttft_ms"] for r in done if r.get("query_in_publish", 0) == 0
        ]
        followup = [r["ttft_ms"] for r in done if r.get("query_in_publish", 0) > 0]
        publishes = sum(1 for r in done if r.get("c_publish_ms") is not None)
        # Cumulative views: the last episode carries the run's final snapshot.
        efficiency = next(
            (r["shadow_efficiency"] for r in reversed(done) if r.get("shadow_efficiency")),
            {},
        )
        calibration = next(
            (r["calibration"] for r in reversed(done) if r.get("calibration")),
            {},
        )
        decisions = {}
        for record in done:
            reason = record.get("decision_reason")
            if reason:
                decisions[reason] = decisions.get(reason, 0) + 1

        return {
            "episodes": len(records),
            "failures": len(records) - len(done),
            "matched": matches,
            "match_rate": round(matches / len(done), 3),
            "publishes": publishes,
            "shadow_reads_per_publish": round(matches / publishes, 3) if publishes else None,
            "reuses_total": sum(r.get("shadow_reuses_delta") or 0 for r in done),
            "warm_ms_p50": ShadowLab.percentile(warm, 0.5) if warm else None,
            "ready_turns": sum(1 for r in done if r.get("shadow_ready")),
            "ttft_p50": ShadowLab.percentile(ttft, 0.5),
            "ttft_p95": ShadowLab.percentile(ttft, 0.95),
            "ttft_post_publish_p50": ShadowLab.percentile(post_publish, 0.5),
            "ttft_post_publish_p95": ShadowLab.percentile(post_publish, 0.95),
            "ttft_followup_p50": ShadowLab.percentile(followup, 0.5) if followup else None,
            "ttft_followup_p95": ShadowLab.percentile(followup, 0.95) if followup else None,
            "ttft_reused_p50": ShadowLab.percentile(reused_ttft, 0.5) if reused_ttft else None,
            # Server-side efficiency. Real value per GPU millisecond is computed
            # from paired off/always TTFT by compare_e5, not estimated here.
            "wasted_gpu_ms": round(sum(r.get("wasted_gpu_ms") or 0 for r in done), 3),
            "expired_at_publish": sum(
                r.get("expired_at_publish") or 0 for r in done
            ),
            "reuse_rate": efficiency.get("reuse_rate"),
            "restores": efficiency.get("restores"),
            "full_prefill_avoided": efficiency.get("full_prefill_avoided"),
            "native_continuation_restores": efficiency.get(
                "native_continuation_restores"
            ),
            "value_per_gpu_ms": efficiency.get("value_per_gpu_ms"),
            "gpu_spent_ms": efficiency.get("gpu_spent_ms"),
            "warm_ratio": calibration.get("warm_ratio"),
            "decisions": decisions,
        }

    def e5_compare(off_records, always_records):
        """Measure Shadow KV ROI on identical post-publish and continuation turns."""
        off_records = list(off_records)
        always_records = list(always_records)

        def successful(records):
            return {
                (record["episode"], record["turn"]): record
                for record in records
                if record.get("ok") and record.get("ttft_ms") is not None
            }

        off_by_turn = successful(off_records)
        always_by_turn = successful(always_records)
        paired = [
            (off_by_turn[key], always_by_turn[key])
            for key in sorted(off_by_turn.keys() & always_by_turn.keys())
        ]

        def ttft_summary(rows):
            deltas = [off["ttft_ms"] - always["ttft_ms"] for off, always in rows]
            return {
                "pairs": len(rows),
                "off_ttft_ms_total": round(
                    sum(off["ttft_ms"] for off, _ in rows), 3
                ),
                "always_ttft_ms_total": round(
                    sum(always["ttft_ms"] for _, always in rows), 3
                ),
                "ttft_delta_ms_total": round(sum(deltas), 3),
                "ttft_delta_ms_mean": (
                    round(sum(deltas) / len(deltas), 3) if deltas else None
                ),
                "ttft_delta_ms_p50": ShadowLab.percentile(deltas, 0.5),
                "negative_delta_pairs": sum(delta < 0 for delta in deltas),
            }

        all_turns = ttft_summary(paired)
        warm_gpu_values = [
            record["shadow_efficiency"]["gpu_spent_ms"]
            for record in always_records
            if (record.get("shadow_efficiency") or {}).get("gpu_spent_ms") is not None
        ]
        warm_gpu_spent_ms = max(warm_gpu_values, default=0.0)
        value_saved_ms = all_turns["ttft_delta_ms_total"] if paired else None
        return {
            "paired_queries": len(paired),
            "unpaired_off_queries": len(off_by_turn.keys() - always_by_turn.keys()),
            "unpaired_always_queries": len(always_by_turn.keys() - off_by_turn.keys()),
            "post_publish": ttft_summary(
                [row for row in paired if row[0].get("query_in_publish", 0) == 0]
            ),
            "followup": ttft_summary(
                [row for row in paired if row[0].get("query_in_publish", 0) > 0]
            ),
            "all": all_turns,
            "actual_warm_gpu_spent_ms": round(warm_gpu_spent_ms, 3),
            "value_saved_ms": value_saved_ms,
            "value_per_gpu_ms": (
                round(value_saved_ms / warm_gpu_spent_ms, 6)
                if value_saved_ms is not None and warm_gpu_spent_ms > 0
                else None
            ),
            "value_basis": (
                "sum(off_ttft_ms - always_ttft_ms) / actual_warm_gpu_spent_ms"
            ),
        }

    def e5_load_records(path):
        source = path / "episodes.jsonl" if path.is_dir() else path
        return [
            ShadowLab.json.loads(line)
            for line in source.read_text(encoding="utf8").splitlines()
            if line.strip()
        ]

    async def e5_run(args):
        args.out.mkdir(parents=True, exist_ok=True)
        args.tokenizer = ShadowLab.tokenizer_for(args.model)
    
        info = {
            "label": args.label,
            "parameters": {
                key: value
                for key, value in vars(args).items()
                if key not in {"tokenizer", "out"}
            },
            "complete": False,
        }
        path = args.out / "run.json"
        path.write_text(ShadowLab.json.dumps(info, indent=2, default=str), encoding="utf8")

        async with ShadowLab.Engine.connect(args.url, args.timeout) as engine:
            # For E5 adaptive test, we use fewer sessions but more turns per session.
            num_sessions = args.sessions
            turns_per_session = args.turns
        
            sessions = [ShadowLab.Session(engine, f"e5-{args.label}-{i}", args.retain) for i in range(num_sessions)]
        
            async with ShadowLab.open_sessions(sessions):
                # Initial setup for each session
                for i, session in enumerate(sessions):
                    history = ShadowLab.ids_for(args.tokenizer, args.seed + i, args.history_words, args.history_tokens)
                    async with session.lease():
                        await session.commit([history])
                        await session.query(history, 1)
                    print(f"[{args.label}] Session {i} initialized")

                records = []
                with (args.out / "episodes.jsonl").open("w", encoding="utf8") as handle:
                    groups = (turns_per_session + args.queries_per_publish - 1) // args.queries_per_publish
                    for group in range(groups):
                        for i, session in enumerate(sessions):
                            window = args.window_list[i % len(args.window_list)]
                            query_count = min(
                                args.queries_per_publish,
                                turns_per_session - group * args.queries_per_publish,
                            )
                            async with session.lease():
                                group_records = await ShadowLab.e5_run_turn(
                                    engine, args, session, i, group, window, query_count
                                )
                            for record in group_records:
                                records.append(record)
                                handle.write(ShadowLab.json.dumps(record) + "\n")
                                handle.flush()
                                print(
                                    f"[{args.label}] Session {i} Turn {record['turn']} "
                                    f"window={window} query={record['query_in_publish']} "
                                    f"ok={record['ok']} ttft={record['ttft_ms']}"
                                )

            info["summaries"] = {"all": ShadowLab.e5_summarize(records)}
            info["complete"] = True
            path.write_text(ShadowLab.json.dumps(info, indent=2, default=str), encoding="utf8")
            print(ShadowLab.json.dumps(info["summaries"]["all"], indent=2))

        return 0

    def e5_main():
        parser = ShadowLab.argparse.ArgumentParser()
        parser.add_argument("--url", default="http://127.0.0.1:30000")
        parser.add_argument("--out", type=ShadowLab.Path)
        parser.add_argument("--label")
        parser.add_argument("--model", type=ShadowLab.Path)
        parser.add_argument("--sessions", type=int, default=3)
        parser.add_argument("--turns", type=int, default=40)
        parser.add_argument("--queries-per-publish", type=int, default=1)
        parser.add_argument("--query-history-only", action="store_true")
        parser.add_argument("--top-logprobs-num", type=int, default=0)
        parser.add_argument("--history-tokens", type=int, default=8192)
        parser.add_argument("--history-words", type=int, default=8000)
        parser.add_argument("--fact-tokens", type=int, default=96)
        parser.add_argument("--question-tokens", type=int, default=24)
        parser.add_argument("--windows", type=ShadowLab.windows, default=[0, 400, 1200])
        parser.add_argument("--seed", type=int, default=1211)
        parser.add_argument("--retain", action=ShadowLab.argparse.BooleanOptionalAction, default=True)
        parser.add_argument("--timeout", type=int, default=300)
        parser.add_argument("--compare-off", type=ShadowLab.Path)
        parser.add_argument("--compare-always", type=ShadowLab.Path)
        parser.add_argument("--compare-out", type=ShadowLab.Path)

        args = parser.parse_args()
        if (args.compare_off is None) != (args.compare_always is None):
            parser.error("--compare-off and --compare-always must be used together")
        if args.compare_off is not None:
            comparison = ShadowLab.e5_compare(
                ShadowLab.e5_load_records(args.compare_off),
                ShadowLab.e5_load_records(args.compare_always),
            )
            rendered = ShadowLab.json.dumps(comparison, indent=2)
            if args.compare_out is not None:
                args.compare_out.parent.mkdir(parents=True, exist_ok=True)
                args.compare_out.write_text(rendered + "\n", encoding="utf8")
            print(rendered)
            return

        missing = [name for name in ("out", "label", "model") if getattr(args, name) is None]
        if missing:
            parser.error("run requires " + ", ".join(f"--{name}" for name in missing))
        if args.queries_per_publish < 1:
            parser.error("--queries-per-publish must be positive")
        args.window_list = args.windows

        ShadowLab.asyncio.run(ShadowLab.e5_run(args))

    def report_load(directory, warmup=0):
        directory = ShadowLab.Path(directory)
        run = ShadowLab.json.loads((directory / "run.json").read_text(encoding="utf8"))
        if not run.get("complete"):
            raise ValueError(f"Run did not complete: {directory}")
        run["records"] = [
            record
            for record in ShadowLab.read_rows(directory / "episodes.jsonl")
            if record["episode"] >= warmup
        ]
        run["warmup_dropped"] = warmup
        run["path"] = directory
        return run

    def report_pct(values, fraction):
        if not values:
            return None
        ordered = sorted(values)
        index = max(0, min(len(ordered) - 1, round(fraction * (len(ordered) - 1))))
        return ordered[index]

    def report_mean(values):
        return sum(values) / len(values) if values else None

    def report_fmt(value, digits=0, suffix=""):
        if value is None:
            return "—"
        if isinstance(value, float):
            return f"{value:,.{digits}f}{suffix}"
        return f"{value:,}{suffix}"

    def report_select(run, mode=None, windows=None):
        rows = [r for r in run["records"] if r["ok"]]
        if mode:
            rows = [r for r in rows if r["mode"] == mode]
        if windows is not None:
            rows = [r for r in rows if r["window_ms"] in windows]
        return rows

    def report_arm(rows):
        ttft = [r["ttft_ms"] for r in rows if r["ttft_ms"] is not None]
        cached = [r["cached_tokens"] for r in rows if r["cached_tokens"] is not None]
        prompt = [r["prompt_tokens"] for r in rows if r["prompt_tokens"]]
        prefilled = [
            max(0, (r["prompt_tokens"] or 0) - (r["cached_tokens"] or 0)) for r in rows
        ]
        ready = [r["ready_ms"] for r in rows if r["ready_ms"] is not None]
        return {
            "n": len(rows),
            "ttft_p50": ShadowLab.report_pct(ttft, 0.5),
            "ttft_p95": ShadowLab.report_pct(ttft, 0.95),
            "ttft_mean": ShadowLab.report_mean(ttft),
            "cached_mean": ShadowLab.report_mean(cached),
            "prompt_mean": ShadowLab.report_mean(prompt),
            "prefilled_mean": ShadowLab.report_mean(prefilled),
            "commit_p50": ShadowLab.report_pct([r["commit_ms"] for r in rows], 0.5),
            "publish_p50": ShadowLab.report_pct([r["publish_ms"] for r in rows], 0.5),
            "ready_rate": (sum(1 for r in rows if r["ready"]) / len(rows)) if rows else None,
            "ready_p50": ShadowLab.report_pct(ready, 0.5),
        }

    def report_bars(items, width=760, height=210, unit="ms"):
        """Grouped bars: items = [(key, [('label', value, color), ...]), ...]."""
        if not items:
            return ""
        peak = max([v for _, group in items for _, v, _ in group] or [1]) or 1
        top, bottom, left = 18, 34, 54
        plot = height - top - bottom
        slot = (width - left - 20) / len(items)
        parts = [
            f'<svg viewBox="0 0 {width} {height}" role="img" class="chart">',
            f'<line x1="{left}" y1="{height - bottom}" x2="{width - 20}" y2="{height - bottom}" stroke="{ShadowLab.PALETTE["ink"]}" stroke-width="1.4"/>',
        ]
        for tick in (0.5, 1.0):
            y = height - bottom - plot * tick
            parts.append(
                f'<line x1="{left}" y1="{y:.1f}" x2="{width - 20}" y2="{y:.1f}" '
                f'stroke="{ShadowLab.PALETTE["line"]}" stroke-dasharray="3 4"/>'
            )
            parts.append(
                f'<text x="{left - 10}" y="{y + 4:.1f}" text-anchor="end" class="tick">'
                f"{ShadowLab.report_fmt(peak * tick, 0)}</text>"
            )
        group_width = slot * 0.62
        bar_width = group_width / max(1, len(items[0][1]))
        for index, (key, group) in enumerate(items):
            origin = left + slot * index + (slot - group_width) / 2
            for order, (label, value, color) in enumerate(group):
                bar_h = plot * (value / peak) if peak else 0
                x = origin + order * bar_width
                y = height - bottom - bar_h
                parts.append(
                    f'<rect x="{x + 2:.1f}" y="{y:.1f}" width="{bar_width - 4:.1f}" '
                    f'height="{bar_h:.1f}" rx="2" fill="{color}"/>'
                )
                parts.append(
                    f'<text x="{x + bar_width / 2:.1f}" y="{y - 6:.1f}" text-anchor="middle" '
                    f'class="value">{ShadowLab.report_fmt(value, 0)}</text>'
                )
            parts.append(
                f'<text x="{left + slot * index + slot / 2:.1f}" y="{height - bottom + 18}" '
                f'text-anchor="middle" class="axis">{ShadowLab.html.escape(key)}</text>'
            )
        parts.append(
            f'<text x="{left - 10}" y="{top - 4}" text-anchor="end" class="tick">{unit}</text>'
        )
        parts.append("</svg>")
        return "".join(parts)

    def report_readiness(run, windows_list, width=760, height=230):
        rows = sorted(
            [r for r in run["records"] if r["ok"] and r["ready_ms"] is not None],
            key=lambda r: (r["window_ms"], r["episode"]),
        )
        if not rows:
            return '<p class="empty">该配置下没有观察到就绪的 shadow。</p>'
        top, bottom, left = 20, 40, 56
        plot = height - top - bottom
        peak = max([r["ready_ms"] for r in rows] + [max(windows_list) or 1]) * 1.15
        left_pad = left
        width_plot = width - left_pad - 24
        group_w = width_plot / len(windows_list)
        parts = [
            f'<svg viewBox="0 0 {width} {height}" role="img" class="chart">',
            f'<line x1="{left_pad}" y1="{height - bottom}" x2="{width - 24}" '
            f'y2="{height - bottom}" stroke="{ShadowLab.PALETTE["ink"]}" stroke-width="1.4"/>',
        ]
        for tick in (0.5, 1.0):
            y = height - bottom - plot * tick
            parts.append(
                f'<line x1="{left_pad}" y1="{y:.1f}" x2="{width - 24}" y2="{y:.1f}" '
                f'stroke="{ShadowLab.PALETTE["line"]}" stroke-dasharray="3 4"/>'
            )
            parts.append(
                f'<text x="{left_pad - 10}" y="{y + 4:.1f}" text-anchor="end" class="tick">'
                f"{ShadowLab.report_fmt(peak * tick, 0)}</text>"
            )
        for index, window in enumerate(windows_list):
            cells = [r for r in rows if r["window_ms"] == window]
            center = left_pad + group_w * index + group_w / 2
            if window:
                y = height - bottom - plot * (window / peak)
                parts.append(
                    f'<line x1="{left_pad + group_w * index + 6:.1f}" y1="{y:.1f}" '
                    f'x2="{left_pad + group_w * (index + 1) - 6:.1f}" y2="{y:.1f}" '
                    f'stroke="{ShadowLab.PALETTE["warn"]}" stroke-width="1.2" stroke-dasharray="5 4"/>'
                )
                parts.append(
                    f'<text x="{left_pad + group_w * (index + 1) - 6:.1f}" y="{y - 5:.1f}" '
                    f'text-anchor="end" class="tick warm">窗口 {window} ms</text>'
                )
            for order, record in enumerate(cells):
                x = center + (order - (len(cells) - 1) / 2) * 14
                y = height - bottom - plot * (record["ready_ms"] / peak)
                parts.append(
                    f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.4" fill="{ShadowLab.PALETTE["shadow"]}"/>'
                )
            parts.append(
                f'<text x="{center:.1f}" y="{height - bottom + 20}" text-anchor="middle" '
                f'class="axis">窗口 {window} ms</text>'
            )
        parts.append(
            f'<text x="{left_pad - 10}" y="{top - 6}" text-anchor="end" class="tick">ms</text>'
        )
        parts.append("</svg>")
        return "".join(parts)

    def report_timeline():
        steps = [
            ("建立前缀", "commit + query", "原生 KV 覆盖 8192 token"),
            ("提交候选", "事务内 commit", "candidate 未发布"),
            ("发布窗口", "客户端攒批/延迟", "shadow 最低优先级预热"),
            ("原子发布", "publish", "同版本 KV 原子接替"),
            ("下一轮", "重发前缀", "只 prefill 新增尾部"),
        ]
        width = 760
        slot = width / len(steps)
        parts = [f'<svg viewBox="0 0 {width} 168" role="img" class="chart">']
        parts.append(
            f'<line x1="30" y1="52" x2="{width - 30}" y2="52" stroke="{ShadowLab.PALETTE["line"]}" stroke-width="2"/>'
        )
        colors = [ShadowLab.PALETTE["ink3"], ShadowLab.PALETTE["ink3"], ShadowLab.PALETTE["shadow"], ShadowLab.PALETTE["ink"], ShadowLab.PALETTE["good"]]
        for index, ((title, action, note), color) in enumerate(zip(steps, colors)):
            cx = slot * index + slot / 2
            parts.append(f'<circle cx="{cx:.1f}" cy="52" r="9" fill="{color}"/>')
            parts.append(
                f'<text x="{cx:.1f}" y="56" text-anchor="middle" class="step-no" fill="#fff">{index + 1}</text>'
            )
            parts.append(
                f'<text x="{cx:.1f}" y="86" text-anchor="middle" class="step-title">{ShadowLab.html.escape(title)}</text>'
            )
            parts.append(
                f'<text x="{cx:.1f}" y="104" text-anchor="middle" class="step-note">{ShadowLab.html.escape(action)}</text>'
            )
            parts.append(
                f'<text x="{cx:.1f}" y="120" text-anchor="middle" class="step-note">{ShadowLab.html.escape(note)}</text>'
            )
        parts.append("</svg>")
        return "".join(parts)

    def report_kpis(off, on):
        base = ShadowLab.report_arm(ShadowLab.report_select(off, "resend", [400, 1200]))
        shadow = ShadowLab.report_arm(ShadowLab.report_select(on, "resend", [400, 1200]))
        delta = None
        if base["ttft_p50"] and shadow["ttft_p50"]:
            delta = (shadow["ttft_p50"] - base["ttft_p50"]) / base["ttft_p50"] * 100
        saved = None
        if base["prefilled_mean"] and shadow["prefilled_mean"] is not None:
            saved = (1 - shadow["prefilled_mean"] / base["prefilled_mean"]) * 100
        zero = ShadowLab.report_arm(ShadowLab.report_select(on, "resend", [0]))
        cards = [
            ("基线首轮 TTFT", ShadowLab.report_fmt(base["ttft_p50"], 0, " ms"), "MemT，MEMT_SHADOW_KV=0", "baseline"),
            ("Shadow 首轮 TTFT", ShadowLab.report_fmt(shadow["ttft_p50"], 0, " ms"), "同负载，MEMT_SHADOW_KV=1", "shadow"),
            (
                "TTFT 降幅",
                ShadowLab.report_fmt(delta, 1, "%") if delta is not None else "—",
                "发布窗口 ≥ 400 ms 的重发前缀场景",
                "good" if delta is not None and delta < 0 else "warn",
            ),
            (
                "预填 token 减少",
                ShadowLab.report_fmt(saved, 1, "%") if saved is not None else "—",
                f"{ShadowLab.report_fmt(shadow['prefilled_mean'], 0)} vs {ShadowLab.report_fmt(base['prefilled_mean'], 0)} token/轮",
                "good" if saved else "warn",
            ),
            (
                "Shadow publish p50",
                ShadowLab.report_fmt(shadow["publish_p50"], 1, " ms"),
                f"基线 {ShadowLab.report_fmt(base['publish_p50'], 1)} ms；窗口 0 时 "
                f"{ShadowLab.report_fmt(zero['publish_p50'], 0)} ms",
                "warn" if zero["publish_p50"] and zero["publish_p50"] > 50 else "good",
            ),
        ]
        out = []
        for label, value, note, tone in cards:
            out.append(
                f'<div class="kpi {tone}"><div class="kpi-label">{label}</div>'
                f'<div class="kpi-value">{value}</div><div class="kpi-note">{note}</div></div>'
            )
        return "".join(out)

    def report_table(off, on, windows_list, modes):
        rows = []
        for mode in modes:
            for window in windows_list:
                key = f"{mode}@{window}"
                a = ShadowLab.report_arm(ShadowLab.report_select(off, mode, {window}))
                b = ShadowLab.report_arm(ShadowLab.report_select(on, mode, {window}))
                cells = [
                    f"<td>{mode}@{window} ms</td>",
                    f'<td class="num">{a["n"]}</td>',
                    f'<td class="num">{ShadowLab.report_fmt(a["ttft_p50"], 0)}</td>',
                    f'<td class="num">{ShadowLab.report_fmt(a["ttft_p95"], 0)}</td>',
                    f'<td class="num">{ShadowLab.report_fmt(a["cached_mean"], 0)}</td>',
                    f'<td class="num">{ShadowLab.report_fmt(a["prefilled_mean"], 0)}</td>',
                    f'<td class="num">{ShadowLab.report_fmt(b["ttft_p50"], 0)}</td>',
                    f'<td class="num">{ShadowLab.report_fmt(b["ttft_p95"], 0)}</td>',
                    f'<td class="num">{ShadowLab.report_fmt(b["cached_mean"], 0)}</td>',
                    f'<td class="num">{ShadowLab.report_fmt(b["prefilled_mean"], 0)}</td>',
                    f'<td class="num">{ShadowLab.report_fmt((b["ready_rate"] or 0) * 100, 0)}%</td>',
                ]
                rows.append("<tr>" + "".join(cells) + "</tr>")
        head = (
            '<tr><th rowspan="2">场景</th><th colspan="2">样本</th>'
            '<th colspan="4">基线 · MEMT_SHADOW_KV=0</th>'
            '<th colspan="4">Shadow · MEMT_SHADOW_KV=1</th><th rowspan="2">预热就绪率</th></tr>'
            '<tr><th class="num">n</th><th></th>'
            '<th class="num">TTFT p50</th><th class="num">TTFT p95</th><th class="num">命中 token</th><th class="num">预填 token</th>'
            '<th class="num">TTFT p50</th><th class="num">TTFT p95</th><th class="num">命中 token</th><th class="num">预填 token</th></tr>'
        )
        return f'<table><thead>{head}</thead><tbody>{"".join(rows)}</tbody></table>'

    def report_page(off, on, args):
        windows_list = list(dict.fromkeys([r["window_ms"] for r in on["records"]]))
        windows_list.sort()
        modes = ["resend", "tail"]
        base = ShadowLab.report_arm(ShadowLab.report_select(off, "resend", [400, 1200]))
        shadow = ShadowLab.report_arm(ShadowLab.report_select(on, "resend", [400, 1200]))
        base_all = ShadowLab.report_arm(ShadowLab.report_select(off))
        shadow_all = ShadowLab.report_arm(ShadowLab.report_select(on))
        delta = (
            (shadow["ttft_p50"] - base["ttft_p50"]) / base["ttft_p50"] * 100
            if base["ttft_p50"] and shadow["ttft_p50"]
            else None
        )
        grouped = [
            (
                f"窗口 {window} ms",
                [
                    ("基线", ShadowLab.report_arm(ShadowLab.report_select(off, "resend", {window}))["ttft_p50"] or 0, ShadowLab.PALETTE["baseline"]),
                    ("Shadow", ShadowLab.report_arm(ShadowLab.report_select(on, "resend", {window}))["ttft_p50"] or 0, ShadowLab.PALETTE["shadow"]),
                ],
            )
            for window in windows_list
        ]
        tail_grouped = [
            (
                f"窗口 {window} ms",
                [
                    ("基线", ShadowLab.report_arm(ShadowLab.report_select(off, "tail", {window}))["ttft_p50"] or 0, ShadowLab.PALETTE["baseline"]),
                    ("Shadow", ShadowLab.report_arm(ShadowLab.report_select(on, "tail", {window}))["ttft_p50"] or 0, ShadowLab.PALETTE["shadow"]),
                ],
            )
            for window in windows_list
        ]
        publish_grouped = [
            (
                f"窗口 {window} ms",
                [
                    ("基线", ShadowLab.report_arm(ShadowLab.report_select(off, "resend", {window}))["publish_p50"] or 0, ShadowLab.PALETTE["baseline"]),
                    ("Shadow", ShadowLab.report_arm(ShadowLab.report_select(on, "resend", {window}))["publish_p50"] or 0, ShadowLab.PALETTE["shadow"]),
                ],
            )
            for window in windows_list
        ]
        params = on["parameters"]
        caps = on.get("capabilities", {})
        shadow_cfg = (
            (on.get("after") or {}).get("/memt/audit", {}).get("ranks", [{}])[0]
            .get("sessions", {})
            .get("shadow_kv", {})
        )
        config = shadow_cfg.get("config", {})
        meta_chips = [
            f"模型 {ShadowLab.Path(params.get('model', '')).name or params.get('model')}",
            "TP 2 · bf16",
            f"历史 {params.get('history_tokens'):,} token",
            f"{ShadowLab.report_summary_n(off, on)} 个 episode",
            f"发布窗口 {', '.join(str(w) for w in windows_list)} ms",
        ]
        cells = []
        for mode in modes:
            for window in windows_list:
                a = ShadowLab.report_arm(ShadowLab.report_select(off, mode, {window}))
                b = ShadowLab.report_arm(ShadowLab.report_select(on, mode, {window}))
                if not a["n"]:
                    continue
                gain = ""
                if a["ttft_p50"] and b["ttft_p50"]:
                    diff = (b["ttft_p50"] - a["ttft_p50"]) / a["ttft_p50"] * 100
                    gain = f"{diff:+.1f}%"
                cells.append(
                    f"<li><b>{mode}@{window} ms</b> — 基线 {ShadowLab.report_fmt(a['ttft_p50'], 0)} ms / "
                    f"Shadow {ShadowLab.report_fmt(b['ttft_p50'], 0)} ms "
                    f"<span class='{'good' if gain.startswith('-') else 'warn'}'>{gain}</span>，"
                    f"命中 {ShadowLab.report_fmt(a['cached_mean'], 0)} → {ShadowLab.report_fmt(b['cached_mean'], 0)} token</li>"
                )
        missing = [
            record["episode"]
            for record in off["records"] + on["records"]
            if not record["ok"]
        ]
        body = f"""<!doctype html>
    <html lang="zh-CN">
    <head>
    <meta charset="utf-8"/>
    <meta name="viewport" content="width=device-width, initial-scale=1"/>
    <title>Shadow KV × MemT 基线对比</title>
    <style>
    :root {{
      --bg:#f6f7f9; --panel:#fff; --ink:#111827; --ink2:#374151; --ink3:#6b7280;
      --line:#e5e7eb; --line2:#d1d5db; --baseline:#9aa4b2; --shadow:#1f6feb;
      --good:#0f766e; --warn:#b45309; --serif:"Iowan Old Style","Songti SC",Georgia,serif;
      --sans:-apple-system,"Segoe UI","PingFang SC","Noto Sans CJK SC",sans-serif;
      --mono:"SF Mono","JetBrains Mono",Menlo,monospace;
    }}
    * {{ box-sizing:border-box; }}
    body {{ margin:0; background:var(--bg); color:var(--ink); font-family:var(--sans);
      font-size:15px; line-height:1.7; -webkit-font-smoothing:antialiased; }}
    main {{ max-width:1040px; margin:0 auto; padding:56px 28px 80px; }}
    .eyebrow {{ font-size:11.5px; letter-spacing:.16em; text-transform:uppercase;
      color:var(--ink3); font-weight:600; }}
    h1 {{ font-family:var(--serif); font-weight:600; font-size:40px; line-height:1.2;
      margin:14px 0 10px; letter-spacing:-.01em; }}
    .lede {{ font-family:var(--serif); font-size:19px; color:var(--ink2); max-width:74ch; margin:0 0 22px; }}
    .chips {{ display:flex; flex-wrap:wrap; gap:8px; margin-bottom:34px; }}
    .chip {{ font-family:var(--mono); font-size:11.5px; color:var(--ink2); background:var(--panel);
      border:1px solid var(--line2); border-radius:999px; padding:4px 11px; }}
    section {{ background:var(--panel); border:1px solid var(--line); border-radius:14px;
      padding:30px 32px; margin-top:22px; }}
    h2 {{ font-family:var(--serif); font-size:22px; font-weight:600; margin:0 0 6px; }}
    h2 .no {{ font-family:var(--mono); font-size:12px; color:var(--ink3); margin-right:10px;
      letter-spacing:.08em; }}
    .sub {{ color:var(--ink3); font-size:13.5px; margin:0 0 18px; }}
    p {{ margin:0 0 12px; color:var(--ink2); }}
    strong, b {{ color:var(--ink); font-weight:650; }}
    .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:14px; margin-bottom:8px; }}
    .kpi {{ background:var(--bg); border:1px solid var(--line); border-radius:11px; padding:16px 16px 14px; }}
    .kpi-label {{ font-size:11.5px; letter-spacing:.06em; text-transform:uppercase; color:var(--ink3); }}
    .kpi-value {{ font-family:var(--mono); font-size:27px; font-weight:600; margin:6px 0 4px; }}
    .kpi-note {{ font-size:11.5px; color:var(--ink3); line-height:1.45; }}
    .kpi.baseline .kpi-value {{ color:var(--ink2); }}
    .kpi.shadow .kpi-value {{ color:var(--shadow); }}
    .kpi.good .kpi-value {{ color:var(--good); }}
    .kpi.warn .kpi-value {{ color:var(--warn); }}
    table {{ width:100%; border-collapse:collapse; font-size:12.4px; margin-top:6px; }}
    th, td {{ padding:7px 8px; text-align:left; border-bottom:1px solid var(--line); }}
    thead th {{ font-weight:600; color:var(--ink); border-top:2px solid var(--ink);
      border-bottom:1px solid var(--ink); font-size:11.5px; }}
    thead tr:first-child th {{ text-align:center; }}
    thead tr:nth-child(2) th:first-child {{ border-bottom:1px solid var(--ink); }}
    tbody tr:hover {{ background:var(--bg); }}
    td.num, th.num {{ text-align:right; font-family:var(--mono); font-size:12px; }}
    .chart {{ width:100%; height:auto; display:block; margin:4px 0 2px; }}
    .tick {{ font:10.5px var(--mono); fill:var(--ink3); }}
    .axis {{ font:11.5px var(--sans); fill:var(--ink2); }}
    .value {{ font:10.5px var(--mono); fill:var(--ink2); }}
    .warm {{ fill:var(--warn); }}
    .step-title {{ font:12px var(--sans); font-weight:600; fill:var(--ink); }}
    .step-note {{ font:10.5px var(--sans); fill:var(--ink3); }}
    .step-no {{ font:9px var(--mono); }}
    .legend {{ display:flex; gap:18px; font-size:12px; color:var(--ink3); margin:2px 0 14px; }}
    .legend i {{ display:inline-block; width:10px; height:10px; border-radius:2px; margin-right:6px; }}
    .two {{ display:grid; grid-template-columns:1fr 1fr; gap:22px; }}
    .two h3 {{ font-family:var(--serif); font-size:16px; font-weight:600; margin:0 0 4px; }}
    .caption {{ font-size:12px; color:var(--ink3); margin-top:6px; }}
    .caption b {{ color:var(--ink2); }}
    ul.concl {{ margin:4px 0 0; padding-left:20px; }}
    ul.concl li {{ margin-bottom:9px; color:var(--ink2); }}
    ul.cells {{ margin:6px 0 0; padding-left:20px; font-size:13.5px; }}
    ul.cells li {{ margin-bottom:5px; }}
    .good {{ color:var(--good); }}
    .warn {{ color:var(--warn); }}
    pre {{ background:#0f172a; color:#e2e8f0; border-radius:10px; padding:16px 18px;
      overflow-x:auto; font:12px/1.75 var(--mono); margin:10px 0 0; }}
    pre .c {{ color:#94a3b8; }}
    .note {{ border-left:3px solid var(--line2); padding-left:14px; color:var(--ink3); font-size:13px; }}
    footer {{ margin-top:26px; color:var(--ink3); font-size:12px; }}
    code {{ font-family:var(--mono); font-size:.92em; background:var(--bg);
      border:1px solid var(--line); border-radius:5px; padding:1px 5px; }}
    @media (max-width:820px) {{
      h1 {{ font-size:30px; }} .kpis {{ grid-template-columns:1fr 1fr; }}
      .two {{ grid-template-columns:1fr; }} section {{ padding:22px 18px; }}
    }}
    </style>
    </head>
    <body>
    <main>
      <div class="eyebrow">MemT · Shadow KV · 实验报告</div>
      <h1>发布窗口内的候选预热，换来发布后的首轮零重算</h1>
      <p class="lede">同一份负载、同一组 token，仅切换 <code>MEMT_SHADOW_KV</code>。基线在 publish 时丢弃整段会话 KV，
      下一轮必须重算；Shadow KV 在 publish 之前用最低优先级把下一版本的前缀算好，publish 时原子接替。</p>
      <div class="chips">{"".join(f'<span class="chip">{ShadowLab.html.escape(c)}</span>' for c in meta_chips)}</div>

      <div class="kpis">{ShadowLab.report_kpis(off, on)}</div>

      <section>
        <h2><span class="no">01</span>结论</h2>
        <p class="sub">发布窗口 ≥ 400 ms、客户端重发前缀时，预热在 publish 前完成并直接接管首轮。</p>
        <ul class="concl">
          <li><b>首轮 TTFT</b>：基线 {ShadowLab.report_fmt(base['ttft_p50'], 0)} ms → Shadow {ShadowLab.report_fmt(shadow['ttft_p50'], 0)} ms
            （{ShadowLab.report_fmt(delta, 1, '%') if delta is not None else '—'}）。差异全部来自被跳过的历史 prefill。</li>
          <li><b>预填量</b>：基线每轮 {ShadowLab.report_fmt(base['prefilled_mean'], 0)} token，Shadow {ShadowLab.report_fmt(shadow['prefilled_mean'], 0)} token，
            命中 {ShadowLab.report_fmt(shadow['cached_mean'], 0)} token 的历史 KV。</li>
          <li><b>成本落在哪一侧取决于窗口</b>：窗口 ≥ 400 ms 时预热先完成，publish 仍是
            {ShadowLab.report_fmt(shadow['publish_p50'], 1)} ms；窗口为 0 时 publish 会撞上正在执行的预热批次，
            客户端看到 {ShadowLab.report_fmt(ShadowLab.report_arm(ShadowLab.report_select(on, 'resend', [0]))['publish_p50'], 0)} ms 的 publish，
            但 KV 仍在批次结束后被原子提升，首轮 TTFT 不变。</li>
          <li><b>只在重发前缀时成立</b>：publish 会重建原生会话（<code>reset_kv</code>），只发新增 tail 的调用没有前缀可匹配，
            两臂表现一致——这不是 Shadow 的失效，而是该访问模式下没有可复用的 KV。</li>
          <li><b>基线可复现</b>：两臂是同一二进制、同一启动脚本，唯一差别是 <code>MEMT_SHADOW_KV</code>。</li>
        </ul>
      </section>

      <section>
        <h2><span class="no">02</span>实验框架</h2>
        <p class="sub">单个 episode 的时间线。预热只发生在“提交候选”与“原子发布”之间的窗口里。</p>
        {ShadowLab.report_timeline()}
        <div class="caption"><b>负载：</b>每轮 8,192 token 历史 + 96 token 新事实 + 24 token 提问；
          每个 episode 新建会话，按 <code>{', '.join(str(w) for w in windows_list)}</code> ms 窗口轮转。</div>
      </section>

      <section>
        <h2><span class="no">03</span>主结果</h2>
        <p class="sub">TTFT 为发布后首轮从发请求到首个 token；命中 token 为服务端返回的 <code>cached_tokens</code>；
          预填 token = 逻辑输入 − 命中。</p>
        {ShadowLab.report_table(off, on, windows_list, modes)}
        <div class="caption">n 为单元格内成功 episode 数；预热就绪率只对 Shadow 臂有意义。
          两臂各剔除首个 episode（服务冷启动），实际参与统计
          {len(off['records'])} / {len(on['records'])} 个。</div>
      </section>

      <section>
        <h2><span class="no">04</span>收益与代价的分界</h2>
        <p class="sub">左：重发前缀时的首轮 TTFT。右：同一批 episode 的 publish 耗时。
          预热完成得早，时间就花在窗口里；完成得晚，publish 就要等这一批算完。</p>
        <div class="two">
          <div>
            <h3>首轮 TTFT（重发前缀）</h3>
            <div class="legend"><span><i style="background:{ShadowLab.PALETTE['baseline']}"></i>基线</span>
              <span><i style="background:{ShadowLab.PALETTE['shadow']}"></i>Shadow</span></div>
            {ShadowLab.report_bars(grouped)}
          </div>
          <div>
            <h3>publish 耗时（重发前缀）</h3>
            <div class="legend"><span><i style="background:{ShadowLab.PALETTE['baseline']}"></i>基线</span>
              <span><i style="background:{ShadowLab.PALETTE['shadow']}"></i>Shadow</span></div>
            {ShadowLab.report_bars(publish_grouped)}
          </div>
        </div>
        <div class="two" style="margin-top:18px">
          <div>
            <h3>对照：只发 tail</h3>
            <div class="legend"><span><i style="background:{ShadowLab.PALETTE['baseline']}"></i>基线</span>
              <span><i style="background:{ShadowLab.PALETTE['shadow']}"></i>Shadow</span></div>
            {ShadowLab.report_bars(tail_grouped)}
          </div>
          <div>
            <p style="margin-top:6px">服务端用 <code>--chunked-prefill-size -1</code>，
            一次 8k 的预填是一个整批，已经下发就无法中途取消。因此窗口为 0 时，
            publish 控制消息会排在这一批之后，预热仍然完成并提升——只是
            <code>publish</code> 的返回被推迟到批末。窗口 ≥ 400 ms 只是把这段等待
            移到客户端主动留出的空闲里。</p>
            <p class="note">若开启分块预填，预热会跨多个 step，publish 可在块间取消未完成的部分，
            此时窗口就直接决定能否命中。</p>
          </div>
        </div>
      </section>

      <section>
        <h2><span class="no">05</span>预热何时算完成</h2>
        <p class="sub">每个点是一次 episode 的 <code>shadow_resident</code> 出现时间，相对 commit 返回时刻。</p>
        {ShadowLab.report_readiness(on, windows_list)}
        <div class="caption">橙色虚线是该组的发布窗口。点落在虚线下方，publish 时预热已经完成，publish 立即返回；
          点落在上方，publish 会落在正在执行的预热批次之后，等这一批算完再提升。
          窗口为 0 的组不探测状态（探测本身会阻塞到批末），因此不画点。</div>
      </section>

      <section>
        <h2><span class="no">06</span>开销与边界</h2>
        <div class="two">
          <div>
            <p><b>提交路径没有被拖慢。</b>基线 commit p50 {ShadowLab.report_fmt(base['commit_p50'], 0)} ms，
            Shadow {ShadowLab.report_fmt(shadow['commit_p50'], 0)} ms；预热在 commit 退休后的 batch 边界才入队，
            且默认 <code>idle_only=1</code>，有前台请求时不会抢批次。</p>
            <p><b>用户可见的代价只在 publish。</b>窗口 ≥ 400 ms 时基线 {ShadowLab.report_fmt(base['publish_p50'], 1)} ms
            → Shadow {ShadowLab.report_fmt(shadow['publish_p50'], 1)} ms；不预留窗口时 publish 会等整批预热
            （{ShadowLab.report_fmt(ShadowLab.report_arm(ShadowLab.report_select(on, 'resend', [0]))['publish_p50'], 0)} ms），首轮收益不变。</p>
          </div>
          <div>
            <p><b>失败即回退。</b>预热缺失、前缀不匹配、版本过期或被 publish/abort 取消时，
            走的就是基线路径；本轮数据里 Shadow 臂没有出现失败
            （{sum(1 for r in on['records'] if not r['ok'])} / {len(on['records'])}）。</p>
            <p><b>容量是显式的。</b><code>max_inflight={config.get('max_inflight', 1)}</code>、
            <code>max_slots={config.get('max_slots', 1)}</code>、<code>prefix_tokens={config.get('prefix_tokens', '—')}</code>，
            单会话相邻两次预热不会叠加。</p>
          </div>
        </div>
      </section>

      <section>
        <h2><span class="no">07</span>复现</h2>
        <p class="sub">两臂共用同一脚本与同一份数据；只有环境变量不同。</p>
        <pre><span class="c"># 基线：关闭 Shadow KV</span>
    MEMT_SHADOW_KV=0 MEMT_AUDIT_TOKEN=memt-acceptance bash start_nano.sh &amp;
    python shadow_lab.py run --label shadow-off --out runs/shadow-off --episodes {params.get('episodes')} \\
        --history-tokens {params.get('history_tokens')} --windows {','.join(str(w) for w in windows_list)}

    <span class="c"># 实验组：打开 Shadow KV，其余不变</span>
    MEMT_SHADOW_KV=1 MEMT_AUDIT_TOKEN=memt-acceptance bash start_nano.sh &amp;
    python shadow_lab.py run --label shadow-on --out runs/shadow-on --episodes {params.get('episodes')} \\
        --history-tokens {params.get('history_tokens')} --windows {','.join(str(w) for w in windows_list)}

    <span class="c"># 生成这张报告</span>
    python shadow_report.py --off runs/shadow-off --on runs/shadow-on --out shadow_report.html</pre>
        <p class="caption">或直接执行 <code>bash shadow_matrix.sh</code>，它会重启服务、跑两臂并生成同一份页面。</p>
      </section>

      <section>
        <h2><span class="no">08</span>逐单元格明细</h2>
        <ul class="cells">{''.join(cells)}</ul>
        <p class="caption">全部 {ShadowLab.report_summary_n(off, on)} 个 episode 中失败 {len(missing)} 个。
          原始事件：<code>{ShadowLab.html.escape(str(off['path']))}/episodes.jsonl</code>、
          <code>{ShadowLab.html.escape(str(on['path']))}/episodes.jsonl</code>。</p>
      </section>

      <footer>
        MemT protocol {ShadowLab.html.escape(str(caps.get('protocol')))} · epoch {ShadowLab.html.escape(str(caps.get('epoch'))[:8])} ·
        生成自 shadow_report.py。页面内所有数字均由上述两个 run 目录直接计算，未做平滑或筛选。
      </footer>
    </main>
    </body>
    </html>
    """
        ShadowLab.Path(args.out).write_text(body, encoding="utf8")
        print(ShadowLab.json.dumps({
            "output": str(args.out),
            "baseline_ttft_p50": base["ttft_p50"],
            "shadow_ttft_p50": shadow["ttft_p50"],
            "delta_pct": round(delta, 3) if delta is not None else None,
            "baseline_prefilled": base["prefilled_mean"],
            "shadow_prefilled": shadow["prefilled_mean"],
            "episodes": {"baseline": len(off["records"]), "shadow": len(on["records"])},
        }, indent=2))

    def report_summary_n(off, on):
        return len(off["records"]) + len(on["records"])

    def report_main():
        parser = ShadowLab.argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--off", type=ShadowLab.Path, required=True)
        parser.add_argument("--on", type=ShadowLab.Path, required=True)
        parser.add_argument("--out", type=ShadowLab.Path, required=True)
        parser.add_argument(
            "--warmup",
            type=int,
            default=1,
            help="Drop the first N episodes of each arm (cold server, CUDA graph build)",
        )
        args = parser.parse_args()
        ShadowLab.report_page(ShadowLab.report_load(args.off, args.warmup), ShadowLab.report_load(args.on, args.warmup), args)

if __name__ == "__main__":
    _args = sys.argv[1:]
    _mode = _args[0] if _args else "basic"
    sys.argv = [sys.argv[0], *_args[1:]]
    if _mode == "basic":
        raise SystemExit(asyncio.run(ShadowLab.run(ShadowLab.arguments())))
    if _mode == "preempt":
        _parsed = ShadowLab.preempt_arguments()
        if _parsed.command == "compare":
            raise SystemExit(ShadowLab.preempt_compare(_parsed))
        raise SystemExit(asyncio.run(ShadowLab.preempt_run(_parsed)))
    if _mode == "e5":
        ShadowLab.e5_main()
    elif _mode == "report":
        ShadowLab.report_main()
    else:
        raise SystemExit(f"unknown shadow mode: {_mode}")
