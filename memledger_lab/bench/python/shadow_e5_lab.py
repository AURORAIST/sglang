"""E5 Cost Model Verification Experiment.

Compare four policies:
A: Shadow Off (MEMT_SHADOW_KV=0)
B: Always Warm (MEMT_SHADOW_KV=1, bootstrap_reuse=1.0, min_prefix=0)
C: Cost-aware (Current model)
D: Oracle (Post-hoc analysis)

This script reuses sessions to test bootstrap and adaptive reuse.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import time
from pathlib import Path
from uuid import uuid4

import aiohttp
from client import Engine, Session, check_result, ms, open_sessions
from shadow_utils import (
    tokenizer_for, ids_for, windows, percentile, fingerprint,
    audit_payload, audit_totals, shadow_details, commit_segment
)

async def run_turn(engine, args, session, index, turn_index, window_ms, query_count):
    """Commit/publish once, then issue ``query_count`` reads of that version."""
    history_tokens = args.history_tokens
    fact_tokens = args.fact_tokens
    question_tokens = args.question_tokens
    seed = args.seed + index * 100 + turn_index
    fact = ids_for(args.tokenizer, seed + 10_000, 60, fact_tokens)
    # After publish the acknowledged prefix is gone, so the first read replays
    # it. Later reads append only their new question to the retained native KV.
    history = ids_for(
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
        transaction = uuid4().hex
        await session.control("begin", transaction=transaction)
        before_totals = audit_totals(await audit_payload(engine))
        started = ms()
        await commit_segment(engine, session, fact, transaction)
        commit_ms = round(ms() - started, 3)
        if window_ms > 0:
            await asyncio.sleep(window_ms / 1000)
        started = ms()
        await session.control("publish", transaction=transaction)
        publish_ms = round(ms() - started, 3)
        published_history = shadow_details(await audit_payload(engine))

        continuation = None
        for q in range(query_count):
            record = new_record(q)
            before_reuses = audit_totals(await audit_payload(engine))["reuses"].get(
                session.id, 0
            )
            question = ids_for(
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

            totals = audit_totals(await audit_payload(engine))
            record["shadow_reuses_delta"] = (
                totals["reuses"].get(session.id, 0) - before_reuses
            )
            record["warm_ms"] = totals["warm_ms"].get(session.id)
            record["shadow_ready"] = bool(totals["ready"].get(session.id))
            if q == 0:
                for block in shadow_details(await audit_payload(engine)):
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

def summarize_e5(records):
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
        "warm_ms_p50": percentile(warm, 0.5) if warm else None,
        "ready_turns": sum(1 for r in done if r.get("shadow_ready")),
        "ttft_p50": percentile(ttft, 0.5),
        "ttft_p95": percentile(ttft, 0.95),
        "ttft_post_publish_p50": percentile(post_publish, 0.5),
        "ttft_post_publish_p95": percentile(post_publish, 0.95),
        "ttft_followup_p50": percentile(followup, 0.5) if followup else None,
        "ttft_followup_p95": percentile(followup, 0.95) if followup else None,
        "ttft_reused_p50": percentile(reused_ttft, 0.5) if reused_ttft else None,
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


def compare_e5(off_records, always_records):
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
            "ttft_delta_ms_p50": percentile(deltas, 0.5),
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


def load_e5_records(path):
    source = path / "episodes.jsonl" if path.is_dir() else path
    return [
        json.loads(line)
        for line in source.read_text(encoding="utf8").splitlines()
        if line.strip()
    ]


async def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    args.tokenizer = tokenizer_for(args.model)
    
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
    path.write_text(json.dumps(info, indent=2, default=str), encoding="utf8")

    async with Engine.connect(args.url, args.timeout) as engine:
        # For E5 adaptive test, we use fewer sessions but more turns per session.
        num_sessions = args.sessions
        turns_per_session = args.turns
        
        sessions = [Session(engine, f"e5-{args.label}-{i}", args.retain) for i in range(num_sessions)]
        
        async with open_sessions(sessions):
            # Initial setup for each session
            for i, session in enumerate(sessions):
                history = ids_for(args.tokenizer, args.seed + i, args.history_words, args.history_tokens)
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
                            group_records = await run_turn(
                                engine, args, session, i, group, window, query_count
                            )
                        for record in group_records:
                            records.append(record)
                            handle.write(json.dumps(record) + "\n")
                            handle.flush()
                            print(
                                f"[{args.label}] Session {i} Turn {record['turn']} "
                                f"window={window} query={record['query_in_publish']} "
                                f"ok={record['ok']} ttft={record['ttft_ms']}"
                            )

        info["summaries"] = {"all": summarize_e5(records)}
        info["complete"] = True
        path.write_text(json.dumps(info, indent=2, default=str), encoding="utf8")
        print(json.dumps(info["summaries"]["all"], indent=2))

    return 0

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:30000")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--label")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--sessions", type=int, default=3)
    parser.add_argument("--turns", type=int, default=40)
    parser.add_argument("--queries-per-publish", type=int, default=1)
    parser.add_argument("--query-history-only", action="store_true")
    parser.add_argument("--top-logprobs-num", type=int, default=0)
    parser.add_argument("--history-tokens", type=int, default=8192)
    parser.add_argument("--history-words", type=int, default=8000)
    parser.add_argument("--fact-tokens", type=int, default=96)
    parser.add_argument("--question-tokens", type=int, default=24)
    parser.add_argument("--windows", type=windows, default=[0, 400, 1200])
    parser.add_argument("--seed", type=int, default=1211)
    parser.add_argument("--retain", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--compare-off", type=Path)
    parser.add_argument("--compare-always", type=Path)
    parser.add_argument("--compare-out", type=Path)

    args = parser.parse_args()
    if (args.compare_off is None) != (args.compare_always is None):
        parser.error("--compare-off and --compare-always must be used together")
    if args.compare_off is not None:
        comparison = compare_e5(
            load_e5_records(args.compare_off),
            load_e5_records(args.compare_always),
        )
        rendered = json.dumps(comparison, indent=2)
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

    asyncio.run(run(args))

if __name__ == "__main__":
    main()
