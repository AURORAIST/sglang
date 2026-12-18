"""Compare KV-pressure behaviour with and without reactive idle-KV reclaim.

Same multi-session trace against two servers that differ only in
``MEMT_KV_PRESSURE_RECLAIM``. Each session grows its own history and every turn
sends the whole conversation, so the KV pool fills even though each request
only forwards its suffix. Without reclaim the pool has no way to return an idle
session's rows, so a later turn stalls; with reclaim the least-recently-used
idle session's rows are returned and the turn rebuilds. This harness reports
stalls, first-token latency, reused/recomputed tokens and release count.

A per-turn timeout turns a deadlock into a recorded stall instead of a hang.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import sys
from pathlib import Path

import client
from client import Engine, Session

client.ADMISSION_TIMEOUT_MS = 12_000


def build_tokens(seed, count, vocab):
    rng = random.Random(seed)
    return [rng.randrange(vocab) for _ in range(count)]


def session_account(snapshot, session_id):
    stats = snapshot.get("/memt/stats") or {}
    entry = (stats.get("sessions") or {}).get(session_id) or {}
    conversation = (
        ((stats.get("ledger") or {}).get("conversations") or {}).get(session_id)
        or {}
    )
    return {
        "tokens_reused": conversation.get("tokens_reused") or 0,
        "kv_resets": entry.get("kv_resets") or 0,
        "kv_misses": entry.get("kv_misses") or 0,
        "queries": entry.get("queries") or 0,
    }


def pct(values, q):
    if not values:
        return None
    values = sorted(values)
    index = min(len(values) - 1, int(round((len(values) - 1) * q)))
    return values[index]


async def run_trace(base_url, args):
    async with Engine.connect(base_url, timeout=60) as engine:
        sessions = [Session(engine, args.tenant, retain=True) for _ in range(args.sessions)]
        histories = [
            build_tokens(args.seed + index, args.base_tokens, args.vocab_size)
            for index in range(args.sessions)
        ]
        for session in sessions:
            await session.open()
        for session in sessions:
            await session.acquire()

        ttfts, waits, turns = [], [], 0
        stalls = 0
        stalled_at = None
        try:
            for round_index in range(args.rounds):
                async def one(index):
                    nonlocal turns
                    extra = build_tokens(
                        args.seed + 10_000 + index * 97 + round_index,
                        args.block_tokens,
                        args.vocab_size,
                    )
                    prompt = histories[index] + extra
                    await asyncio.sleep(0.2)
                    terminal, metrics = await session_query(
                        sessions[index], prompt, args.max_new_tokens
                    )
                    histories[index] = prompt + list(terminal["output_ids"])
                    turns += 1
                    return metrics

                round_stalled = False
                for index in range(args.sessions):
                    result = await _maybe(one(index))
                    if isinstance(result, BaseException):
                        stalls += 1
                        stalled_at = stalled_at or round_index
                        round_stalled = True
                        break
                    ttfts.append(result["ttft_ms"])
                    waits.append(result["admission_wait_ms"])
                if round_stalled and args.stop_on_stall:
                    break

            before = None
            snapshot = await engine.snapshot()
            per_session = {
                session.id: session_account(snapshot, session.id) for session in sessions
            }
        finally:
            for session in sessions:
                try:
                    await asyncio.wait_for(session.close(), 20)
                except BaseException:
                    pass

    total_reused = sum(entry["tokens_reused"] for entry in per_session.values())
    total_resets = sum(entry["kv_resets"] for entry in per_session.values())
    total_misses = sum(entry["kv_misses"] for entry in per_session.values())
    return {
        "base_url": base_url,
        "sessions": args.sessions,
        "rounds": args.rounds,
        "turns_completed": turns,
        "stalls": stalls,
        "stalled_at_round": stalled_at,
        "ttft_ms": {
            "mean": round(statistics.fmean(ttfts), 2) if ttfts else None,
            "p50": round(pct(ttfts, 0.50), 2) if ttfts else None,
            "p95": round(pct(ttfts, 0.95), 2) if ttfts else None,
            "max": round(max(ttfts), 2) if ttfts else None,
        },
        "admission_wait_ms": {
            "mean": round(statistics.fmean(waits), 2) if waits else None,
            "max": round(max(waits), 2) if waits else None,
        },
        "tokens_reused": total_reused,
        "kv_resets": total_resets,
        "kv_misses": total_misses,
        "per_session": per_session,
    }


async def session_query(session, prompt, max_new):
    # A query that follows its own previous turn can race that turn's cleanup
    # and be refused with "active operation". That is a settle race, not KV
    # pressure, so retry it briefly instead of recording a stall.
    for attempt in range(40):
        try:
            return await asyncio.wait_for(
                session.query(prompt, max_new), timeout=25
            )
        except asyncio.TimeoutError as error:
            raise RuntimeError("stalled") from error
        except RuntimeError as error:
            if "active operation" not in str(error) or attempt == 39:
                raise
            await asyncio.sleep(0.25)


async def _maybe(coro):
    try:
        return await coro
    except BaseException as error:  # noqa: BLE001 - a stall is data, not a crash
        return error


async def run(args):
    results = {}
    for label, url in (("native", args.native_url), ("reclaim", args.reclaim_url)):
        if not url:
            continue
        results[label] = await run_trace(url, args)
        entry = results[label]
        print(
            f"{label:8s} turns={entry['turns_completed']:3d} "
            f"stalls={entry['stalls']} reused={entry['tokens_reused']} "
            f"resets={entry['kv_resets']} ttft_p95={entry['ttft_ms']['p95']} "
            f"wait_max={entry['admission_wait_ms']['max']}"
        )
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(results, indent=2), encoding="utf8")
        print(f"wrote {path}")
    return results


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-url", default="http://127.0.0.1:30002")
    parser.add_argument("--reclaim-url", default="http://127.0.0.1:30003")
    parser.add_argument("--tenant", default="acme")
    parser.add_argument("--sessions", type=int, default=6)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--base-tokens", type=int, default=400)
    parser.add_argument("--block-tokens", type=int, default=300)
    parser.add_argument("--max-new-tokens", type=int, default=4)
    parser.add_argument("--vocab-size", type=int, default=32000)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--stop-on-stall", action="store_true")
    parser.add_argument("--out", help="write the comparison as JSON")
    return parser.parse_args(argv)


if __name__ == "__main__":
    asyncio.run(run(parse_args()))
    sys.exit(0)
