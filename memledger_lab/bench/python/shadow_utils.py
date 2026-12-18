"""Shared utilities for Shadow KV benchmarking."""

from __future__ import annotations

import json
import random
import re
import time
from pathlib import Path
from uuid import uuid4

import aiohttp
from client import Engine, Session, check_result, ms

WORDS = (
    "ledger archive tenant latency replica candidate publish commit session "
    "prefix cache memory version slot budget window migration eviction token "
    "stream batch scheduler prefill decode notify barrier lease transaction"
).split()

def tokenizer_for(model: Path):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(model), trust_remote_code=False)

def text_for(tokenizer, seed: int, words: int) -> str:
    rng = random.Random(seed)
    return " ".join(rng.choice(WORDS) for _ in range(words))

def ids_for(tokenizer, seed: int, words: int, tokens: int) -> list[int]:
    ids = tokenizer.encode(text_for(tokenizer, seed, words), add_special_tokens=False)
    if len(ids) < tokens:
        ids = (ids * (tokens // len(ids) + 2))[:tokens]
    return ids[:tokens]

def windows(value: str) -> list[int]:
    parsed = [int(item) for item in re.split(r"[,\s]+", value) if item]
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
    for details in shadow_details(audit):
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
            check_result(result, payload["rid"])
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
                    now = ms()
                    if last_at is not None: itls.append(round(now - last_at, 3))
                    last_at = now
                    data = json.loads(line[6:])
                    if "error" in data: raise RuntimeError(f"Server error: {data['error']}")
        return payload, itls
