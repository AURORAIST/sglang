"""Build a MemT replay trace from the Qwen-Bailian KVCache trace.

The source trace has timestamps, parent chains and 16-token block hashes, but
no raw text.  We materialise deterministic token blocks for every hash so the
runtime sees the same token-array format as ``wildchat_0615_merged``:
``corpus.jsonl`` with ``turns[].prompt`` and ``turns[].history`` plus a
``plan.jsonl`` that keeps the source arrival clock and session order.

The materialised tokens preserve prefix equality, not semantics.  Use this
trace for system experiments (capacity, SLO, migration, VDQ); use WildChat for
content or output-equivalence experiments.
"""

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataset.mixed import MODEL_DIR
from dataset.registry import DATASET_ROOT, path_for

SCHEMA = "memt-workload-v1"
BLOCK_SIZE = 16


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def bucket_name(tokens, turns):
    size = "short" if tokens < 2048 else "medium" if tokens < 8192 else "long"
    return size + ("-multi" if turns < 6 else "-deep")


def _rng(seed, key):
    payload = f"{seed}:{key}".encode("utf8")
    return random.Random(int.from_bytes(hashlib.sha256(payload).digest()[:8], "big"))


def block_tokens(seed, key, vocab_size, size=BLOCK_SIZE):
    """Deterministic token block for one hash; equal keys give equal blocks."""
    lo, hi = 100, max(101, vocab_size - 100)
    rng = _rng(seed, key)
    return [rng.randrange(lo, hi) for _ in range(size)]


def load_sessions(path, args):
    rows = [json.loads(line) for line in Path(path).open(encoding="utf8") if line.strip()]
    rows.sort(key=lambda row: row["timestamp"])
    by_id = {row["chat_id"]: row for row in rows}
    children = defaultdict(list)
    for row in rows:
        if row["parent_chat_id"] != -1:
            children[row["parent_chat_id"]].append(row["chat_id"])

    window_end = args.window_end_s or max(row["timestamp"] for row in rows)
    sessions = []
    for row in rows:
        if row["parent_chat_id"] != -1:
            continue
        if not (args.window_start_s <= row["timestamp"] <= window_end):
            continue
        turns = []
        current = row["chat_id"]
        while current is not None and len(turns) < args.max_turns:
            turns.append(by_id[current])
            kids = children.get(current, [])
            current = min(kids, key=lambda kid: by_id[kid]["timestamp"]) if kids else None
        if len(turns) < args.min_turns:
            continue
        span = turns[-1]["timestamp"] - turns[0]["timestamp"]
        if args.max_session_span_s and span > args.max_session_span_s:
            continue
        sessions.append(turns)

    sessions.sort(key=lambda turns: turns[0]["timestamp"])
    if args.max_sessions and len(sessions) > args.max_sessions:
        # Spread the sample over the whole window instead of taking one burst.
        step = len(sessions) / args.max_sessions
        sessions = [sessions[int(i * step)] for i in range(args.max_sessions)]
    return sessions


def materialise(row, args, vocab_size, truncated):
    """Full input token block for one request, trimmed to the prefill budget."""
    input_len = int(row["input_length"])
    if input_len <= 0:
        return [], True
    if input_len > args.max_prefill_tokens:
        input_len = args.max_prefill_tokens
        truncated[0] += 1
    tokens = []
    for block_hash in row["hash_ids"]:
        tokens.extend(block_tokens(args.seed, ("block", block_hash), vocab_size))
        if len(tokens) >= input_len:
            break
    if len(tokens) < input_len:
        pad = block_tokens(
            args.seed,
            ("pad", row["chat_id"], input_len),
            vocab_size,
            max(1, input_len - len(tokens)),
        )
        tokens.extend(pad)
    return tokens[:input_len], False


def build_session(turns, args, vocab_size, truncated):
    """One corpus row plus the plan events that replay it."""
    prefix = 0
    pending = []
    pending_tokens = 0
    corpus_turns = []
    events = []

    def commit(at_ms, virtual_ms, turn):
        nonlocal pending, pending_tokens, prefix
        if not pending:
            return
        events.append(
            {
                "op": "commit",
                "turn": turn,
                "first": pending[0],
                "at_ms": at_ms,
                "virtual_at_ms": virtual_ms,
                "tokens": pending_tokens,
                "prefix_tokens": 0,
                "prompt_tokens": 0,
                "history_tokens": pending_tokens,
            }
        )
        pending = []
        pending_tokens = 0
        prefix = 0

    max_segment = max(1, args.max_prefill_tokens - 2)
    out_len = min(args.output_tokens, max_segment)
    # After every query the runner appends the turn-end tokens to its prompt
    # prefix, so the next query carries up to two extra tokens per turn since
    # the last commit. Reserve them or the input sizes we plan are optimistic.
    turn_end = 2
    for index, row in enumerate(turns):
        input_len = min(int(row["input_length"]), args.max_prefill_tokens)
        at_ms = round((row["timestamp"] - args.window_start_s) * 1000 / args.speedup)
        virtual_ms = round((row["timestamp"] - args.window_start_s) * 1000)
        full, _ = materialise(row, args, vocab_size, truncated)
        full = full[:input_len]

        def segment_head(prefix_value):
            return prefix_value + turn_end * len(pending)

        def make_prompt(prefix_value):
            prompt_len = min(
                max(1, input_len - prefix_value),
                max_segment - segment_head(prefix_value),
                max_segment - out_len,
            )
            start = min(prefix_value, max(0, input_len - 1))
            prompt = full[start : start + prompt_len]
            if len(prompt) < prompt_len:
                prompt.extend(
                    block_tokens(
                        args.seed,
                        ("prompt", row["chat_id"], index),
                        vocab_size,
                        prompt_len - len(prompt),
                    )
                )
            return prompt[:prompt_len], prompt_len

        # The source context was truncated below the live prefix: publish what
        # is pending, then start a fresh memory segment for this request.
        if prefix >= input_len or segment_head(prefix) >= max_segment:
            commit(at_ms, virtual_ms, index - 1)
            prefix = 0
        prompt, prompt_len = make_prompt(prefix)
        # A commit may contain several turns; keep the whole publish under the
        # server's prefill limit, not just each individual turn.
        if pending and pending_tokens + prompt_len + out_len > max_segment:
            commit(at_ms, virtual_ms, index - 1)
            prefix = 0
            prompt, prompt_len = make_prompt(0)
        out_tokens = block_tokens(
            args.seed, ("out", row["chat_id"]), vocab_size, out_len
        )
        history = prompt + out_tokens

        events.append(
            {
                "op": "query",
                "turn": index,
                "at_ms": at_ms,
                "virtual_at_ms": virtual_ms,
                "tokens": prefix + prompt_len,
                "prompt_tokens": prompt_len,
                "history_tokens": len(history),
                "prefix_tokens": prefix,
            }
        )
        corpus_turns.append(
            {
                "prompt": prompt,
                "history": history,
                "output_length": int(row["output_length"]),
            }
        )
        prefix += prompt_len + out_len
        pending.append(index)
        pending_tokens += len(history)
        if len(pending) >= args.commit_every or index == len(turns) - 1:
            commit(at_ms + 1, virtual_ms + 1, index)

    return corpus_turns, events


def assign_tenants(sessions, args):
    tenants = [f"t-{i:02d}" for i in range(args.tenants)]
    roots = []
    for turns in sessions:
        roots.append(str(turns[0]["chat_id"]))
    mapping = {}
    counts = Counter()
    for root in roots:
        key = int(hashlib.sha1(f"{args.seed}:{root}".encode()).hexdigest()[:16], 16)
        tenant = tenants[key % len(tenants)]
        mapping[root] = tenant
        counts[tenant] += 1
    ordered = sorted(counts.values())
    heavy_cut = ordered[int(len(ordered) * 0.75)] if ordered else 0
    heavy = {tenant for tenant, count in counts.items() if count >= heavy_cut}
    return mapping, heavy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=None)
    parser.add_argument("--trace-root", type=Path, default=DATASET_ROOT / "traces" / "bailian_traceA_16")
    parser.add_argument("--plan-root", type=Path, default=Path("/home/lxy/infra/1211/experiment-runs/bailian-traceA-plan"))
    parser.add_argument("--max-sessions", type=int, default=1000)
    parser.add_argument("--min-turns", type=int, default=2)
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument("--max-session-span-s", type=float, default=7200)
    parser.add_argument("--max-prefill-tokens", type=int, default=8192)
    parser.add_argument("--window-start-s", type=float, default=0)
    parser.add_argument("--window-end-s", type=float, default=0)
    parser.add_argument("--speedup", type=float, default=1.0)
    parser.add_argument("--output-tokens", type=int, default=64)
    parser.add_argument("--commit-every", type=int, default=3)
    parser.add_argument("--tenants", type=int, default=24)
    parser.add_argument("--seed", type=int, default=1311)
    args = parser.parse_args()
    if not args.source:
        args.source = path_for("bailian_tracea") / "qwen_traceA_blksz_16.jsonl"
    if args.speedup <= 0:
        raise ValueError("--speedup must be positive")
    if args.tenants <= 0:
        raise ValueError("--tenants must be positive")

    tokenizer = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    vocab_size = tokenizer.get_vocab_size()
    sessions = load_sessions(args.source, args)
    if not sessions:
        raise ValueError("No sessions selected")

    tenant_of, heavy = assign_tenants(sessions, args)
    counters = Counter()
    truncated = [0]
    corpus_path = args.trace_root / "corpus.jsonl"
    args.trace_root.mkdir(parents=True, exist_ok=True)
    args.plan_root.mkdir(parents=True, exist_ok=True)

    plans = []
    total_tokens = 0
    total_turns = 0
    with corpus_path.open("w", encoding="utf8") as corpus:
        for turns in sessions:
            root = str(turns[0]["chat_id"])
            corpus_turns, events = build_session(turns, args, vocab_size, truncated)
            row = {
                "id": f"bailian-{root}",
                "source": "bailian-traceA",
                "bucket": bucket_name(sum(len(turn["history"]) for turn in corpus_turns), len(corpus_turns)),
                "turns": corpus_turns,
            }
            corpus.write(json.dumps(row, separators=(",", ":"), ensure_ascii=False) + "\n")
            total_tokens += sum(len(turn["history"]) for turn in corpus_turns)
            total_turns += len(corpus_turns)
            tenant = tenant_of[root]
            plans.append(
                {
                    "tenant": tenant,
                    "group": "heavy" if tenant in heavy else "quiet",
                    "weight": 3 if tenant in heavy else 1,
                    "slot": 0,
                    "wave": counters[tenant],
                    "source": row["id"],
                    "session_key": f"{tenant}#0#{counters[tenant]}",
                    "interval_ms": 0,
                    "arrival_ms": events[0]["at_ms"],
                    "virtual_arrival_ms": events[0]["virtual_at_ms"],
                    "dataset_source": row["source"],
                    "bucket": row["bucket"],
                    "events": events,
                }
            )
            counters[tenant] += 1

    plans.sort(key=lambda plan: (plan["arrival_ms"], plan["tenant"]))
    plan_path = args.plan_root / "plan.jsonl"
    with plan_path.open("w", encoding="utf8") as handle:
        for plan in plans:
            handle.write(json.dumps(plan, separators=(",", ":"), ensure_ascii=False) + "\n")

    corpus_sha = sha256_file(corpus_path)
    manifest = {
        "dataset": "alibaba-edu/qwen-bailian-usagetraces-anon",
        "revision": "traceA-blksz16-synthetic-tokens",
        "source": args.source.name,
        "source_sha256": sha256_file(args.source),
        "sources": ["bailian-traceA"],
        "source_counts": {"bailian-traceA": len(sessions)},
        "synthetic_tokens": True,
        "block_size": BLOCK_SIZE,
        "tokenizer": str(MODEL_DIR / "tokenizer.json"),
        "parameters": {
            "max_sessions": args.max_sessions,
            "min_turns": args.min_turns,
            "max_turns": args.max_turns,
            "max_session_span_s": args.max_session_span_s,
            "max_prefill_tokens": args.max_prefill_tokens,
            "window_start_s": args.window_start_s,
            "window_end_s": args.window_end_s,
            "speedup": args.speedup,
            "output_tokens": args.output_tokens,
            "commit_every": args.commit_every,
            "tenants": args.tenants,
            "seed": args.seed,
            "count": len(plans),
        },
        "turn_end": [248046, 198],
        "count": len(plans),
        "turns": total_turns,
        "tokens": total_tokens,
        "truncated_requests": truncated[0],
        "buckets": dict(Counter(plan["bucket"] for plan in plans)),
        "hashes": {"corpus.jsonl": corpus_sha},
    }
    (args.trace_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
    )

    counts = Counter()
    for plan in plans:
        for event in plan["events"]:
            counts[event["op"]] += 1
    plan_meta = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "timing": "timeline-absolute-ms",
        "trace": {
            "name": args.trace_root.name,
            "dataset": manifest["dataset"],
            "revision": manifest["revision"],
            "corpus_sha256": corpus_sha,
        },
        "parameters": {
            "profile": "bailian-traceA",
            "timeline": True,
            "speedup": args.speedup,
            "output_tokens": args.output_tokens,
            "commit_every": args.commit_every,
            "tenants": args.tenants,
            "seed": args.seed,
            "source": "bailian-traceA",
            "synthetic_tokens": True,
            "window_start_s": args.window_start_s,
            "window_end_s": args.window_end_s,
            "max_prefill_tokens": args.max_prefill_tokens,
        },
        "counts": {
            "tenants": len({plan["tenant"] for plan in plans}),
            "sessions": len(plans),
            "query": counts["query"],
            "commit": counts["commit"],
            "session_arrivals_ms": max(plan["arrival_ms"] for plan in plans),
        },
        "timeline": {
            "arrival": "bailian-real-timestamps",
            "turn_clock": "relative-ms",
            "session_order": "parent-chain",
            "tenant_sessions": dict(Counter(plan["tenant"] for plan in plans)),
            "window_ms": round(
                (max(plan["virtual_arrival_ms"] for plan in plans)) / args.speedup
            ),
        },
        "plan_sha256": sha256_file(plan_path),
    }
    (args.plan_root / "plan.json").write_text(
        json.dumps(plan_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
    )
    print(
        json.dumps(
            {
                "trace": str(args.trace_root),
                "plan": str(args.plan_root),
                "sessions": len(plans),
                "turns": total_turns,
                "tokens": total_tokens,
                "query": counts["query"],
                "commit": counts["commit"],
                "truncated_requests": truncated[0],
                "tenants": len({plan["tenant"] for plan in plans}),
                "corpus_bytes": corpus_path.stat().st_size,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
