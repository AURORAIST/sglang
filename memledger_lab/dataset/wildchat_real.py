"""Build a trace and timeline plan from real WildChat-1M conversations.

Unlike ``dataset/mixed.py``, this keeps each conversation's real WildChat
arrival/turn timestamps and real user identity (``hashed_ip``).  A session is
one real conversation; a tenant is one real user.  The selected time window is
an ordinary slice of one day, so the concurrency and per-user request frequency
come from the data rather than from a synthetic lane profile.

Outputs:
  * ``--out-trace``: ``corpus.jsonl`` + ``manifest.json`` (input to pipeline.py)
  * ``--out-plan``:  ``plan.json`` + ``plan.jsonl`` for ``pipeline.py run --plan``
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataset.mixed import MODEL_DIR, Nano  # noqa: E402
from dataset.registry import DATASETS, DATASET_ROOT, files_for  # noqa: E402


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def timestamp_column(pf):
    md = pf.metadata
    names = [
        md.row_group(0).column(i).path_in_schema
        for i in range(md.row_group(0).num_columns)
    ]
    return names.index("timestamp")


def timed_row_groups(files, day):
    """Row groups whose timestamp statistics overlap ``day`` (UTC)."""
    start = dt.datetime.fromisoformat(day + "T00:00:00+00:00")
    end = start + dt.timedelta(days=1)
    for path in files:
        pf = pq.ParquetFile(path)
        md = pf.metadata
        ti = timestamp_column(pf)
        for rg in range(md.num_row_groups):
            st = md.row_group(rg).column(ti).statistics
            if st is None:
                yield path, rg
                continue
            if st.max < start.astimezone(dt.timezone.utc) or st.min >= end.astimezone(dt.timezone.utc):
                continue
            yield path, rg


def load_day_rows(files, day):
    rows = {}
    for path, rg in timed_row_groups(files, day):
        pf = pq.ParquetFile(path)
        table = pf.read_row_group(
            rg,
            columns=[
                "conversation_hash",
                "timestamp",
                "hashed_ip",
                "turn",
                "conversation",
            ],
        )
        for row in table.to_pylist():
            ts = row["timestamp"]
            if ts.strftime("%Y-%m-%d") != day:
                continue
            key = row["conversation_hash"]
            if key in rows:
                continue
            messages = row["conversation"] or []
            assistant_ts = [
                m["timestamp"]
                for m in messages
                if m.get("role") == "assistant" and m.get("timestamp") is not None
            ]
            if not assistant_ts:
                continue
            rows[key] = {
                "hash": key,
                "ip": row["hashed_ip"],
                "messages": [
                    {
                        "role": m.get("role"),
                        "content": m.get("content"),
                        "timestamp": m.get("timestamp"),
                    }
                    for m in messages
                ],
                "assistant_ts": assistant_ts,
            }
    return list(rows.values())


def bucket_name(tokens, turns):
    size = "short" if tokens < 2048 else "medium" if tokens < 8192 else "long"
    return size + ("-multi" if turns < 6 else "-deep")


def build_turns(row, nano, args):
    """Tokenize a real conversation, stopping at the first turn that breaks limits."""
    messages = row["messages"]
    assistant_ts = row["assistant_ts"]
    turns = []
    prefix = 0
    chunk_start = 0
    for i in range(0, min(len(messages), 2 * args.max_turns), 2):
        if i // 2 >= len(assistant_ts):
            break
        if messages[i]["role"] != "user" or messages[i + 1]["role"] != "assistant":
            break
        question = messages[i]["content"] or ""
        answer = messages[i + 1]["content"] or ""
        if not question.strip() or not answer.strip():
            break
        when = assistant_ts[i // 2]
        offset_s = (when - args.window_start).total_seconds()
        if offset_s < 0:
            break
        if turns and offset_s - turns[0]["offset_s"] > args.max_span_s:
            break
        prompt = nano.encode(question)
        history = nano.encode(question, answer)
        if max(len(prompt), len(history)) > args.max_turn_tokens:
            break
        if prefix + len(prompt) > args.max_prefill_tokens:
            break
        turns.append(
            {
                "prompt": prompt,
                "history": history,
                "offset_s": offset_s,
                "when": when,
            }
        )
        prefix += len(prompt) + args.output_tokens
        if i // 2 - chunk_start + 1 >= args.commit_every:
            chunk_start = i // 2 + 1
            prefix = 0
    return turns


def build_events(turns, args):
    events = []
    prefix = 0
    pending_start = 0
    pending_tokens = 0
    for i, turn in enumerate(turns):
        due = round(turn["offset_s"] * 1000 / args.speedup)
        prompt_tokens = len(turn["prompt"])
        history_tokens = len(turn["history"])
        events.append(
            {
                "op": "query",
                "turn": i,
                "at_ms": due,
                "tokens": prefix + prompt_tokens,
                "prompt_tokens": prompt_tokens,
                "history_tokens": history_tokens,
                "prefix_tokens": prefix,
                "virtual_at_ms": round(turn["offset_s"] * 1000),
            }
        )
        prefix += prompt_tokens + args.output_tokens
        pending_tokens += history_tokens
        last = i == len(turns) - 1
        if last or i + 1 - pending_start >= args.commit_every:
            events.append(
                {
                    "op": "commit",
                    "turn": i,
                    "first": pending_start,
                    "at_ms": due,
                    "tokens": pending_tokens,
                    "virtual_at_ms": round(turn["offset_s"] * 1000),
                }
            )
            pending_start = i + 1
            pending_tokens = 0
            prefix = 0
    return events


def build(args):
    day = args.day
    args.max_span_s = args.max_session_span_s
    args.window_start = dt.datetime.fromisoformat(
        f"{day}T{args.start}:00+00:00"
    )
    args.window_end = dt.datetime.fromisoformat(f"{day}T{args.end}:00+00:00")
    if args.window_end <= args.window_start:
        raise ValueError("window end must be after window start")

    files = files_for("wildchat", args.dataset_root)
    rows = load_day_rows(files, day)
    print(f"day={day} unique conversations with timestamps: {len(rows)}")

    nano = Nano(args.model)
    candidates = []
    for row in rows:
        turns = build_turns(row, nano, args)
        if len(turns) < args.min_turns:
            continue
        if sum(len(t["history"]) for t in turns) < args.min_history_tokens:
            continue
        if not (args.window_start <= turns[0]["when"] < args.window_end):
            continue
        candidates.append((row, turns))
    print(
        f"window {args.start}-{args.end} min_turns={args.min_turns} "
        f"max_span_s={args.max_span_s}: kept {len(candidates)} sessions, "
        f"{sum(len(t) for _, t in candidates)} queries"
    )

    # Tenant = real WildChat user (hashed_ip).  Tenant frequency in this window is
    # data-driven: users with more than one conversation are the high-frequency
    # group; one-conversation users are the quiet group.
    sessions_per_tenant = Counter(row["ip"] for row, _ in candidates)
    tenant_ids = {}
    for ip in sorted(sessions_per_tenant):
        tenant_ids[ip] = "u-" + ip[:10]

    args.out_trace.mkdir(parents=True, exist_ok=True)
    args.out_plan.mkdir(parents=True, exist_ok=True)

    corpus_path = args.out_trace / "corpus.jsonl"
    buckets = Counter()
    token_total = 0
    corpus_rows = {}
    with corpus_path.open("w", encoding="utf8") as f:
        for row, turns in sorted(candidates, key=lambda x: x[0]["hash"]):
            rid = f"wildchat-{row['hash']}"
            body = [{"prompt": t["prompt"], "history": t["history"]} for t in turns]
            tokens = sum(len(t["history"]) for t in body)
            bucket = bucket_name(tokens, len(body))
            buckets[bucket] += 1
            token_total += tokens
            corpus_rows[rid] = {
                "id": rid,
                "source": "wildchat",
                "turns": body,
                "tokens": tokens,
                "bucket": bucket,
            }
            f.write(json.dumps(corpus_rows[rid], separators=(",", ":")) + "\n")

    manifest = {
        "dataset": "allenai/WildChat-1M",
        "revision": "f12f35c1a0a6084770f68fa40a6167d36b1984e1",
        "shards": [p.name for p in files],
        "tokenizer": nano.files,
        "parameters": {
            "day": day,
            "window_start_utc": args.window_start.isoformat(),
            "window_end_utc": args.window_end.isoformat(),
            "min_turns": args.min_turns,
            "min_history_tokens": args.min_history_tokens,
            "max_turns": args.max_turns,
            "max_turn_tokens": args.max_turn_tokens,
            "max_prefill_tokens": args.max_prefill_tokens,
            "max_session_span_s": args.max_span_s,
            "speedup": args.speedup,
            "output_tokens": args.output_tokens,
            "commit_every": args.commit_every,
            "count": len(candidates),
        },
        "turn_end": [248046, 198],
        "buckets": dict(sorted(buckets.items())),
        "tokens": token_total,
        "count": len(candidates),
        "sources": ["WildChat-1M"],
        "source_counts": {"wildchat": len(candidates)},
        "hashes": {"corpus.jsonl": sha256_file(corpus_path)},
    }
    manifest_path = args.out_trace / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8")

    # Build the timeline plan from real timestamps.
    plans = []
    for row, turns in candidates:
        tenant = tenant_ids[row["ip"]]
        group = "heavy" if sessions_per_tenant[row["ip"]] > 1 else "quiet"
        events = build_events(turns, args)
        arrival_ms = events[0]["at_ms"]
        plans.append(
            {
                "group": group,
                "tenant": tenant,
                "slot": 0,
                "weight": 3.0 if group == "heavy" else 1.0,
                "source": f"wildchat-{row['hash']}",
                "session_key": f"{tenant}#0#0",
                "arrival_ms": arrival_ms,
                "virtual_arrival_ms": events[0]["virtual_at_ms"],
                "dataset_source": "wildchat",
                "bucket": corpus_rows[f"wildchat-{row['hash']}"]["bucket"],
                "real_start_utc": turns[0]["when"].isoformat(),
                "real_end_utc": turns[-1]["when"].isoformat(),
                "events": events,
            }
        )
    plans.sort(key=lambda p: (p["arrival_ms"], p["tenant"], p["source"]))
    per_tenant_wave = Counter()
    for plan in plans:
        tenant = plan["tenant"]
        plan["wave"] = per_tenant_wave[tenant]
        plan["session_key"] = f"{tenant}#0#{plan['wave']}"
        per_tenant_wave[tenant] += 1

    counts = Counter()
    tenant_sessions = Counter()
    last_arrival = 0
    with (args.out_plan / "plan.jsonl").open("w", encoding="utf8") as f:
        for plan in plans:
            tenant_sessions[plan["tenant"]] += 1
            last_arrival = max(last_arrival, plan["arrival_ms"])
            counts.update(e["op"] for e in plan["events"])
            f.write(json.dumps(plan, separators=(",", ":")) + "\n")

    window_replay_ms = round(
        (args.window_end - args.window_start).total_seconds() * 1000 / args.speedup
    )
    metadata = {
        "schema": "memt-workload-v1",
        "parameters": {
            "profile": "wildchat_real",
            "waves": 1,
            "output_tokens": args.output_tokens,
            "only": None,
            "quiet_ms": 0,
            "medium_ms": 0,
            "heavy_ms": 0,
            "deferred_ms": 0,
            "delay_ms": 0,
            "commit_every": args.commit_every,
            "tail_tokens": 0,
            "bursts": 0,
            "burst_tokens": 0,
            "tenant_intervals": {},
            "timeline": True,
            "window_hours": (args.window_end - args.window_start).total_seconds()
            / 3600,
            "speedup": args.speedup,
            "turn_interval_ms": 0,
            "arrival_seed": 0,
            "max_lanes": 0,
            "sessions_per_day": {},
        },
        "trace": {
            "dataset": manifest["dataset"],
            "revision": manifest["revision"],
            "tokenizer": manifest["tokenizer"],
            "corpus_sha256": manifest["hashes"]["corpus.jsonl"],
        },
        "timing": "timeline-absolute-ms",
        "query_tokens": "prompt_plus_session_prefix_estimate",
        "session_scope": "conversation",
        "counts": {
            "tenants": len(tenant_sessions),
            "sessions": len(plans),
            "query": counts["query"],
            "commit": counts["commit"],
            "session_arrivals_ms": last_arrival,
        },
        "timeline": {
            "tenant_sessions": dict(sorted(tenant_sessions.items())),
            "window_ms": window_replay_ms,
            "window_real_ms": round(
                (args.window_end - args.window_start).total_seconds() * 1000
            ),
            "speedup": args.speedup,
            "turn_clock": "wildchat-assistant-timestamps-utc",
            "session_order": "real-user-conversations",
            "arrival": "wildchat-timestamps",
            "revisit_ms": 0,
        },
        "plan_sha256": sha256_file(args.out_plan / "plan.jsonl"),
    }
    (args.out_plan / "plan.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf8"
    )
    print(json.dumps(metadata["counts"], ensure_ascii=False))
    print(
        f"trace={args.out_trace} plan={args.out_plan} "
        f"buckets={dict(sorted(buckets.items()))}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DATASET_ROOT)
    parser.add_argument("--model", type=Path, default=MODEL_DIR)
    parser.add_argument("--day", default="2023-06-15")
    parser.add_argument("--start", default="07:30", help="window start HH:MM UTC")
    parser.add_argument("--end", default="08:30", help="window end HH:MM UTC")
    parser.add_argument("--min-turns", type=int, default=2)
    parser.add_argument("--min-history-tokens", type=int, default=0)
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument("--max-turn-tokens", type=int, default=8192)
    parser.add_argument("--max-prefill-tokens", type=int, default=8192)
    parser.add_argument("--max-session-span-s", type=int, default=7200)
    parser.add_argument("--speedup", type=int, default=40)
    parser.add_argument("--output-tokens", type=int, default=64)
    parser.add_argument("--commit-every", type=int, default=3)
    parser.add_argument("--out-trace", type=Path, required=True)
    parser.add_argument("--out-plan", type=Path, required=True)
    build(parser.parse_args())


if __name__ == "__main__":
    main()