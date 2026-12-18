"""Turn the raw LRU-audit event files into the four deliverables.

Inputs (``<run>/raw``): ``worker.jsonl``, ``tokenizer.jsonl``, ``client.jsonl``
and ``run_meta.json``. Outputs (``<run>``): ``manifest.json``,
``evictions.jsonl``, ``lifecycle.jsonl`` and ``audit_summary.json``.

The offline pass counts exactly one kind of avoidable eviction, and only when
both halves are provable from the events:

* A: the object LRU actually reclaimed got a real, same-version continuation
  whose head was verified in process against the prefix the released rows
  covered;
* B: another candidate that was safe to reclaim in the same step, whose own
  release would have covered the deficit A covered, and whose rows could never
  be read because a publish changed the version before its first return.

Anything else -- reset/close invalidation, no return, unverifiable prefix,
truncated snapshot -- is reported in its own bucket instead of being counted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]


def sha256_file(path):
    if not path or not Path(path).is_file():
        return None
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load(path):
    records = []
    path = Path(path)
    if not path.is_file():
        return records
    for line in path.read_text(encoding="utf8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except ValueError:
            continue
    return records


def by_time(records):
    return sorted(records, key=lambda item: item.get("mono_ms") or 0.0)


class Run:
    def __init__(self, root):
        self.root = Path(root)
        self.raw = self.root / "raw"
        self.worker = by_time(load(self.raw / "worker.jsonl"))
        self.tokenizer = by_time(load(self.raw / "tokenizer.jsonl"))
        self.client = by_time(load(self.raw / "client.jsonl"))
        self.meta = {}
        meta_path = self.raw / "run_meta.json"
        if meta_path.is_file():
            self.meta = json.loads(meta_path.read_text(encoding="utf8"))

        self.forward = [r for r in self.worker if r.get("kind") == "forward"]
        self.decisions = [r for r in self.worker if r.get("kind") == "decision"]
        self.lifecycle = [r for r in self.worker if r.get("kind") == "lifecycle"]

        # client rid -> intent, and internal rid -> intent, for every join below
        self.client_intent = {}
        self.internal_intent = {}
        for record in self.client:
            rid, intent = record.get("rid"), record.get("intent")
            if rid and intent:
                self.client_intent[rid] = intent
        for record in self.tokenizer:
            intent = self.client_intent.get(record.get("client_rid"))
            if intent and record.get("internal_rid"):
                self.internal_intent[record["internal_rid"]] = intent

    def intent_of(self, record):
        rid = record.get("rid")
        if rid in self.internal_intent:
            return self.internal_intent[rid]
        if rid in self.client_intent:
            return self.client_intent[rid]
        return record.get("intent")


def lifecycle_stream(run):
    """One merged, time-ordered stream of what happened to each session."""
    out = []
    for record in run.client:
        kind = record.get("kind")
        if kind in {"caps", "stats", "stage"}:
            continue
        entry = {
            "event": kind,
            "source": "client",
            "ts": record.get("ts"),
            "mono_ms": record.get("mono_ms"),
            "session": record.get("session_anon") or record.get("session"),
            "intent": record.get("intent"),
            "rid": record.get("rid"),
        }
        for key in (
            "status",
            "attempt",
            "detail",
            "reason",
            "prompt_len",
            "output_len",
            "output",
            "prompt",
            "ttft_ms",
            "cached_tokens",
            "published_version",
            "has_memory",
            "memt_kv",
            "transaction",
            "retain",
            "admission_wait_ms",
        ):
            if key in record:
                entry[key] = record[key]
        out.append(entry)
    for record in run.tokenizer:
        out.append(
            {
                "event": "prepare",
                "source": "tokenizer",
                "ts": record.get("ts"),
                "mono_ms": record.get("mono_ms"),
                "session": record.get("session"),
                "instance": record.get("instance"),
                "intent": run.client_intent.get(record.get("client_rid")),
                "client_rid": record.get("client_rid"),
                "internal_rid": record.get("internal_rid"),
                "operation": record.get("operation"),
                "read_mode": record.get("read_mode"),
                "retain_kv": record.get("retain_kv"),
                "input_len": record.get("input_len"),
                "context_len": record.get("context_len"),
                "forwarded_len": record.get("forwarded_len"),
            }
        )
    for record in run.forward:
        out.append(
            {
                "event": "forward",
                "source": "worker",
                "ts": record.get("ts"),
                "mono_ms": record.get("mono_ms"),
                "session": record.get("session"),
                "instance": record.get("instance"),
                "intent": run.intent_of(record),
                "rid": record.get("rid"),
                "read_mode": record.get("read_mode"),
                "published_version": record.get("published_version"),
                "slot_version": record.get("slot_version"),
                "kv_slot": record.get("kv_slot"),
                "prompt_len": record.get("prompt_len"),
                "physical_hit": record.get("physical_hit"),
                "prefill_tokens": record.get("prefill_tokens"),
                "source_detail": record.get("source"),
                "hit_prefix": record.get("hit_prefix"),
                "reclaim": record.get("reclaim"),
                "reclaim_verified_len": record.get("reclaim_verified_len"),
            }
        )
    for record in run.lifecycle:
        if record.get("action") == "close" and record.get("published_version") is None:
            # The close path can forget a session twice; keep the first record,
            # which still carries the version the session ended with.
            if any(
                item.get("event") == "close"
                and item.get("session") == record.get("session")
                and item.get("mono_ms") is not None
                and (record.get("mono_ms") or 0.0) - (item.get("mono_ms") or 0.0) < 5.0
                for item in out
                if item.get("source") == "worker"
            ):
                continue
        out.append(
            {
                "event": record.get("action"),
                "source": "worker",
                "ts": record.get("ts"),
                "mono_ms": record.get("mono_ms"),
                "session": record.get("session"),
                "instance": record.get("instance"),
                "read_mode": record.get("read_mode"),
                "old_version": record.get("old_version"),
                "new_version": record.get("new_version"),
                "published_version": record.get("published_version"),
                "memory_version": record.get("memory_version"),
                "slot_present": record.get("slot_present"),
                "slot_version": record.get("slot_version"),
                "slot_cover": record.get("slot_cover"),
                "source_detail": record.get("source"),
                "released_rows": record.get("released_rows"),
                "cloned": record.get("cloned"),
            }
        )
    return by_time(out)


def eviction_records(run):
    out = []
    for decision in run.decisions:
        releases = decision.get("releases") or []
        victim = next((item for item in releases if item.get("victim")), None)
        trigger = decision.get("trigger") or {}
        gap = decision.get("gap") or {}
        out.append(
            {
                "decision_id": decision.get("decision_id"),
                "ts": decision.get("ts"),
                "mono_ms": decision.get("mono_ms"),
                "sched_step": decision.get("sched_step"),
                "trigger": {
                    **trigger,
                    "intent": run.intent_of(trigger),
                },
                "resource_short": gap.get("resource"),
                "shortfall": gap.get("shortfall"),
                "needed": gap.get("needed"),
                "available": gap.get("available"),
                "gap": gap,
                "alloc_before": decision.get("alloc_before"),
                "alloc_after": decision.get("alloc_after"),
                "candidates": decision.get("candidates"),
                "candidate_total": decision.get("candidate_total"),
                "candidates_truncated": decision.get("candidates_truncated"),
                "victim": victim,
                "releases": releases,
                "retry_ok": decision.get("retry_ok"),
                "trigger_admitted": decision.get("trigger_admitted"),
                "reclaimed": decision.get("reclaimed"),
                "admitted_rids": decision.get("admitted_rids"),
            }
        )
    return out


def first_after(records, session, when, predicate=None):
    for record in records:
        if record.get("session") != session:
            continue
        if (record.get("mono_ms") or 0.0) <= when:
            continue
        if predicate is not None and not predicate(record):
            continue
        return record
    return None


def analyse(run, evictions):
    forwards = run.forward
    publishes = [r for r in run.lifecycle if r.get("action") == "publish"]
    resets = [
        r
        for r in run.lifecycle
        if r.get("action") in {"reset", "kv_reset", "memory_read", "kv_reclaim"}
    ]
    closes = [r for r in run.lifecycle if r.get("action") == "close"]
    # Every point where rows actually left a session: an LRU victim release or
    # an explicit reclaim. A later publish only invalidates rows that are still
    # there; if the alternative lost them earlier, the publish proves nothing.
    released_at = []
    for item in evictions:
        released_victim = item.get("victim")
        if released_victim:
            released_at.append(
                (released_victim["session"], item.get("mono_ms") or 0.0)
            )
    for record in run.lifecycle:
        if record.get("action") == "kv_reclaim":
            released_at.append((record.get("session"), record.get("mono_ms") or 0.0))

    buckets = {
        "a_verified": [],
        "invalidated_by_publish": [],
        "invalidated_by_reset_close": [],
        "no_return_observed": [],
        "unknown_prefix": [],
        "victim_without_prefix": [],
        "no_victim": [],
    }
    examples = []
    for eviction in evictions:
        victim = eviction.get("victim")
        decision_id = eviction.get("decision_id")
        when = eviction.get("mono_ms") or 0.0
        if victim is None:
            buckets["no_victim"].append(eviction)
            continue
        prefix = victim.get("prefix") or {}
        cover = prefix.get("cover")
        verified = first_after(
            forwards,
            victim["session"],
            when,
            lambda record, d=decision_id: (
                (record.get("reclaim") or {}).get("decision_id") == d
                and record.get("reclaim_verified_len") == cover
                and record.get("slot_cleared_by_reclaim")
            ),
        )
        if verified is not None:
            buckets["a_verified"].append((eviction, verified))
        elif not prefix:
            buckets["victim_without_prefix"].append(eviction)
            continue
        else:
            unknown = first_after(
                forwards,
                victim["session"],
                when,
                lambda record, d=decision_id: (
                    (record.get("reclaim") or {}).get("decision_id") == d
                ),
            )
            publish = first_after(publishes, victim["session"], when)
            reset = first_after(resets, victim["session"], when)
            close = first_after(closes, victim["session"], when)
            invalidations = [
                item for item in (publish, reset, close) if item is not None
            ]
            first_invalidation = min(
                invalidations, key=lambda item: item.get("mono_ms") or 0.0
            ) if invalidations else None
            if unknown is not None and (
                first_invalidation is None
                or (unknown.get("mono_ms") or 0.0)
                < (first_invalidation.get("mono_ms") or 0.0)
            ):
                buckets["unknown_prefix"].append(eviction)
                continue
            if first_invalidation is reset or first_invalidation is close:
                buckets["invalidated_by_reset_close"].append(eviction)
                continue
            if first_invalidation is publish:
                buckets["invalidated_by_publish"].append(eviction)
                continue
            buckets["no_return_observed"].append(eviction)
            continue

        # -- the alternative candidate, kept at decision time ----------------
        gap = eviction.get("shortfall")
        required = victim.get("released_rows") or 0
        if isinstance(gap, int) and gap > 0:
            required = min(gap, required) if required else gap
        candidates = eviction.get("candidates") or []
        alternative = None
        for candidate in candidates:
            if candidate.get("session") == victim["session"]:
                continue
            if not candidate.get("lru_candidate"):
                continue
            if candidate.get("excluded") is not None:
                continue
            if (candidate.get("reclaimable_rows") or 0) < required:
                continue
            alternative = candidate
            break
        record = {
            "decision_id": decision_id,
            "victim": {
                "session": victim["session"],
                "instance": victim.get("instance"),
                "released_rows": victim.get("released_rows"),
                "kv_rows_delta": victim.get("kv_rows_delta"),
                "version": victim.get("version_at_release"),
                "slot_version": victim.get("slot_version"),
                "kv_slot": victim.get("kv_slot"),
                "cover": cover,
                "prefix_hash": prefix.get("hash"),
            },
            "return": {
                "intent": run.intent_of(verified),
                "rid": verified.get("rid"),
                "physical_hit": verified.get("physical_hit"),
                "prefill_tokens": verified.get("prefill_tokens"),
                "reclaim_verified_len": verified.get("reclaim_verified_len"),
            },
            "shortfall": eviction.get("shortfall"),
            "required_rows": required,
            "alternative": alternative,
        }
        if alternative is None:
            record["alternative_rejected"] = "no_safe_candidate_covering_the_gap"
            examples.append(record)
            continue
        publish = first_after(
            publishes,
            alternative["session"],
            when,
            lambda item, version=alternative.get("mem_version"): (
                item.get("old_version") == version
            ),
        )
        if publish is None:
            record["alternative_rejected"] = "no_publish_before_next_use"
            examples.append(record)
            continue
        lost_rows = [
            moment
            for session, moment in released_at
            if session == alternative["session"]
            and when < moment < (publish.get("mono_ms") or 0.0)
        ]
        if lost_rows:
            record["alternative_rejected"] = "alternative_rows_released_before_publish"
            record["alternative_released_at"] = min(lost_rows)
            examples.append(record)
            continue
        reused_before = first_after(
            forwards,
            alternative["session"],
            when,
            lambda item, version=alternative.get("mem_version"): (
                (item.get("physical_hit") or 0) > 0
                and item.get("slot_version") == version
            ),
        )
        if reused_before is not None and (
            (reused_before.get("mono_ms") or 0.0) < (publish.get("mono_ms") or 0.0)
        ):
            record["alternative_rejected"] = "old_rows_were_read_before_publish"
            examples.append(record)
            continue
        after_publish = first_after(
            forwards, alternative["session"], publish.get("mono_ms") or 0.0
        )
        if after_publish is None:
            record["alternative_rejected"] = "alternative_never_returned"
            examples.append(record)
            continue
        record["alternative_return"] = {
            "intent": run.intent_of(after_publish),
            "rid": after_publish.get("rid"),
            "published_version": after_publish.get("published_version"),
            "slot_version": after_publish.get("slot_version"),
            "physical_hit": after_publish.get("physical_hit"),
        }
        record["publish"] = {
            "mono_ms": publish.get("mono_ms"),
            "old_version": publish.get("old_version"),
            "new_version": publish.get("new_version"),
        }
        record["high_confidence"] = True
        record["dedupe_key"] = [
            record["return"]["intent"] or victim["session"],
            record["victim"]["version"],
            f"0:{cover}",
        ]
        record["local_avoidable_tokens"] = max(
            0,
            min(
                cover or 0,
                victim.get("released_rows") or 0,
                alternative.get("reclaimable_rows") or 0,
            )
            - (verified.get("physical_hit") or 0),
        )
        examples.append(record)

    confirmed = [item for item in examples if item.get("high_confidence")]
    deduped = {}
    for item in confirmed:
        deduped[tuple(item["dedupe_key"])] = item
    local_tokens = sum(item["local_avoidable_tokens"] for item in deduped.values())

    return {
        "buckets": buckets,
        "candidate_examples": examples,
        "confirmed": list(deduped.values()),
        "local_avoidable_tokens": local_tokens,
    }


def summarise(run, evictions, analysis):
    intents = set()
    completed = set()
    timeouts = set()
    never_sent = set()
    for record in run.client:
        intent = record.get("intent")
        kind = record.get("kind")
        if intent:
            intents.add(intent)
        if kind == "completed":
            completed.add(intent)
        elif kind == "timeout":
            timeouts.add(intent)
        elif kind == "never_sent":
            never_sent.add(intent)
    for record in run.client:
        if record.get("kind") == "publish" and record.get("status") == "published":
            completed.add(record.get("intent"))

    decisions = len(evictions)
    reclaimed_admitted = sum(
        1 for item in evictions if item.get("reclaimed") and item.get("trigger_admitted")
    )
    buckets = analysis["buckets"]
    decidable = len(buckets["a_verified"]) + len(buckets["invalidated_by_publish"]) + len(
        buckets["invalidated_by_reset_close"]
    )
    unknown = len(buckets["unknown_prefix"]) + len(buckets["victim_without_prefix"])
    truncated = sum(
        1 for item in evictions if item.get("candidates_truncated")
    )
    confirmed = analysis["confirmed"]
    unpublished_victims = [
        {
            "decision_id": item.get("decision_id"),
            "victim": (item.get("victim") or {}).get("session"),
            "cover": (item.get("victim") or {}).get("cover"),
        }
        for item in buckets["invalidated_by_publish"]
    ]
    reset_close_victims = [
        {
            "decision_id": item.get("decision_id"),
            "victim": (item.get("victim") or {}).get("session"),
        }
        for item in buckets["invalidated_by_reset_close"]
    ]
    no_return = [
        {
            "decision_id": item.get("decision_id"),
            "victim": (item.get("victim") or {}).get("session"),
            "released_rows": (item.get("victim") or {}).get("released_rows"),
        }
        for item in buckets["no_return_observed"]
    ]
    real_publish = any(
        (record.get("new_version") or 0) >= 1
        for record in run.lifecycle
        if record.get("action") in {"publish", "publish_echo"}
    )
    conversations = ledger_conversations(run)
    names = raw_sessions(run)
    class_counts, class_rows = classify_decisions(run, evictions)
    billing_mismatch = []
    seen = set()
    for eviction, returning in analysis["buckets"]["a_verified"]:
        session = (eviction.get("victim") or {}).get("session")
        raw = names.get(session)
        if raw is None or raw not in conversations or session in seen:
            continue
        seen.add(session)
        reused = conversations[raw].get("tokens_reused")
        physical = returning.get("physical_hit")
        if isinstance(reused, int) and physical is not None and reused > physical:
            billing_mismatch.append(
                {
                    "session": session,
                    "verified_prefix": returning.get("reclaim_verified_len"),
                    "ledger_tokens_reused": reused,
                    "physical_hit_at_return": physical,
                    "prefill_tokens": returning.get("prefill_tokens"),
                }
            )
    return {
        "requests": {
            "planned": len(intents),
            "completed": len(completed),
            "timeout": len(timeouts),
            "never_sent": len(never_sent),
            "unadmitted": len(intents - completed - timeouts - never_sent),
        },
        "pressure": {
            "real_decisions": decisions,
            "decisions_with_victim": decisions - len(buckets["no_victim"]),
            "reclaimed_and_admitted": reclaimed_admitted,
            "candidates_truncated": truncated,
        },
        "decisions": {
            "decidable": decidable,
            "a_verified": len(buckets["a_verified"]),
            "victim_invalidated_by_publish_only": len(buckets["invalidated_by_publish"]),
            "victim_invalidated_by_reset_or_close": len(
                buckets["invalidated_by_reset_close"]
            ),
            "victim_no_return_observed": len(buckets["no_return_observed"]),
            "unknown_or_unverifiable": unknown,
        },
        "high_confidence": {
            "examples": len(confirmed),
            "share_of_all_decisions": (
                round(len(confirmed) / decisions, 4) if decisions else 0.0
            ),
            "share_of_decidable": (
                round(len(confirmed) / decidable, 4) if decidable else 0.0
            ),
            "local_avoidable_history_tokens": analysis["local_avoidable_tokens"],
            "note": (
                "Single-bottleneck, single-victim decisions only; one alternative "
                "per decision, deduped by request/version/prefix interval. This is "
                "a local upper bound on what a different victim choice could have "
                "saved in these decisions, not a strategy-level gain or a latency "
                "number."
            ),
        },
        "publish": {"real_publish_observed": real_publish},
        "mechanism_control": mechanism_control(),
        "decision_class": {
            "counts": class_counts,
            "decisions": class_rows,
            "note": (
                "signal_at_decision counts LRU keeping a candidate whose rows "
                "already carried a superseded memory version while its release "
                "alone covered the deficit; hindsight_only counts a verified "
                "victim return with no such decision-time signal. Publish in "
                "this runtime drops the native rows, so a dead kept candidate "
                "cannot normally exist."
            ),
        },
        "billing_caveat": {
            "pressure_reclaim_leaves_tokenizer_prefix_intact": bool(billing_mismatch),
            "cases": billing_mismatch,
            "note": (
                "A pressure reclaim happens in the scheduler, so the tokenizer's "
                "resident_prefix_len still claims the reclaimed history. The "
                "ledger therefore bills tokens as reused that the forward "
                "actually prefilled again. This is why the audit reads the "
                "physical hit from the forward and never substitutes "
                "reused_tokens or kv_resets for it."
            ),
        },
        "victims": {
            "invalidated_by_publish_before_return": unpublished_victims,
            "invalidated_by_reset_or_close": reset_close_victims,
            "never_returned": no_return,
        },
        "examples": confirmed[:3],
        "rejected_examples": [
            {
                "decision_id": item.get("decision_id"),
                "victim": (item.get("victim") or {}).get("session"),
                "reason": item.get("alternative_rejected"),
                "alternative": (item.get("alternative") or {}).get("session"),
                    "shortfall": item.get("shortfall"),
                "required_rows": item.get("required_rows"),
            }
            for item in analysis["candidate_examples"]
            if not item.get("high_confidence")
        ][:5],
        "unverified_returns": [
            {
                "decision_id": item.get("decision_id"),
                "victim": (item.get("victim") or {}).get("session"),
                "reason": (item.get("victim") or {}).get("prefix_unknown_reason")
                or "no_matching_return",
            }
            for item in buckets["victim_without_prefix"] + buckets["unknown_prefix"]
        ][:5],
    }


def ledger_conversations(run):
    """The tokenizer-side account; never used as a physical reuse measurement."""
    for record in reversed(run.client):
        if record.get("kind") != "stats":
            continue
        stats = record.get("stats") or {}
        conversations = ((stats.get("ledger") or {}).get("conversations")) or {}
        return conversations
    return {}


def raw_sessions(run):
    mapping = {}
    for record in run.client:
        session = record.get("session")
        anonymous = record.get("session_anon")
        if session and anonymous:
            mapping[anonymous] = session
    return mapping


def mechanism_control():
    """The earlier 48-round pressure trace, kept as a mechanism comparison."""
    path = REPO / "experiment-runs" / "kv-pressure" / "pressure_trace.json"
    if not path.is_file():
        return {"available": False, "path": str(path)}
    data = json.loads(path.read_text(encoding="utf8"))
    arms = {}
    for arm in ("native", "reclaim"):
        entry = data.get(arm) or {}
        arms[arm] = {
            "rounds": entry.get("rounds"),
            "turns_completed": entry.get("turns_completed"),
            "stalls": entry.get("stalls"),
            "stalled_at_round": entry.get("stalled_at_round"),
            "reported_kv_resets": entry.get("kv_resets"),
            "reported_tokens_reused": entry.get("tokens_reused"),
        }
    return {
        "available": True,
        "path": str(path),
        "arms": arms,
        "real_publish": "publish" in json.dumps(data),
        "note": (
            "This trajectory has no Commit->Publish, so it only explains the "
            "admission stall (native stops at round "
            f"{(data.get('native') or {}).get('stalled_at_round')}); it cannot "
            "answer whether a published version changed what the retained KV "
            "was worth. Its kv_resets is a historical counter, not a released "
            "row count."
        ),
    }


def classify_decisions(run, evictions):
    """Split decisions by what was knowable at the moment of eviction.

    ``signal_at_decision``: a candidate the LRU kept was already dead weight
    for a reason visible then -- its rows carried an older memory version than
    the session's published one -- and releasing it would have covered the same
    deficit. That needs no future knowledge.
    ``hindsight_only``: the victim came back and its head verified, so the
    eviction did cost reusable work, but at the time every kept candidate
    looked equally alive. Only the return order reveals the better choice.
    """
    publishes = [r for r in run.lifecycle if r.get("action") == "publish"]
    counts = {
        "signal_at_decision": 0,
        "hindsight_only": 0,
        "victim_no_return": 0,
        "victim_invalidated_by_publish": 0,
        "victim_invalidated_by_reset_or_close": 0,
        "victim_unverifiable": 0,
        "no_victim": 0,
    }
    rows = []
    for eviction in evictions:
        victim = eviction.get("victim")
        when = eviction.get("mono_ms") or 0.0
        decision_id = eviction.get("decision_id")
        if victim is None:
            counts["no_victim"] += 1
            continue
        prefix = victim.get("prefix") or {}
        cover = prefix.get("cover")
        shortfall = eviction.get("shortfall")
        required = victim.get("released_rows") or 0
        if isinstance(shortfall, int) and shortfall > 0:
            required = min(shortfall, required) if required else shortfall
        kept = [
            candidate
            for candidate in eviction.get("candidates") or []
            if candidate.get("session") != victim["session"]
            and candidate.get("lru_candidate")
            and candidate.get("excluded") is None
        ]
        dead = [
            candidate
            for candidate in kept
            if candidate.get("mem_version") is not None
            and candidate.get("published_version") is not None
            and candidate.get("mem_version") != candidate.get("published_version")
            and (candidate.get("reclaimable_rows") or 0) >= required
        ]
        verified = None
        if prefix:
            verified = first_after(
                run.forward,
                victim["session"],
                when,
                lambda record, d=decision_id: (
                    (record.get("reclaim") or {}).get("decision_id") == d
                    and record.get("reclaim_verified_len") == cover
                    and record.get("slot_cleared_by_reclaim")
                ),
            )
        publish = first_after(publishes, victim["session"], when)
        if verified is not None:
            label = "signal_at_decision" if dead else "hindsight_only"
        elif not prefix:
            label = "victim_unverifiable"
        elif publish is not None:
            label = "victim_invalidated_by_publish"
        else:
            later = first_after(run.forward, victim["session"], when)
            label = "victim_unverifiable" if later is not None else "victim_no_return"
        counts[label] += 1
        rows.append(
            {
                "decision_id": decision_id,
                "victim": victim["session"],
                "cover": cover,
                "released_rows": victim.get("released_rows"),
                "shortfall": shortfall,
                "kept_candidates": [c.get("session") for c in kept],
                "kept_versions": [
                    [c.get("mem_version"), c.get("published_version")] for c in kept
                ],
                "dead_kept_candidates": [c.get("session") for c in dead],
                "class": label,
            }
        )
    return counts, rows


def compare_control(run, control_dir):
    """Did the audit switch change any output or admission outcome?"""
    path = Path(control_dir) / "raw" / "client.jsonl"
    if not path.is_file():
        return {"control": str(path), "available": False}
    control = {}
    for record in load(path):
        if record.get("kind") == "completed":
            control[record.get("intent")] = record.get("output")
    current = {}
    for record in run.client:
        if record.get("kind") == "completed":
            current[record.get("intent")] = record.get("output")
    shared = sorted(set(control) & set(current))
    differing = [
        intent for intent in shared if control[intent] != current[intent]
    ]
    def attempts(directory):
        counts = {}
        for record in load(Path(directory) / "raw" / "client.jsonl"):
            if record.get("kind") == "attempt":
                key = record.get("intent")
                counts[key] = counts.get(key, 0) + 1
            elif record.get("kind") == "publish":
                key = f"publish:{record.get('intent')}"
                counts[key] = (record.get("status"), record.get("published_version"))
        return counts

    control_attempts = attempts(control_dir)
    current_attempts = attempts(run.root)
    return {
        "control": str(path),
        "available": True,
        "intents_compared": len(shared),
        "outputs_identical": not differing,
        "differing_intents": differing,
        "attempt_counts_identical": control_attempts == current_attempts,
        "attempt_counts": current_attempts,
        "intents_only_in_control": sorted(set(control) - set(current)),
        "intents_only_in_this_run": sorted(set(current) - set(control)),
    }


def build_manifest(run, summary):
    meta = run.meta or {}
    overlay_manifest = REPO / "memt-sglang" / "manifest.json"
    overlay_hash = sha256_file(overlay_manifest)
    driver = REPO / "memt-sglang" / "memledger_lab" / "bench" / "python" / "lru_audit_trace.py"
    return {
        "format": 1,
        "run_id": run.root.name,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "runtime_tree": {
            "sglang_version": meta.get("sglang_version", "0.5.16"),
            "source_of_truth": "memt-sglang/overlay",
            "overlay_manifest": str(overlay_manifest),
            "overlay_manifest_sha256": overlay_hash,
            "overlay_file_count": meta.get("overlay_file_count"),
            "target_tree": meta.get("target_tree"),
            "audit_module": "sglang/srt/memory/runtime/audit.py",
        },
        "hardware": {
            "gpu_index": meta.get("gpu_index"),
            "gpu_name": meta.get("gpu_name"),
            "tp_size": meta.get("tp_size", 1),
            "shadow_kv": meta.get("env", {}).get("MEMT_SHADOW_KV"),
        },
        "model": meta.get("model"),
        "pool": {
            "max_total_tokens": meta.get("max_total_tokens"),
            "max_running_requests": meta.get("max_running"),
            "max_prefill_tokens": meta.get("max_prefill_tokens"),
            "observed_max_resident_rows": meta.get("observed_slot_rows"),
            "memt_runtime": meta.get("memt_runtime"),
        },
        "switches": meta.get("env", {}),
        "trace": {
            "driver": str(driver.relative_to(REPO)),
            "driver_sha256": sha256_file(driver),
            "client_log_sha256": sha256_file(run.raw / "client.jsonl"),
            "seed": meta.get("seed"),
            "shape": meta.get("shape"),
            "seg_tokens": meta.get("seg_tokens"),
            "next_tokens": meta.get("next_tokens"),
            "max_new_tokens": meta.get("max_new_tokens"),
            "arrival_order": "A commit+publish, B commit+publish, C pressure, A return, B publish v2, B return",
        },
        "real_publish": summary["publish"]["real_publish_observed"],
        "verification": summary.get("switch_equivalence"),
        "reproduce": meta.get("reproduce") or [],
        "notes": [
            "Audit is observational: MEMT_LRU_AUDIT=0 leaves selection and output untouched.",
            "No raw token ids or text are stored; only lengths and sha256 prefixes.",
            "kv_resets is a historical counter and is never used as a release volume.",
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="run directory containing raw/")
    parser.add_argument(
        "--control",
        help="audit-off run directory; its outputs are compared with this run",
    )
    args = parser.parse_args(argv)
    run = Run(args.run)
    lifecycle = lifecycle_stream(run)
    evictions = eviction_records(run)
    analysis = analyse(run, evictions)
    summary = summarise(run, evictions, analysis)
    if args.control:
        summary["switch_equivalence"] = compare_control(run, args.control)
        summary["switch_equivalence"]["claim"] = (
            "With the audit on, every output token and admission outcome of the "
            "same fixed trajectory must equal the audit-off arm; the only "
            "difference may be the recorded observation files."
        )
    manifest = build_manifest(run, summary)

    root = run.root
    root.mkdir(parents=True, exist_ok=True)
    (root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    with (root / "evictions.jsonl").open("w", encoding="utf8") as stream:
        for record in evictions:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    with (root / "lifecycle.jsonl").open("w", encoding="utf8") as stream:
        for record in lifecycle:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    (root / "audit_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    print(
        json.dumps(
            {
                "decisions": summary["pressure"]["real_decisions"],
                "reclaimed": summary["pressure"]["reclaimed_and_admitted"],
                "decidable": summary["decisions"]["decidable"],
                "examples": summary["high_confidence"]["examples"],
                "local_tokens": summary["high_confidence"][
                    "local_avoidable_history_tokens"
                ],
                "lifecycle_lines": len(lifecycle),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
