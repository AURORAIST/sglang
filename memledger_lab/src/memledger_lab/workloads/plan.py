"""Consume the canonical workload plan shared with the live HTTP bench."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from memledger_lab.simulator.trace import load_trace
from memledger_lab.workloads.replay import Arrival

SCHEMA = "memt-workload-v1"


@dataclass(frozen=True)
class WorkloadPlan:
    metadata: dict
    arrivals: tuple[Arrival, ...]
    weights: dict[str, float]


def _checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_plan(root, trace_root=None, *, verify=True, wave_gap_ms=0.0):
    """Validate a plan and expand its wave-relative events into arrivals."""
    if wave_gap_ms < 0:
        raise ValueError("wave_gap_ms must be non-negative")
    root = Path(root)
    metadata = json.loads((root / "plan.json").read_text(encoding="utf8"))
    if metadata.get("schema") != SCHEMA:
        raise ValueError(f"Unsupported workload plan schema: {metadata.get('schema')}")
    path = root / "plan.jsonl"
    if _checksum(path) != metadata.get("plan_sha256"):
        raise ValueError(f"Plan checksum mismatch: {path}")

    trace = load_trace(trace_root, verify=verify) if trace_root is not None else None
    if trace is not None:
        expected = metadata.get("trace", {}).get("corpus_sha256")
        actual = trace.manifest.get("hashes", {}).get("corpus.jsonl")
        if expected != actual:
            raise ValueError("Plan trace checksum mismatch")
        sources = {conversation.id for conversation in trace.conversations}

    counts = Counter()
    tenants = set()
    session_keys = set()
    batches = {}
    weights = {}
    with path.open(encoding="utf8") as handle:
        for line in handle:
            plan = json.loads(line)
            session_key = plan["session_key"]
            expected_key = f"{plan['tenant']}#{plan['slot']}#{plan['wave']}"
            if session_key != expected_key or session_key in session_keys:
                raise ValueError(f"Invalid or duplicate session key: {session_key}")
            if "weight" not in plan:
                raise ValueError(f"Session has no weight: {session_key}")
            if trace is not None and str(plan["source"]) not in sources:
                raise ValueError(f"Unknown plan source: {plan['source']}")
            session_keys.add(session_key)
            tenants.add(plan["tenant"])
            batches.setdefault(plan["wave"], []).append(plan)
            weight = float(plan["weight"])
            if plan["tenant"] in weights and weights[plan["tenant"]] != weight:
                raise ValueError(f"Inconsistent weight for tenant: {plan['tenant']}")
            weights[plan["tenant"]] = weight
            for event in plan["events"]:
                if event["op"] not in {"query", "commit", "burst"}:
                    raise ValueError(f"Unknown plan operation: {event['op']}")
                if event["at_ms"] < 0 or event["tokens"] < 0:
                    raise ValueError("Plan times and token counts must be non-negative")
                if event["op"] == "query" and event["tokens"] != (
                    event["prefix_tokens"] + event["prompt_tokens"]
                ):
                    raise ValueError("Invalid query token accounting")
                counts[event["op"]] += 1

    result = dict(
        tenants=len(tenants),
        waves=len(batches),
        sessions=len(session_keys),
        **counts,
    )
    if not batches:
        raise ValueError("Plan holds no sessions")
    if result != metadata.get("counts"):
        raise ValueError("Plan counts mismatch")

    arrivals = []
    wave_start = 0.0
    for wave in sorted(batches):
        wave_end = wave_start
        for plan in batches[wave]:
            for event in plan["events"]:
                due = wave_start + event["at_ms"]
                wave_end = max(wave_end, due)
                arrivals.append(
                    Arrival(
                        at_ms=due,
                        tenant=plan["tenant"],
                        group=plan["group"],
                        session=plan["session_key"],
                        wave=plan["wave"],
                        op="commit" if event["op"] == "burst" else event["op"],
                        tokens=event["tokens"],
                        turn=event["turn"],
                    )
                )
        wave_start = wave_end + wave_gap_ms
    # Stable sorting retains query/commit order for events with the same target time.
    arrivals.sort(key=lambda item: item.at_ms)
    return WorkloadPlan(metadata, tuple(arrivals), weights)
