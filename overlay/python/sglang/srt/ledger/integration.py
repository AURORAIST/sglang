"""The one seam between SGLang/MemT and the cost ledger.

Call sites already hold the objects that carry the numbers: the scheduler has a
batch, the control channel has a publish's stage timings, ShadowKV knows the
rows it is about to discard. This module knows which cost domain each number
belongs to and how to hand it to the matching tracker, so ``srt.ledger`` is the
only folder that has to change when a domain is added or re-priced.

Nothing here decides a request's outcome. A missing tracker or a malformed
batch is a no-op, because accounting is a sink, never a gate.
"""

from __future__ import annotations

import time
from typing import Any, Dict, Iterable, Optional

from sglang.srt.ledger.events.schema import ResourceType
from sglang.srt.ledger.models.unified import UnifiedCostModel

# Control actions that are priced as latency, and the resource they belong to.
UPDATE_ACTIONS = {
    "begin": ResourceType.COMMIT_OP,
    "commit": ResourceType.COMMIT_OP,
    "publish": ResourceType.PUBLISH_OP,
    "kv_reset": ResourceType.KV_RESET_OP,
    "reset": ResourceType.KV_RESET_OP,
    "abort": ResourceType.COMMIT_OP,
    "shadow": ResourceType.SHADOW_KV_OP,
}


def session_id_of(req: Any) -> Optional[str]:
    """The session a request belongs to, or ``None`` for a plain request."""
    return getattr(getattr(req, "session", None), "session_id", None)


def record_forward(tracker: Any, batch: Any, now_ns: Optional[int] = None) -> None:
    """Attribute one forward pass to its sessions (CL6) and its cadence (CL8).

    Wall time from the scheduling stamp to result processing is what the
    deployment actually spent on the batch; overlap pipelines one step, so the
    same interval still covers one full forward.
    """
    if tracker is None:
        return
    start_ns = getattr(batch, "memt_compute_start_ns", 0)
    if not start_ns:
        return
    forward_mode = getattr(batch, "forward_mode", None)
    if (
        forward_mode is None
        or forward_mode.is_idle()
        or forward_mode.is_prebuilt()
    ):
        return

    duration_ns = max((time.monotonic_ns() if now_ns is None else now_ns) - start_ns, 0)
    reqs = getattr(batch, "reqs", ())
    sessions = []
    prefill_tokens = 0
    decode_tokens = 0
    if forward_mode.is_extend():
        lens = getattr(batch, "extend_lens", None) or []
        for index, req in enumerate(reqs):
            tokens = int(lens[index]) if index < len(lens) else 0
            prefill_tokens += tokens
            sessions.append((session_id_of(req), tokens, 0))
    elif forward_mode.is_decode():
        for req in reqs:
            decode_tokens += 1
            sessions.append((session_id_of(req), 0, 1))
    else:
        return
    if duration_ns == 0 and prefill_tokens == 0 and decode_tokens == 0:
        return

    if forward_mode.is_decode():
        tracker.time.record_cadence(start_ns)

    mode = "decode" if forward_mode.is_decode() else "prefill"
    tracker.compute.record_forward(
        duration_ns,
        prefill_tokens,
        decode_tokens,
        sessions=sessions,
        mode=mode,
    )


def record_queue_wait(tracker: Any, reqs: Optional[Iterable[Any]]) -> None:
    """Record how long newly scheduled requests waited for their first forward."""
    if tracker is None:
        return
    for req in reqs or ():
        stats = getattr(req, "time_stats", None)
        if stats is None or getattr(stats, "wait_queue_entry_time", 0.0) <= 0:
            continue
        # forward_entry_time can be set once; the marker keeps a re-scheduled
        # request from billing the same queue wait on every chunk.
        if getattr(stats, "_memt_queue_recorded", False):
            continue
        wait = stats.get_queueing_time()
        stats._memt_queue_recorded = True
        if wait and wait > 0:
            tracker.time.record_stage(
                "queue_wait",
                int(wait * 1e9),
                session_id=session_id_of(req),
            )


def record_publish(tracker: Any, session_id: Optional[str], stages: Dict[str, Any]) -> None:
    """Record the stages of one publish as waiting time (CL8)."""
    if tracker is None:
        return
    tracker.time.record_publish(session_id, stages)


def record_cache_lookup(
    tracker: Any, session_id: Optional[str], hit: bool, tokens: int = 0
) -> None:
    """Record one KV/state lookup, hit or miss (CL7)."""
    if tracker is None:
        return
    tracker.cache.record_lookup(hit, tokens, session_id=session_id)


def record_cache_eviction(
    tracker: Any,
    session_id: Optional[str],
    tokens: int = 0,
    reason: Optional[str] = None,
) -> None:
    """Record rows dropped without being read again (CL7)."""
    if tracker is None:
        return
    tracker.cache.record_eviction(tokens, session_id=session_id, reason=reason)


def record_update(
    tracker: Any,
    action: str,
    duration_ns: int,
    session_id: Optional[str] = None,
) -> None:
    """Price one control action's latency (CL4)."""
    if tracker is None or duration_ns <= 0:
        return
    resource_type = UPDATE_ACTIONS.get(action)
    if resource_type is not None:
        tracker.update.record_update(
            resource_type, duration_ns, session_id=session_id
        )


def record_recompute(
    tracker: Any,
    session_id: Optional[str],
    tokens: int,
    reason: Optional[Any] = None,
    avoidable: Optional[bool] = None,
) -> None:
    """Price tokens that had to be recomputed (CL3).

    The reason decides the default avoidability; call sites that know better
    pass ``avoidable`` explicitly.
    """
    if tracker is None:
        return
    tracker.recompute.record_recompute(
        tokens, session_id=session_id, reason=reason, avoidable=avoidable
    )


def record_migration(
    tracker: Any,
    session_id: Optional[str],
    action: str,
    bytes_moved: int,
    duration_ns: int,
    reason: Optional[Any] = None,
    trigger_tenant_id: Optional[str] = None,
    victim_tenant_id: Optional[str] = None,
) -> None:
    """Price one completed transfer, in the direction its action implies (CL2)."""
    if tracker is None:
        return
    resource_type = (
        ResourceType.HBM_TO_DRAM if action == "evict" else ResourceType.DRAM_TO_HBM
    )
    tracker.migration.record_migration(
        resource_type,
        bytes_moved,
        duration_ns,
        session_id=session_id,
        reason=reason,
        trigger_tenant_id=trigger_tenant_id,
        victim_tenant_id=victim_tenant_id,
    )


def record_space(scheduler: Any) -> None:
    """Sample resident bytes and extend space/lifecycle byte-seconds (CL1)."""
    tracker = getattr(scheduler, "cost_tracker", None)
    if tracker is None:
        return
    from sglang.srt.ledger.state.collector import StateCollector

    # One clock for every integral: space samples and flushes must agree, so
    # wall-clock timestamps are never mixed into the accumulation.
    timestamp_ns = time.monotonic_ns()
    resident_map, meta = StateCollector.collect_resident_bytes(scheduler)
    for resource_type, bytes_value in resident_map.items():
        if not isinstance(resource_type, ResourceType) or bytes_value is None:
            continue
        tracker.space.update(resource_type, bytes_value, timestamp_ns)
    for lifecycle, bytes_value in (meta.get("lifecycle_bytes") or {}).items():
        tracker.space.update_lifecycle(lifecycle, bytes_value, timestamp_ns)


def cost_snapshot(tracker: Any, tenant_lookup: Optional[Any] = None) -> Dict[str, Any]:
    """The ledger summary plus its priced vector and per-session/tenant view.

    ``tenant_lookup`` is a callable ``session_id -> tenant_id``; without it the
    ledger has no tenant names to attach and reports the aggregate only.
    """
    summary = tracker.get_summary()
    model = UnifiedCostModel()
    sessions = summary.get("by_session") or {}
    tenant_of = (
        {session_id: tenant_lookup(session_id) for session_id in sessions}
        if callable(tenant_lookup)
        else {}
    )
    summary["cost_model"] = model.summarize(summary, tenant_of=tenant_of)
    # Kept for readers of the old field; now identical to the single priced
    # total instead of a separate weighted score.
    summary["unified_score"] = summary["cost_model"]["total_cost"]
    return summary
