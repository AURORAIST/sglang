"""Observational audit of LRU KV reclaim.

Disabled unless ``MEMT_LRU_AUDIT=1`` and ``MEMT_LRU_AUDIT_DIR`` is set. Every
entry point returns immediately when disabled, so selection order, allocator
state and retry behaviour are untouched: the audit only reads fields the
scheduler already computed for its own decision.

What it writes (one JSON object per line, worker role only):

* a reclaim decision: the gap that blocked admission (captured in the NO_TOKEN
  branch where the numbers were produced), the candidate snapshot taken from the
  same slot table the reclaim loop walks, each release attempt, and the retry.
* a forward: the prefill a request really executed and the physical prefix it
  really matched, with the token identity of that prefix as a hash.
* lifecycle changes: publish (old/new version), reset, close, create.

It never stores token ids or text: only lengths, hashes and identifiers.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from uuid import uuid4

_DIR = os.environ.get("MEMT_LRU_AUDIT_DIR", "").strip()
ENABLED = os.environ.get("MEMT_LRU_AUDIT", "0") == "1" and bool(_DIR)
_ROLE = os.environ.get("MEMT_LRU_AUDIT_ROLE", "worker")
# Bound the candidate list and the hashed prefix; a truncated snapshot or a
# partial hash is flagged rather than silently presented as complete.
MAX_CANDIDATES = int(os.environ.get("MEMT_LRU_AUDIT_MAX_CANDIDATES", "64"))
MAX_TOKENS_HASHED = int(os.environ.get("MEMT_LRU_AUDIT_MAX_HASH_TOKENS", "8192"))
_SALT = os.environ.get("MEMT_LRU_AUDIT_SALT", "memt-lru-audit")

_lock = threading.Lock()
_handles: dict[str, object] = {}
# session -> identity of the prefix its released rows covered, kept in process
# memory so a returning request can be checked against the same tokens.
_reclaims: dict[str, dict] = {}



class Audit:
    @staticmethod
    def enabled() -> bool:
        return ENABLED

    @staticmethod
    def anon(session):
        """Stable anonymous handle; the trace's own session ids never appear."""
        if not isinstance(session, str) or not session:
            return None
        return hashlib.sha256(f"{_SALT}:{session}".encode()).hexdigest()[:12]

    @staticmethod
    def fingerprint(token_ids, length=None) -> dict | None:
        """Identity of a token prefix: length plus a hash, never the tokens."""
        ids = token_ids if length is None else token_ids[:length]
        if isinstance(ids, (str, bytes)) or ids is None:
            return None
        ids = list(ids)
        if not ids:
            return None
        hashed = min(len(ids), MAX_TOKENS_HASHED)
        digest = hashlib.sha256(
            ",".join(str(int(token)) for token in ids[:hashed]).encode()
        ).hexdigest()
        return {"len": len(ids), "hashed": hashed, "hash": digest[:16]}

    @staticmethod
    def emit(kind: str, _role: str | None = None, **fields) -> None:
        if not ENABLED:
            return
        role = _role or _ROLE
        record = {
            "kind": kind,
            "role": role,
            "ts": round(time.time(), 6),
            "mono_ms": round(time.monotonic() * 1000.0, 3),
        }
        record.update(fields)
        try:
            line = json.dumps(record, ensure_ascii=False, separators=(",", ":"), default=str)
        except (TypeError, ValueError):
            return
        with _lock:
            handle = _handles.get(role)
            if handle is None:
                os.makedirs(_DIR, exist_ok=True)
                handle = open(
                    os.path.join(_DIR, f"{role}.jsonl"),
                    "a",
                    buffering=1,
                    encoding="utf-8",
                )
                _handles[role] = handle
            handle.write(line + "\n")

    @staticmethod
    def _worker_sessions(scheduler):
        runtime = getattr(getattr(scheduler, "memory", None), "runtime", None)
        return getattr(runtime, "worker_sessions", None)

    @staticmethod
    def instance_of(scheduler, session):
        return getattr(_worker_sessions(scheduler), "instances", {}).get(session)

    @staticmethod
    def read_mode_of(scheduler, session):
        return getattr(_worker_sessions(scheduler), "memory_read", {}).get(session)

    @staticmethod
    def _published_versions(scheduler):
        return getattr(getattr(scheduler, "tree_cache", None), "memory_versions", {}) or {}

    @staticmethod
    def _allocators(scheduler):
        """Cheap integer reads; no synchronisation, no status polling."""
        out = {}
        try:
            out["kv_rows_available"] = int(
                scheduler.token_to_kv_pool_allocator.available_size()
            )
        except Exception:  # noqa: BLE001 - observation must not affect scheduling
            pass
        try:
            out["req_rows_available"] = int(scheduler.req_to_token_pool.available_size())
        except Exception:  # noqa: BLE001
            pass
        mamba = getattr(getattr(scheduler, "req_to_token_pool", None), "mamba_allocator", None)
        if mamba is not None:
            try:
                out["mamba_slots_available"] = int(mamba.schedulable_available_size())
            except Exception:  # noqa: BLE001
                try:
                    out["mamba_slots_available"] = int(mamba.available_size())
                except Exception:  # noqa: BLE001
                    pass
        return out

    @staticmethod
    def _prefix_len(req):
        """Length of the device prefix a request matched; never bool() a tensor."""
        indices = getattr(req, "prefix_indices", None)
        if indices is None:
            return 0
        try:
            return len(indices)
        except TypeError:
            return 0

    @staticmethod
    def note_gap(scheduler, adder, req) -> None:
        """Capture why this request could not be admitted, where it was refused."""
        if not ENABLED:
            return
        gap = {"resource": "unknown", "shortfall": None, "available": None}
        try:
            page = adder.page_size
            extend = len(req.full_untruncated_fill_ids) - len(req.prefix_indices)
            max_new = max(req.sampling_params.max_new_tokens - len(req.output_ids), 0)
            needed = extend + max_new + page
            needed += adder._mamba_gap_budget_for_req(req)
            gap = {
                "resource": "kv_tokens",
                "needed": int(needed),
                "available": int(adder.rem_total_tokens),
                "shortfall": int(needed - adder.rem_total_tokens),
                "page_size": int(page),
            }
            if getattr(adder, "is_hybrid_swa", False):
                reserve = adder._swa_budget_for_req(
                    max(extend - req.host_hit_length, 0),
                    swa_host_hit_length=getattr(req, "swa_host_hit_length", 0),
                )
                if reserve >= adder.rem_swa_tokens:
                    gap = {
                        "resource": "swa_tokens",
                        "needed": int(reserve),
                        "available": int(adder.rem_swa_tokens),
                        "shortfall": int(reserve - adder.rem_swa_tokens),
                        "page_size": int(page),
                    }
            rem_mamba = getattr(adder, "rem_mamba_slots", None)
            if rem_mamba is not None and rem_mamba <= 0:
                gap = {
                    "resource": "mamba_slots",
                    "needed": 1,
                    "available": int(rem_mamba),
                    "shortfall": int(1 - rem_mamba),
                    "page_size": int(page),
                }
        except Exception:  # noqa: BLE001 - a failed observation is not a scheduler error
            pass
        gap.update(_allocators(scheduler))
        gap["request"] = {
            "rid": getattr(req, "rid", None),
            "session": anon(getattr(getattr(req, "session", None), "session_id", None)),
            "prefix_hit_tokens": _prefix_len(req),
            "extend_tokens": len(req.full_untruncated_fill_ids) - _prefix_len(req),
        }
        scheduler._memt_audit_gap = gap

    @staticmethod
    def open_decision(scheduler, protected, trigger):
        if not ENABLED:
            return None
        gap = getattr(scheduler, "_memt_audit_gap", None)
        scheduler._memt_audit_gap = None
        session = getattr(getattr(trigger, "session", None), "session_id", None)
        return {
            "decision_id": uuid4().hex[:12],
            "gap": gap,
            "trigger": {
                "rid": getattr(trigger, "rid", None),
                "session": anon(session),
                "instance": instance_of(scheduler, session),
                "read_mode": read_mode_of(scheduler, session),
            },
            "protected": sorted(
                filter(None, (anon(item) for item in protected))
            ),
            "alloc_before": _allocators(scheduler),
            "sched_step": getattr(scheduler, "forward_ct", None),
            "waiting": len(getattr(scheduler, "waiting_queue", ()) or ()),
            "releases": [],
        }

    @staticmethod
    def _native_mamba_slots(cache, slot):
        """Read the native slot layout. Never synchronize a lazy device buffer."""
        from sglang.srt.memory.counts import count_buffer_slots, count_index_slots

        index = getattr(slot, "mamba_pool_idx", None)
        buffer = getattr(slot, "mamba_ping_pong_track_buffer", None)
        holder = getattr(cache, "req_to_token_pool", None)
        lazy = getattr(holder, "enable_mamba_extra_buffer_lazy", False)
        if buffer is not None and lazy and getattr(getattr(buffer, "device", None), "type", None) != "cpu":
            return None
        try:
            return count_index_slots(index) + count_buffer_slots(buffer, lazy)
        except (AttributeError, TypeError, RuntimeError, ValueError):
            return None

    @staticmethod
    def _slot_view(scheduler, cache, controller, session, slot):
        native = controller.get(session) if controller is not None else None
        version = getattr(slot, "memory_version", None)
        kv = getattr(slot, "kv", None)
        allocated = getattr(kv, "kv_allocated_len", 0) if kv is not None else 0
        protected = getattr(slot, "cache_protected_len", 0)
        page = getattr(cache, "page_size", 1) or 1
        rows = max(0, allocated - protected)
        mamba = getattr(slot, "mamba_pool_idx", None)
        # Read-only state-pool ownership metadata. These fields distinguish a
        # detached old version from a physically released slot.
        workers = _worker_sessions(scheduler)
        pool = getattr(workers, "pool", None)
        current = pool.published(session) if pool is not None else None
        leases = getattr(pool, "_leases", {}) if pool is not None else {}
        # Native SessionSlot is not a StatePool SlotHandle. Join by session,
        # then look up exact MEM generations, never by native slot index.
        lease_refs = int(leases.get(current, 0)) if current is not None else None
        deferred = getattr(workers, "deferred_slots", {}) if workers is not None else {}
        deferred_handles = deferred.get(session, ()) if deferred is not None else ()
        return {
            "session": anon(session),
            "instance": instance_of(scheduler, session),
            "read_mode": read_mode_of(scheduler, session),
            "mem_version": version,
            "published_version": _published_versions(scheduler).get(session),
            "current_published_slot": getattr(current, "slot", None),
            "current_published_generation": getattr(current, "generation", None),
            "current_published": current is not None if pool is not None else None,
            "lease_refs": lease_refs,
            "deferred_release": bool(deferred_handles) if workers is not None else None,
            "deferred_slots": len(deferred_handles) if workers is not None else None,
            "deferred_lease_refs": (
                sum(leases.get(h, 0) for h in deferred_handles) if pool is not None else None
            ),
            "kv_slot": getattr(slot, "req_pool_idx", None),
            "kv_committed_len": getattr(slot, "kv_committed_len", 0),
            "kv_allocated_len": allocated,
            "kv_protected_len": protected,
            "reclaimable_rows": int(rows),
            "reclaimable_pages": int(-(-rows // page)),
            "mamba_present": mamba is not None,
            "mamba_slots": _native_mamba_slots(cache, slot),
            "prefix_cover": getattr(slot, "kv_committed_len", 0),
            "last_active_ms": round(
                getattr(native, "last_active_time", 0.0) * 1000.0, 3
            ),
            "inflight": bool(getattr(native, "_inflight", False)),
            "native_present": native is not None,
        }

    @staticmethod
    def snapshot(scheduler, cache, decision, ordered, exclude) -> None:
        """Record who the reclaim loop could have taken, before it takes anyone."""
        if not ENABLED or decision is None:
            return
        controller = getattr(scheduler, "session_controller", None)
        rank = {session: index for index, (_, session) in enumerate(ordered)}
        slots = list(getattr(cache, "slots", {}).items())
        entries = []
        for session, slot in slots:
            entry = _slot_view(scheduler, cache, controller, session, slot)
            entry["lru_candidate"] = session in rank
            entry["lru_rank"] = rank.get(session)
            if not entry["native_present"]:
                entry["excluded"] = "native_expired"
            elif not slot.is_holding_kv:
                entry["excluded"] = "no_kv"
            elif session in exclude:
                entry["excluded"] = "protected_request"
            elif session not in rank:
                entry["excluded"] = "not_idle"
            else:
                entry["excluded"] = None
            entries.append(entry)
        entries.sort(key=lambda item: (item["lru_rank"] is None, item["lru_rank"] or 0))
        truncated = len(entries) > MAX_CANDIDATES
        if truncated:
            entries = entries[:MAX_CANDIDATES]
        decision["candidates"] = entries
        decision["candidate_total"] = len(slots)
        decision["candidates_truncated"] = truncated

    @staticmethod
    def _victim_prefix(scheduler, session, cover):
        """Token identity of the prefix the victim's rows covered, before release."""
        controller = getattr(scheduler, "session_controller", None)
        native = controller.get(session) if controller is not None else None
        node = None
        if native is not None and getattr(native, "req_nodes", None):
            node = next(iter(native.req_nodes.values()))
        if node is None or getattr(node, "req", None) is None:
            return None, "no_history"
        req = node.req
        ids = list(req.origin_input_ids) + list(getattr(req, "output_ids", ()) or ())
        if cover is None or cover <= 0:
            return None, "no_cover"
        capped = cover > len(ids)
        length = min(cover, len(ids))
        fp = fingerprint(ids, length)
        if fp is None:
            return None, "empty"
        fp["cover"] = int(cover)
        fp["history_shorter_than_cover"] = bool(capped)
        return fp, None

    @staticmethod
    def allocators(scheduler):
        """Public name for the cheap allocator reads recorded with each event."""
        if not ENABLED:
            return {}
        return _allocators(scheduler)

    @staticmethod
    def slot_view(scheduler, cache, session, slot):
        """Read-only pre-action view of session ownership and physical state."""
        if not ENABLED:
            return {}
        controller = getattr(scheduler, "session_controller", None)
        return _slot_view(scheduler, cache, controller, session, slot)

    @staticmethod
    def prefix_of(scheduler, session, cover):
        """Identity of the victim's covered prefix; call before the rows return."""
        if not ENABLED:
            return None, "disabled"
        return _victim_prefix(scheduler, session, cover)

    @staticmethod
    def note_release(
        scheduler,
        cache,
        decision,
        session,
        *,
        before,
        after,
        released,
        error=None,
        prefix=None,
        prefix_why=None,
        slot_version=None,
        slot_pool_idx=None,
        slot_before=None,
    ):
        """Record one release attempt; registers the pre-release prefix identity."""
        if not ENABLED or decision is None:
            return
        fp, why = prefix, prefix_why
        if error is not None:
            fp, why = None, "not_attempted"
        entry = {
            "session": anon(session),
            "instance": instance_of(scheduler, session),
            "read_mode": read_mode_of(scheduler, session),
            "released_rows": int(released or 0),
            "alloc_before": before,
            "alloc_after": after,
            "kv_rows_delta": (
                None
                if before.get("kv_rows_available") is None
                or after.get("kv_rows_available") is None
                else after["kv_rows_available"] - before["kv_rows_available"]
            ),
            "prefix": fp,
            "prefix_unknown_reason": why,
            "error": error,
            "slot_version": slot_version,
            "kv_slot": slot_pool_idx,
            "slot_before": slot_before,
            "predicted_release": (
                None if slot_before is None else {
                    "kv_rows": int(slot_before.get("reclaimable_rows", 0)),
                    "mamba_slots": slot_before.get("mamba_slots"),
                    "published_mem_slots": 0,
                }
            ),
            "system_delta": {
                key: (
                    after[key] - before[key]
                    if key in before and key in after
                    and isinstance(before[key], int) and isinstance(after[key], int)
                    else None
                )
                for key in ("kv_rows_available","req_rows_available","mamba_slots_available")
            },
            "version_at_release": _published_versions(scheduler).get(session),
        }
        if error is None:
            entry["victim"] = True
            released_version = _published_versions(scheduler).get(session)
            _reclaims[session] = {
                "decision_id": decision["decision_id"],
                "instance": entry["instance"],
                "read_mode": entry["read_mode"],
                "cover": fp["cover"] if fp else None,
                "hash": fp["hash"] if fp else None,
                "published_version": released_version,
            }
        decision["releases"].append(entry)

    @staticmethod
    def close_decision(scheduler, decision, *, reclaimed, retry_batch, trigger) -> None:
        if not ENABLED or decision is None:
            return
        admitted = False
        admitted_rids = []
        if retry_batch is not None:
            admitted_rids = [getattr(req, "rid", None) for req in retry_batch.reqs]
            admitted = getattr(trigger, "rid", None) in admitted_rids
        emit(
            "decision",
            decision_id=decision["decision_id"],
            sched_step=decision["sched_step"],
            waiting=decision["waiting"],
            gap=decision["gap"],
            trigger=decision["trigger"],
            protected=decision["protected"],
            alloc_before=decision["alloc_before"],
            alloc_after=_allocators(scheduler),
            candidates=decision["candidates"],
            candidate_total=decision["candidate_total"],
            candidates_truncated=decision["candidates_truncated"],
            releases=decision["releases"],
            reclaimed=bool(reclaimed),
            retry_ok=retry_batch is not None,
            trigger_admitted=admitted,
            admitted_rids=admitted_rids,
        )

    @staticmethod
    def _source_of(req, hit):
        if not hit:
            return "none"
        node = getattr(req, "last_node", None)
        if node is not None and node.__class__.__name__ == "_VirtualNode":
            return "session_slot"
        return "radix"

    @staticmethod
    def on_forward(scheduler, batch) -> None:
        """Emit one record per request whose prefill this batch actually runs."""
        if not ENABLED:
            return
        cache = getattr(scheduler, "tree_cache", None)
        published = _published_versions(scheduler)
        slots = getattr(cache, "slots", {}) or {}
        for req in getattr(batch, "reqs", ()) or ():
            session = getattr(req, "session", None)
            sid = getattr(session, "session_id", None)
            try:
                ids = req.get_fill_ids()
                hit = _prefix_len(req)
                slot = slots.get(sid)
                cover = getattr(slot, "kv_committed_len", None) if slot else None
                record = {
                    "rid": getattr(req, "rid", None),
                    "session": anon(sid),
                    "instance": instance_of(scheduler, sid),
                    "read_mode": read_mode_of(scheduler, sid),
                    "published_version": published.get(sid),
                    "slot_version": getattr(slot, "memory_version", None) if slot else None,
                    "kv_slot": getattr(slot, "req_pool_idx", None) if slot else None,
                    "slot_cover": cover,
                    "prompt_len": len(ids),
                    "physical_hit": int(hit),
                    "prefill_tokens": max(0, len(ids) - int(hit)),
                    "source": _source_of(req, hit),
                    "hit_prefix": fingerprint(ids, hit) if hit else None,
                    "extend_end": getattr(
                        getattr(req, "extend_range", None), "end", len(ids)
                    ),
                }
                reclaim = _reclaims.get(sid)
                if reclaim is not None:
                    record["reclaim"] = {
                        "decision_id": reclaim["decision_id"],
                        "cover": reclaim["cover"],
                        "version": reclaim["published_version"],
                    }
                    record["reclaim_verified_len"] = _verify(
                        ids,
                        reclaim,
                        record["published_version"],
                        record["read_mode"],
                        record["instance"],
                    )
                    if record["reclaim_verified_len"] == reclaim["cover"]:
                        # This turn's input really contains the released prefix, so
                        # the rows would have been reusable had they been kept.
                        _reclaims.pop(sid, None)
                record["slot_cleared_by_reclaim"] = hit == 0 and reclaim is not None
                emit("forward", **record)
            except Exception:  # noqa: BLE001 - observation only
                continue

    @staticmethod
    def _verify(ids, reclaim, version, read_mode, instance):
        """Compare this turn's head with the released prefix, in process."""
        if reclaim.get("cover") is None or reclaim.get("hash") is None:
            return "unknown"
        if reclaim.get("instance") is not None and reclaim.get("instance") != instance:
            return "unknown"
        if reclaim.get("read_mode") != read_mode:
            return "unknown"
        if version is not None and version != reclaim.get("published_version"):
            return "unknown"
        if len(ids) < reclaim["cover"]:
            return "unknown"
        fp = fingerprint(ids, reclaim["cover"])
        if fp is None or fp["hash"] != reclaim["hash"]:
            return "unknown"
        return int(reclaim["cover"])

    @staticmethod
    def lifecycle(action: str, session, **fields) -> None:
        if not ENABLED:
            return
        emit(
            "lifecycle",
            action=action,
            session=anon(session),
            **fields,
        )

    @staticmethod
    def tokenizer_event(kind: str, session, **fields) -> None:
        """A tokenizer-side record; written to its own file, never interleaved."""
        if not ENABLED:
            return
        emit(kind, _role="tokenizer", session=anon(session), **fields)

_allocators = Audit._allocators
_native_mamba_slots = Audit._native_mamba_slots
_prefix_len = Audit._prefix_len
_published_versions = Audit._published_versions
_slot_view = Audit._slot_view
_source_of = Audit._source_of
_verify = Audit._verify
_victim_prefix = Audit._victim_prefix
_worker_sessions = Audit._worker_sessions
allocators = Audit.allocators
anon = Audit.anon
close_decision = Audit.close_decision
emit = Audit.emit
enabled = Audit.enabled
fingerprint = Audit.fingerprint
instance_of = Audit.instance_of
lifecycle = Audit.lifecycle
note_gap = Audit.note_gap
note_release = Audit.note_release
on_forward = Audit.on_forward
open_decision = Audit.open_decision
prefix_of = Audit.prefix_of
read_mode_of = Audit.read_mode_of
slot_view = Audit.slot_view
snapshot = Audit.snapshot
tokenizer_event = Audit.tokenizer_event









# -- session metadata the worker already holds -------------------------------












# -- decision: the gap --------------------------------------------------------


























# -- forward: what the model actually saw ------------------------------------








# -- lifecycle: publish, reset, close, create --------------------------------




