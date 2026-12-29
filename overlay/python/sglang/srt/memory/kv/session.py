"""Pinned SGLang streaming-session ownership, used only on scheduler control.

The MemT memory slot and native KV slot have the same safe session ID. This
module does not enable radix sharing between different memory states.
"""

import logging

from sglang.srt.memory.protocol import SessionError
from sglang.srt.memory.runtime import audit

logger = logging.getLogger(__name__)



class Session:
    @staticmethod
    def _cache(scheduler):
        from sglang.srt.session.streaming_session import StreamingSession

        cache = scheduler.tree_cache
        if isinstance(cache, StreamingSession):
            return cache
        embedded = getattr(cache, "session", None)
        if isinstance(embedded, StreamingSession):
            return embedded
        raise SessionError("KV retention requires --enable-streaming-session")

    @staticmethod
    def open_kv(scheduler, session):
        from sglang.srt.managers.io_struct import OpenSessionReqInput

        _cache(scheduler)
        result = scheduler.session_controller.open(
            OpenSessionReqInput(
                session_id=session, capacity_of_str_len=0, streaming=True, timeout=None
            )
        )
        if not result.success:
            raise SessionError("Native KV session open failed or session already exists")

    @staticmethod
    def kv_status(scheduler, session):
        from sglang.srt.memory.protocol import prefix_fingerprint

        native = scheduler.session_controller.get(session)
        if native is None:
            raise SessionError("Native KV session expired")
        cache = _cache(scheduler)
        slot = cache.slots.get(session)
        shadow = getattr(cache, "shadow_slots", {}).get(session)
        shadow_ids = getattr(shadow, "prefix_token_ids", None)
        if not shadow_ids:
            shadow_ids = getattr(cache, "shadow_prefixes", {}).get(session)
        published = prefix_fingerprint(getattr(slot, "prefix_token_ids", None))
        candidate = prefix_fingerprint(shadow_ids)
        return {
            "mode": "native_streaming_session",
            "inflight": native._inflight,
            "resident": bool(slot and slot.is_holding_kv),
            "cached_tokens": slot.kv_committed_len if slot else 0,
            "prefix_tokens": published["prefix_tokens"],
            "prefix_hash": published["prefix_hash"],
            "shadow_resident": bool(shadow and shadow.is_holding_kv),
            "shadow_cached_tokens": shadow.kv_committed_len if shadow else 0,
            "shadow_memory_version": shadow.memory_version if shadow else None,
            "shadow_prefix_tokens": candidate["prefix_tokens"],
            "shadow_prefix_hash": candidate["prefix_hash"],
            # Observations, not a promise that all SWA historical rows exist.
            "req_pool_idx": slot.req_pool_idx if slot else None,
            "mamba_state_present": bool(slot and slot.mamba_pool_idx is not None),
        }

    @staticmethod
    def close_kv(scheduler, session):
        from sglang.srt.managers.io_struct import CloseSessionReqInput

        if kv_status(scheduler, session)["inflight"]:
            raise SessionError("Wait for native request retirement before KV release")
        scheduler.session_controller.close(CloseSessionReqInput(session_id=session))
        if session in scheduler.session_controller:
            raise SessionError("Native KV close has not completed")

    @staticmethod
    def reset_kv(scheduler, session, *, pending=None, operation=None):
        # Never infer successful close from a missing session. Only a recorded
        # close allows an open-only retry. The native session owns its history.
        if pending is not None and session in pending:
            if pending[session] != operation or scheduler.session_controller.get(session) is not None:
                raise SessionError("Conflicting native KV reopen")
        else:
            close_kv(scheduler, session)
            if pending is not None:
                pending[session] = operation
        open_kv(scheduler, session)
        if pending is not None:
            pending.pop(session, None)

    @staticmethod
    def reclaim_kv(scheduler, session):
        """Drop a session's physical KV rows, keeping it open and its history.

        ``reset_kv`` closes and reopens the native session, which throws away the
        token arrays the streaming append relies on. This path frees only the KV
        slot, so the next request still prepends the acknowledged context and is a
        full rebuild of the same input. Detach the native request's freed KV/Mamba
        references so no later path can touch memory the allocator already owns.
        """
        native = scheduler.session_controller.get(session)
        if native is None:
            raise SessionError("Native KV session expired")
        if native._inflight:
            raise SessionError("Wait for native request retirement before KV reclaim")
        cache = _cache(scheduler)
        released = cache.reclaim_session(session)
        if native.req_nodes:
            from sglang.srt.session.streaming_session import _detach_native_state

            _detach_native_state(next(iter(native.req_nodes.values())).req)
        return {"reclaimed": True, "released_tokens": released}

    @staticmethod
    def _pressure_candidates(scheduler, exclude):
        """Idle KV holders in LRU order. The one list the reclaim loop walks."""
        controller = getattr(scheduler, "session_controller", None)
        if controller is None:
            return None, []
        try:
            cache = _cache(scheduler)
        except SessionError:
            return None, []
        candidates = []
        for session, slot in cache.slots.items():
            if session in exclude or not slot.is_holding_kv:
                continue
            native = controller.get(session)
            if native is not None and controller.is_idle(session):
                candidates.append((native.last_active_time, session))
        candidates.sort()
        return cache, candidates

    @staticmethod
    def reclaim_idle_for_pressure(scheduler, exclude=(), decision=None) -> bool:
        """Return one idle session's KV, least recently used first.

        Called only when a prefill could not get tokens. Sessions named by waiting
        or running requests are excluded: reclaiming the caller's own KV just
        before it is read would spend work to lose reuse. The native session's
        ``last_active_time`` is the recency signal, so no separate LRU bookkeeping
        is needed when automatic Mem eviction is disabled.

        ``decision`` is an audit record (None when the audit is off). It observes
        the candidate list this loop already built, one step before release.
        """
        cache, candidates = _pressure_candidates(scheduler, exclude)
        if cache is None:
            return False
        if decision is not None:
            audit.snapshot(scheduler, cache, decision, candidates, exclude)
        for _, session in candidates:
            slot = cache.slots.get(session)
            cover = getattr(slot, "kv_committed_len", None) if slot is not None else None
            slot_version = getattr(slot, "memory_version", None) if slot is not None else None
            slot_pool_idx = getattr(slot, "req_pool_idx", None) if slot is not None else None
            slot_before = audit.slot_view(scheduler, cache, session, slot) if slot is not None else None
            prefix, prefix_why = audit.prefix_of(scheduler, session, cover)
            before = audit.allocators(scheduler)
            try:
                released = reclaim_kv(scheduler, session)["released_tokens"]
            except SessionError:
                audit.note_release(
                    scheduler,
                    cache,
                    decision,
                    session,
                    before=before,
                    after=audit.allocators(scheduler),
                    released=0,
                    error="session_error",
                    slot_before=slot_before,
                )
                continue
            if released <= 0:
                audit.note_release(
                    scheduler,
                    cache,
                    decision,
                    session,
                    before=before,
                    after=audit.allocators(scheduler),
                    released=0,
                    error="no_rows",
                    prefix=prefix,
                    prefix_why=prefix_why,
                    slot_before=slot_before,
                )
                continue
            _record_pressure_reclaim(scheduler, session)
            audit.note_release(
                scheduler,
                cache,
                decision,
                session,
                before=before,
                after=audit.allocators(scheduler),
                released=released,
                prefix=prefix,
                prefix_why=prefix_why,
                slot_version=slot_version,
                slot_pool_idx=slot_pool_idx,
                slot_before=slot_before,
            )
            return True
        return False

    @staticmethod
    def _record_pressure_reclaim(scheduler, session):
        """Book an internally triggered reclaim on the same account as a manual one.

        The control path only accounts actions that arrive over HTTP, but this
        reclaim fires inside the scheduler. Without this the released rows and the
        forced rebuild show up nowhere, so an experiment cannot tell a reclaim from
        an ordinary miss.
        """
        try:
            from sglang.srt.memory.ledger.stats import accounting

            stats = accounting(scheduler)
            if stats is None:
                return
            tenant = stats.tenant(session)
            stats.observe(session, tenant)
            stats.record_transaction(
                session, "kv_reclaim", tenant_id=tenant, scheduler=scheduler
            )
        except Exception:  # noqa: BLE001 - accounting never decides a result
            logger.warning("MemT pressure-reclaim accounting failed", exc_info=True)

_cache = Session._cache
_pressure_candidates = Session._pressure_candidates
_record_pressure_reclaim = Session._record_pressure_reclaim
close_kv = Session.close_kv
kv_status = Session.kv_status
open_kv = Session.open_kv
reclaim_idle_for_pressure = Session.reclaim_idle_for_pressure
reclaim_kv = Session.reclaim_kv
reset_kv = Session.reset_kv

















