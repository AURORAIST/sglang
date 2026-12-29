"""Session control channel and HTTP mount for matrix memory.

The wire protocol, leases, epochs and transactions come from the memory runtime
in ``sglang.srt.memory.runtime``; SGLang supplies the transport it already has:

* the scheduler dispatches a tagged ``GetInternalStateReq`` to the worker
  control, on the forward stream, after the previous step's writes are fenced;
* the tokenizer owns the correlated reply channel, so ``ControlChannel`` can
  await it on the same event loop that serves requests;
* the HTTP app mounts the control routes once, before the server starts.

This module is the only control entry: nothing is reached through a second
launcher, and no SGLang method is replaced — the two entry points below are the
ones a request dispatch table and a tokenizer dispatcher call.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
import uuid
from contextlib import nullcontext
from functools import wraps
from typing import Any, Optional

from fastapi import HTTPException, Request

logger = logging.getLogger(__name__)

_CONTROL_PREFIX = None

# SGLang-owned messages (audit, cross-rank publish echo). They never reach
# MemT's worker control, which would reject an unknown action.
AUDIT_PREFIX = "memt-audit-v1:"



class Control:
    @staticmethod
    def control_prefix() -> str:
        global _CONTROL_PREFIX
        if _CONTROL_PREFIX is None:
            from sglang.srt.memory.runtime.control import PREFIX

            _CONTROL_PREFIX = PREFIX
        return _CONTROL_PREFIX

    @staticmethod
    def is_control_rid(rid: Optional[str]) -> bool:
        return bool(rid) and rid.startswith(control_prefix())

    @staticmethod
    def is_audit_rid(rid: Optional[str]) -> bool:
        return bool(rid) and rid.startswith(AUDIT_PREFIX)

    @staticmethod
    def routes_memory_control(rid: Optional[str]) -> bool:
        """Both prefixes are answered by ``dispatch_control``; nothing else is."""
        return is_control_rid(rid) or is_audit_rid(rid)

    @staticmethod
    def audit_state(scheduler: Any, *, sampling: bool = False) -> dict:
        """Read-only accounting of every pool a session can hold.

        The numbers are the ones a leak check needs: what the allocator says is in
        use, and who is holding it (session slots vs requests in the batch).

        ``sampling=True`` is the high-frequency path (one call per batch): it
        returns only the pool numbers the space ledger integrates and skips the
        per-session views and the priced cost snapshot. Building those costs
        O(sessions) per call, so leaving them on the forward path would pollute the
        latency the same experiment is trying to measure.
        """
        state: dict = {
            "rank": scheduler.ps.dp_rank or 0,
            "timestamp_ns": time.time_ns(),
            "snapshot_id": uuid.uuid4().hex,
            "consistency": "best_effort",
        }

        if not sampling:
            from sglang.srt.memory.ledger.stats import registry

            # Cumulative bytes and failures of this rank's account.
            state["accounting"] = registry.summary()

            # CL1-CL5: Resource Cost Ledger Audit
            if hasattr(scheduler, "cost_tracker"):
                # Space accumulates on monotonic time; flushing with the wall-clock
                # audit timestamp would leave the last interval unaccounted.
                scheduler.cost_tracker.flush()
                from sglang.srt.ledger.integration import cost_snapshot

                # The ledger keeps quantities; pricing and tenant aggregation belong
                # to the ledger package, not to the memory control plane.
                state["cost_ledger"] = cost_snapshot(
                    scheduler.cost_tracker, registry.tenant
                )

        memory = getattr(scheduler, "memory", None)
        if not sampling:
            state["sessions"] = memory.audit() if memory is not None else {}

        # Shadow KV Audit (if enabled)
        shadow_kv = getattr(memory, "shadow_kv", None)
        if shadow_kv is not None:
            raw_shadow = shadow_kv.audit()
            state["shadow_kv"] = {
                "shadow_slots_total": raw_shadow["config"]["max_slots"],
                "shadow_slots_allocated": len(raw_shadow["ready"]),
                "shadow_slots_ready": sum(
                    1
                    for s in raw_shadow["ready"].values()
                    if s.get("cached_tokens", 0) > 0
                ),
                "shadow_slots_pending": len(raw_shadow["pending"]),
                "shadow_inflight": len(raw_shadow["inflight"]),
                "details": raw_shadow,
            }

        # Handle potentially old or external memory runtimes gracefully
        if memory is not None:
            try:
                state["memt_resources"] = memory.resource_snapshot()
            except (AttributeError, TypeError):
                state["memt_resources"] = {
                    "error": "resource_snapshot not supported by runtime"
                }

            vdq = getattr(scheduler, "vdq", None)
            if vdq is not None and not sampling:
                state["memt_vdq"] = vdq.snapshot()
            guard = getattr(scheduler, "fair_guard", None)
            if guard is not None and not sampling:
                # The guard's counters are the only place a TTFT/gap violation turns
                # into a scheduling action, so they belong in the stats view too.
                state["memt_fair_guard"] = guard.snapshot()

            worker = getattr(getattr(memory, "runtime", None), "worker_sessions", None)
            if worker is not None and not sampling:
                try:
                    state["memt_slots"] = worker.audit_slots()
                except (AttributeError, TypeError):
                    # Fallback implementation for old MemT baseline workers
                    pool = getattr(worker, "pool", None)
                    if pool is not None:
                        try:
                            state["memt_slots"] = {
                                "gpu_used": getattr(pool, "max_sessions", 0)
                                + getattr(pool, "max_commits", 0)
                                - getattr(pool, "free_slots", 0),
                                "active_leases": len(getattr(worker, "requests", {})),
                                "published": {
                                    s: {"slot": sl, "generation": 0}
                                    for s, sl in getattr(pool, "sessions", {}).items()
                                },
                            }
                        except Exception:
                            state["memt_slots"] = {"error": "audit_slots failed"}
                    else:
                        state["memt_slots"] = {}

        kv_allocator = getattr(scheduler, "token_to_kv_pool_allocator", None)
        if kv_allocator is not None:
            # Use native resource_snapshot if available (PR5-A3)
            if hasattr(kv_allocator, "resource_snapshot"):
                raw = kv_allocator.resource_snapshot()

                def _format_kv(snap: dict) -> dict:
                    cap = snap.get("capacity_units", 0)
                    alloc = snap.get("allocated_units", 0)
                    return {
                        "capacity_tokens": cap,
                        "allocated_tokens": alloc,
                        "available_tokens": snap.get("available_units", 0),
                        "capacity_bytes": snap.get("capacity_bytes", 0),
                        "allocated_bytes": snap.get("allocated_bytes", 0),
                        "utilization": round(alloc / cap, 4) if cap > 0 else 0,
                        "page_size": snap.get("page_size"), # Number of tokens per page
                        "entry_bytes": snap.get("allocated_bytes", 0) // alloc if alloc > 0 else 0,
                        "dtype": snap.get("dtype"),
                        "device": snap.get("device"),
                        "pool_type": "unified",
                    }

                if "full" in raw:
                    state["kv_resources"] = {
                        "full": _format_kv(raw["full"]),
                        "mamba": _format_kv(raw["mamba"]),
                    }
                else:
                    state["kv_resources"] = _format_kv(raw)

            total = getattr(kv_allocator, "size", None)
            available = kv_allocator.available_size()
            in_use = None if total is None else total - available
            active = _active_pool_idxs(scheduler)
            session_tokens = _cache_tokens(scheduler, active)
            req_tokens = _req_kv_tokens(scheduler)
            # Radix sharing is disabled for memory models; if it is not, tokens can
            # legitimately be held by the cache and cannot be attributed here.
            cache_tokens = (
                0 if getattr(scheduler.server_args, "disable_radix_cache", False) else None
            )
            attributable = (
                None
                if in_use is None or session_tokens is None or cache_tokens is None
                else session_tokens + req_tokens + cache_tokens
            )
            state["kv"] = {
                "total": total,
                "available": available,
                "in_use": in_use,
                "session_tokens": session_tokens,
                "req_tokens": req_tokens,
                "cache_tokens": cache_tokens,
                "unknown_tokens": None if attributable is None else in_use - attributable,
            }

        mamba = getattr(
            getattr(scheduler, "req_to_token_pool", None), "mamba_allocator", None
        )
        if mamba is not None:
            # Use native resource_snapshot if available (PR5-A3)
            raw_mamba = None
            if hasattr(mamba, "resource_snapshot"):
                raw_mamba = mamba.resource_snapshot()
            elif hasattr(
                getattr(mamba, "_multi_ended_allocator", None), "resource_snapshot"
            ):
                # UnifiedMambaSlotAllocator wraps a MultiEndedAllocator
                raw_mamba = mamba._multi_ended_allocator.resource_snapshot()

            if raw_mamba is not None:
                cap = raw_mamba.get("capacity_units", 0)
                alloc = raw_mamba.get("allocated_units", 0)
                state["mamba_resources"] = {
                    "capacity_slots": cap,
                    "allocated_slots": alloc,
                    "capacity_bytes": raw_mamba.get("capacity_bytes", 0),
                    "allocated_bytes": raw_mamba.get("allocated_bytes", 0),
                    "free_slots": raw_mamba.get("available_units", 0),
                    "utilization": round(alloc / cap, 4) if cap > 0 else 0,
                    "slot_bytes": raw_mamba.get("capacity_bytes", 0) // cap if cap > 0 else 0,
                    "device": raw_mamba.get("device"),
                }

            total = getattr(mamba, "size", None)
            available = mamba.available_size()
            active = _active_pool_idxs(scheduler)
            state["mamba"] = {
                "total": total,
                "available": available,
                "in_use": None if total is None else total - available,
                "session_slots": _cache_count(scheduler, active),
                "req_slots": _req_mamba_slots(scheduler),
            }

        # CL1: Space Cost Ledger Summary
        cost_tracker = getattr(scheduler, "cost_tracker", None)
        if cost_tracker is not None and not sampling:
            state["space_cost"] = cost_tracker.get_summary()

        return state

    @staticmethod
    def _active_pool_idxs(scheduler: Any) -> set:
        batches = [
            getattr(scheduler, "running_batch", None),
            getattr(scheduler, "last_batch", None),
        ]
        return {
            req.req_pool_idx
            for batch in batches
            for req in getattr(batch, "reqs", ())
            if getattr(req, "req_pool_idx", None) is not None
        }

    @staticmethod
    def _cache_count(scheduler: Any, active: set) -> Optional[int]:
        counter = _cache_accessor(scheduler, "session_held_mamba_slots")
        return None if counter is None else counter(active)

    @staticmethod
    def _cache_tokens(scheduler: Any, active: set) -> Optional[int]:
        counter = _cache_accessor(scheduler, "session_held_tokens")
        return None if counter is None else counter(active)

    @staticmethod
    def _cache_accessor(scheduler: Any, name: str):
        cache = getattr(scheduler, "tree_cache", None)
        if not hasattr(cache, name):
            cache = getattr(cache, "session", None)
        return getattr(cache, name, None)

    @staticmethod
    def _req_kv_tokens(scheduler: Any) -> int:
        return sum(
            int(getattr(getattr(req, "kv", None), "kv_allocated_len", 0) or 0)
            for req in getattr(getattr(scheduler, "running_batch", None), "reqs", ())
        )

    @staticmethod
    def _req_mamba_slots(scheduler: Any) -> int:
        from sglang.srt.memory.counts import count_buffer_slots, count_index_slots

        lazy = getattr(
            getattr(scheduler, "req_to_token_pool", None),
            "enable_mamba_extra_buffer_lazy",
            False,
        )
        total = 0
        for req in getattr(getattr(scheduler, "running_batch", None), "reqs", ()):
            total += count_index_slots(getattr(req, "mamba_pool_idx", None))
            total += count_buffer_slots(
                getattr(req, "mamba_ping_pong_track_buffer", None), lazy
            )
        return total

    @staticmethod
    def patch_memt_sglang_hooks(scheduler: Any) -> None:
        """Ensure MemT baseline hooks also perform SGLang accounting."""
        SchedulerClass = type(scheduler)
        from sglang.srt.memory.runtime.control import WorkerControl

        current_control = SchedulerClass.get_internal_state
        if getattr(current_control, "_memt_accounting_patch", False):
            return

        # If it's already patched by memt_sglang, wrap it.
        @wraps(current_control)
        def wrapped_get_internal_state(self, request):
            from sglang.srt.managers.io_struct import GetInternalStateReqOutput

            output = current_control(self, request)

            # Only accounting for memory control requests that succeeded
            if isinstance(output, GetInternalStateReqOutput) and is_control_rid(request.rid):
                state = output.internal_state
                if state.get("ok"):
                    # Extract envelope to get action and session
                    prefix = control_prefix()
                    try:
                        envelope = json.loads(request.rid[len(prefix) :])
                        action = envelope.get("action")
                        WorkerControl(self)._account(action, envelope)
                    except Exception:
                        # Accounting never decides a result
                        pass
            return output

        wrapped_get_internal_state._memt_accounting_patch = True
        SchedulerClass.get_internal_state = wrapped_get_internal_state
        logger.warning("Patched MemT baseline hooks to include SGLang accounting")

    @staticmethod
    def dispatch_control(scheduler: Any, recv_req: Any) -> Any:
        """Answer a memory control message addressed to this DP rank."""
        from sglang.srt.managers.io_struct import GetInternalStateReqOutput
        from sglang.srt.memory.protocol import UnknownSessionError
        from sglang.srt.memory.runtime.config import MIGRATION_ACTIONS

        rid = recv_req.rid or ""
        rank = scheduler.ps.dp_rank or 0
        result: dict = {"rank": rank, "ok": True, "result": None}
        # Set when the action started work whose reply has to be sent later.
        deferred = False
        prefix = AUDIT_PREFIX if is_audit_rid(rid) else control_prefix()
        try:
            envelope = json.loads(rid[len(prefix) :])
            if not isinstance(envelope, dict) or type(envelope.get("rank")) is not int:
                raise ValueError("Invalid memory control envelope")
        except ValueError as error:
            result.update(ok=False, error=str(error), error_type="ValueError")
            return GetInternalStateReqOutput(rid=rid, internal_state=result)

        # set_config mutates per-process runtime state (features._runtime_config,
        # scheduler.chunked_prefill_size); under TP every rank has its own copy
        # and admission runs on every rank, so it must execute on all of them,
        # not only the addressed DP rank.
        action_name = envelope.get("action", "")
        broadcast_to_tp = action_name in {
            "set_config",
            "set_budget",
            "set_eviction_hints",
        }

        if envelope["rank"] == rank or broadcast_to_tp:
            audit_slots = is_audit_rid(rid) and envelope.get("action") == "audit"
            if is_audit_rid(rid):
                try:
                    result["result"] = _run_audit(scheduler, envelope)
                except Exception as error:
                    result.update(
                        ok=False, error=str(error), error_type=type(error).__name__
                    )
            else:
                deferred = _run_control(scheduler, envelope, result, recv_req)
            values = [result]
            if (
                scheduler.ps.attn_tp_size > 1
                and envelope.get("action") not in MIGRATION_ACTIONS
            ):
                values: list[dict] = [{} for _ in range(scheduler.ps.attn_tp_size)]
                import torch

                torch.distributed.all_gather_object(
                    values, result, group=scheduler.attn_tp_cpu_group
                )
                result = next((value for value in values if not value["ok"]), result)
                if (
                    envelope.get("action") == "prepare"
                    and isinstance(envelope.get("request_id"), str)
                    and not result["ok"]
                ):
                    # A rank can fail prepare (e.g. allocation error) after its peers
                    # have installed leases. No request will be forwarded in that case.
                    retired = True
                    try:
                        execute_control(
                            scheduler,
                            {
                                "action": "fence",
                                "session": envelope["session"],
                                "request_id": envelope["request_id"],
                                "instance": envelope.get("instance"),
                            },
                        )
                    except UnknownSessionError:
                        pass
                    except (ValueError, RuntimeError, OSError):
                        retired = False
                    retire_votes = [None] * scheduler.ps.attn_tp_size
                    torch.distributed.all_gather_object(
                        retire_votes, retired, group=scheduler.attn_tp_cpu_group
                    )
                    if not all(retire_votes):
                        result = {
                            **result,
                            "error": "MemT TP request retirement is incomplete",
                            "error_type": "MigrationPending",
                        }
            if (
                audit_slots
                and result["ok"]
                and all("memt_slots" in value["result"] for value in values)
            ):
                result = {
                    **result,
                    "result": {
                        **result["result"],
                        "tp_memt_slots": [
                            {"tp_rank": tp_rank, **value["result"]["memt_slots"]}
                            for tp_rank, value in enumerate(values)
                        ],
                        "tp_memt_resources": [
                            {
                                "tp_rank": tp_rank,
                                **value["result"].get("memt_resources", {}),
                            }
                            for tp_rank, value in enumerate(values)
                        ],
                        "tp_accounting": [
                            {
                                "tp_rank": tp_rank,
                                **value["result"].get("accounting", {}),
                            }
                            for tp_rank, value in enumerate(values)
                        ],
                        "tp_kv_resources": [
                            {
                                "tp_rank": tp_rank,
                                **value["result"].get("kv_resources", {}),
                            }
                            for tp_rank, value in enumerate(values)
                            if "kv_resources" in value["result"]
                        ],
                        "tp_mamba_resources": [
                            {
                                "tp_rank": tp_rank,
                                **value["result"].get("mamba_resources", {}),
                            }
                            for tp_rank, value in enumerate(values)
                            if "mamba_resources" in value["result"]
                        ],
                        "tp_shadow_kv": [
                            {
                                "tp_rank": tp_rank,
                                **value["result"].get("shadow_kv", {}),
                            }
                            for tp_rank, value in enumerate(values)
                            if "shadow_kv" in value["result"]
                        ],
                    },
                }
            if envelope.get("action") == "stats" and result["ok"]:
                # Each TP rank keeps its own account. Merging inside the process
                # makes every reply identical, so the answer cannot depend on which
                # rank's reply the tokenizer happens to receive.
                from sglang.srt.memory.ledger.stats import merge_stats

                result = {
                    **result,
                    "result": merge_stats(
                        [value["result"] for value in values if value["ok"]]
                    ),
                }
        if deferred:
            # The reply is owed by the forward this message started. It is not an
            # answer, so it is marked and the tokenizer keeps waiting for the real
            # one instead of reading this as a failure.
            return GetInternalStateReqOutput(
                rid=rid, internal_state={"rank": rank, "ok": False, "deferred": True}
            )
        return GetInternalStateReqOutput(rid=rid, internal_state=result)

    @staticmethod
    def _run_audit(scheduler: Any, envelope: dict) -> Any:
        action = envelope.get("action")
        if action == "audit":
            return audit_state(scheduler)
        if action == "stats":
            from sglang.srt.memory.ledger.stats import registry

            tp_size = getattr(getattr(scheduler, "ps", None), "attn_tp_size", 1)
            return registry.get_stats(tp_size=tp_size, scheduler=scheduler)
        if action == "capacity":
            memory = getattr(scheduler, "memory", None)
            snapshot = getattr(memory, "capacity_snapshot", None)
            return snapshot() if callable(snapshot) else {}
        if action == "set_budget":
            memory = getattr(scheduler, "memory", None)
            runtime = getattr(memory, "runtime", None)
            worker = getattr(runtime, "worker_sessions", None)
            pool = getattr(worker, "pool", None)
            setter = getattr(pool, "set_published_budget", None)
            if not callable(setter):
                raise ValueError("MemT state pool does not support published budget")
            return setter(envelope.get("slots"))
        if action == "slot_observation":
            memory = getattr(scheduler, "memory", None)
            runtime = getattr(memory, "runtime", None)
            worker = getattr(runtime, "worker_sessions", None)
            pool = getattr(worker, "pool", None)
            observe = getattr(pool, "observation_snapshot", None)
            snapshot = (observe() if callable(observe) else {}) or {}
            eviction = getattr(getattr(worker, "residency", None), "eviction", None)
            policy = getattr(eviction, "policy", None)
            adaptive = getattr(policy, "adaptive_snapshot", None)
            if callable(adaptive):
                snapshot = {**snapshot, "eviction_policy": adaptive()}
            return snapshot
        if action == "set_eviction_hints":
            memory = getattr(scheduler, "memory", None)
            runtime = getattr(memory, "runtime", None)
            worker = getattr(runtime, "worker_sessions", None)
            eviction = getattr(getattr(worker, "residency", None), "eviction", None)
            policy = getattr(eviction, "policy", None)
            setter = getattr(policy, "set_hints", None)
            if not callable(setter):
                raise ValueError(
                    "MemT eviction policy does not support adaptive hints"
                )
            hints = setter(envelope.get("hints") or {})
            snapshot = getattr(policy, "adaptive_snapshot", None)
            return {
                "hints": hints,
                "policy": snapshot() if callable(snapshot) else {},
            }
        if action == "vdq":
            # One scheduler owns the ledger; no cross-rank merge is meaningful here.
            vdq = getattr(scheduler, "vdq", None)
            guard = getattr(scheduler, "fair_guard", None)
            if vdq is None and guard is None:
                return {"enabled": False}
            report = {} if vdq is None else dict(vdq.snapshot())
            report["enabled"] = True
            if guard is not None:
                # Fairness the operator can join against the two objectives: lanes,
                # yields, bounded deferrals and the deadline violations behind them.
                report["fair_guard"] = guard.snapshot()
            return report
        if action == "flush_retired":
            # Same account the ``stats`` action above reads, so the experiment's
            # reset and its view cannot disagree.
            from sglang.srt.memory.ledger.stats import registry

            return {"flushed": registry.flush_retired()}
        if action in ("publish_echo", "publish_confirm"):
            return _run_audit_control(scheduler, envelope)
        raise ValueError(f"Unknown memory audit action {action!r}")

    @staticmethod
    def _run_audit_control(scheduler: Any, envelope: dict) -> Any:
        """Run an invalidation action on the forward stream, like MemT control.

        ``publish_echo`` rewrites the version every streaming slot is checked
        against, so it has to observe the same ordering as a publish: it must not
        land in the middle of a forward that is still writing rows for this session.
        """
        memory = getattr(scheduler, "memory", None)
        action = envelope["action"]
        session = envelope["session"]
        stream = getattr(scheduler, "forward_stream", None)
        context = nullcontext()
        if stream is not None:
            import torch

            stream.synchronize()
            context = torch.cuda.stream(stream)
        with context:
            if memory is None:
                result = {"version": int(envelope.get("version") or 0), "fenced": []}
            elif action == "publish_echo":
                version = memory.echo_publish(session, envelope.get("version"))
                # A turn still running on the superseded state cannot be allowed to
                # finish and cache its rows as the new version.
                result = {
                    "version": version,
                    "fenced": _fence_session_requests(scheduler, session),
                }
            else:
                result = {"version": memory.confirm_invalidation(session), "fenced": []}
        if stream is not None:
            # Stamping a version can discard slots, which frees pool rows; the ack
            # must not leave before that release is ordered on the stream.
            stream.synchronize()
        return result

    @staticmethod
    def _fence_session_requests(scheduler: Any, session: str) -> list:
        """Abort in-flight requests that were computed against the old state.

        The enumeration mirrors ``Scheduler.abort_request``: overlap keeps the
        previous batch, pipeline parallel keeps one batch per microbatch, and a
        queued request has not run yet but would still be admitted under the old
        version. Searching only ``running_batch`` would miss all of those.
        """
        from sglang.srt.managers.io_struct import AbortReq

        batches = (
            [
                getattr(scheduler, "running_batch", None),
                getattr(scheduler, "last_batch", None),
            ]
            if getattr(scheduler.ps, "pp_size", 1) == 1
            else [*scheduler.running_mbs, *scheduler.mbs]
        )
        rids = []
        for batch in batches:
            for req in getattr(batch, "reqs", ()):
                if getattr(getattr(req, "session", None), "session_id", None) != session:
                    continue
                if req.finished() or req.rid in rids:
                    continue
                rids.append(req.rid)
        for req in getattr(scheduler, "waiting_queue", ()):
            if getattr(getattr(req, "session", None), "session_id", None) == session:
                if not req.finished() and req.rid not in rids:
                    rids.append(req.rid)
        # Requests waiting for a grammar to compile are queued by the grammar
        # manager, not by the scheduler, so they are in no batch and not necessarily
        # in the waiting queue yet.
        grammar_manager = getattr(scheduler, "grammar_manager", None)
        for req in getattr(grammar_manager, "grammar_queue", ()):
            if (
                not req.finished()
                and getattr(getattr(req, "session", None), "session_id", None) == session
                and req.rid not in rids
            ):
                rids.append(req.rid)
        # A chunked prefill is held outside every batch by the scheduler itself, so
        # it is invisible to the enumeration above.
        chunked = getattr(scheduler, "chunked_req", None)
        if (
            chunked is not None
            and not chunked.finished()
            and getattr(getattr(chunked, "session", None), "session_id", None) == session
            and chunked.rid not in rids
        ):
            rids.append(chunked.rid)
        for rid in rids:
            scheduler.abort_request(AbortReq(rid=rid))
        return rids

    @staticmethod
    def can_decouple_control(scheduler: Any, envelope: dict) -> bool:
        """Whether an action is CPU-only and may run beside an in-flight forward.

        ``status`` only reads worker-side bookkeeping. A query ``prepare`` pins
        an already Published slot and registers its request record; neither
        touches GPU memory. Admission must be able to complete without a slot
        transfer or eviction, because those enqueue GPU work and need the fence.
        """
        action = envelope.get("action")
        if action == "status":
            return True
        runner = getattr(scheduler, "tp_worker", None)
        model = getattr(getattr(runner, "model_runner", None), "model", None)
        runtime = getattr(model, "memt_runtime", None)
        sessions = getattr(runtime, "worker_sessions", None)
        if action == "create":
            # Lazy slot creation without a source only registers session
            # bookkeeping (and optionally opens native KV metadata). Reserving a
            # Published slot or cloning a source touches GPU state and stays
            # fenced.
            from sglang.srt.memory.runtime.config import lazy_slots_enabled

            if sessions is None or not lazy_slots_enabled():
                return False
            if envelope.get("source") is not None:
                return False
            session = envelope.get("session")
            if not isinstance(session, str) or not session:
                return False
            try:
                return not sessions.contains(session)
            except Exception:
                return False
        if action != "prepare":
            return False
        from sglang.srt.memory.protocol import MemoryRequest
        from sglang.srt.memory.runtime.config import coordinated_admission

        rid = envelope.get("request_id")
        if not isinstance(rid, str):
            return False
        try:
            request = MemoryRequest.from_rid(rid)
        except Exception:
            return False
        if request.operation != "query":
            return False
        if sessions is None:
            return False
        try:
            # Foreground prepare retires warm-ups, and a warm-up fence syncs the
            # forward stream; only decouple when there is no warm-up to retire.
            if any(
                record.request.operation == "shadow"
                for record in sessions.requests.values()
            ):
                return False
            residency = sessions.residency
            placement = None
            if residency is not None:
                placement = residency.admission_state(request.session)
            if placement == "dram_resident":
                return False
            if coordinated_admission(envelope):
                if residency is None or residency.eviction is None:
                    return False
                if (
                    placement == "unallocated"
                    and not sessions.pool.has_published_capacity()
                ):
                    return False
        except Exception:
            return False
        return True

    @staticmethod
    def decoupled_action(scheduler: Any, recv_req: Any) -> Optional[str]:
        """Return the action when this received message can run decoupled."""
        rid = getattr(recv_req, "rid", None)
        if not isinstance(rid, str) or not rid.startswith(Control.control_prefix()):
            return None
        try:
            envelope = json.loads(rid[len(Control.control_prefix()) :])
        except (TypeError, ValueError):
            return None
        if not isinstance(envelope, dict):
            return None
        action = envelope.get("action")
        if action not in ("create", "prepare", "status"):
            return None
        return action if Control.can_decouple_control(scheduler, envelope) else None

    @staticmethod
    def _run_control(
        scheduler: Any, envelope: dict, result: dict, recv_req: Any = None
    ) -> bool:
        """Run one control action; True when its reply is owed by a later forward."""
        memory = getattr(scheduler, "memory", None)
        publish = (
            recv_req is not None
            and envelope.get("action") == "publish"
            and memory is not None
        )
        try:
            if publish and memory.defer_publish(envelope, recv_req):
                # The transaction's payload runs as one forward now, so this publish
                # cannot answer until that forward and the promotion after it end.
                return True
            result["result"] = execute_control(scheduler, envelope)
        except (ValueError, RuntimeError, OSError) as error:
            result.update(ok=False, error=str(error), error_type=type(error).__name__)
        return False

    @staticmethod
    def execute_control(scheduler: Any, envelope: dict) -> Any:
        """Run one control action between steps, on the forward stream.

        Every control entry point goes through here: the dispatch table, session
        open/close, and request retirement. A control operation may publish or
        retire state the previous forward was still writing, so it must not run
        concurrently with one.
        """
        from sglang.srt.memory.runtime.config import (
            MIGRATION_ACTIONS,
            coordinated_admission,
        )
        from sglang.srt.memory.runtime.control import worker_control

        memory = getattr(scheduler, "memory", None)
        stream = getattr(scheduler, "forward_stream", None)
        action = envelope.get("action")
        decoupled = Control.can_decouple_control(scheduler, envelope)
        # Publish is the second half of a commit; time the control round trip so
        # the VDQ layer can price a commit end to end, not just its prefill.
        publish_started = time.monotonic() if action == "publish" else None
        voted = action in MIGRATION_ACTIONS or coordinated_admission(envelope)
        ok = False
        result: Any = None
        if memory is not None:
            memory.before_control(envelope)
        try:
            context = nullcontext()
            if stream is not None and not decoupled:
                import torch

                # Migration synchronizes as part of its TP phase vote. A rank may not
                # fail outside the vote while its peers are inside that collective.
                if not voted and action != "fence":
                    stream.synchronize()
                context = torch.cuda.stream(stream)
            with context:
                previous = getattr(scheduler, "_memt_decoupled_control", False)
                scheduler._memt_decoupled_control = decoupled
                try:
                    result = worker_control(scheduler, envelope)
                finally:
                    scheduler._memt_decoupled_control = previous
                    if stream is not None and not voted and not decoupled:
                        stream.synchronize()
            ok = True
        finally:
            if memory is not None:
                memory.after_control(envelope, ok)
        if ok and action == "create" and memory is not None:
            # A control-plane create without native KV never passes through the
            # SessionController open hook. Register version ownership directly;
            # native KV retention remains the open hook's responsibility.
            session = envelope["session"]
            if not memory.handles(session):
                memory._adopt(session)
        if ok and action == "publish":
            try:
                with context:
                    worker = scheduler.tp_worker.model_runner.model.memt_runtime
                    worker.worker_sessions.release_deferred(envelope["session"])
            except (AttributeError, RuntimeError) as error:
                logger.warning("Deferred MemT Slot cleanup after publish: %s", error)
        if ok and memory is not None and envelope.get("action") == "publish":
            # The barrier needs the version this rank reached, so the other ranks
            # can be required to reach the same one instead of "at least one".
            version = memory.published.get(envelope["session"])
            if version is not None and isinstance(result, dict):
                result = {**result, "published_version": version}
        vdq = getattr(scheduler, "vdq", None)
        if ok and publish_started is not None and vdq is not None:
            duration = time.monotonic() - publish_started
            vdq.observe_publish(duration)
            if (getattr(vdq, "planner", None) is not None
                    and getattr(getattr(scheduler,"ps",None),"attn_tp_rank",0)==0):
                vdq.planner.published_seconds[vdq._tenant_of(envelope["session"])] += duration
        return result

    @staticmethod
    def install_tokenizer_control(manager: Any) -> Any:
        """Give the tokenizer manager the correlated control channel MemT expects."""
        from sglang.srt.managers.io_struct import GetInternalStateReqOutput
        from sglang.srt.memory.runtime.control import ControlChannel

        channel = getattr(manager, "memt_control", None)
        if channel is not None:
            return channel
        channel = ControlChannel(manager)
        manager.memt_control = channel
        manager.memt_audit_pending = {}
        manager.memt_pending_barriers = set()
        original = manager._result_dispatcher

        def dispatch(message: Any) -> Any:
            rid = getattr(message, "rid", None)
            if isinstance(message, GetInternalStateReqOutput) and is_audit_rid(rid):
                future = manager.memt_audit_pending.get(rid)
                if future is not None and not future.done():
                    # Every DP rank answers a broadcast control request, but only the
                    # addressed rank executes it. An early empty reply from another
                    # rank must not complete the future as version/result zero.
                    expected_rank = json.loads(rid[len(AUDIT_PREFIX) :])["rank"]
                    state = message.internal_state or {}
                    if state.get("rank") == expected_rank:
                        manager.memt_audit_pending.pop(rid, None)
                        future.set_result(state)
                return None
            if isinstance(message, GetInternalStateReqOutput) and is_control_rid(rid):
                if (message.internal_state or {}).get("deferred"):
                    # The action is still running; the reply follows once it ends.
                    return None
                if _is_publish_reply(rid, message):
                    # Delivered by the barrier once every rank confirmed, never here.
                    _barrier_publish(manager, rid, message, channel)
                    return None
                return channel.receive(message)
            return original(message)

        manager._result_dispatcher = dispatch
        return channel

    @staticmethod
    async def call_rank(manager: Any, rank: int, action: str, **payload) -> Any:
        """Run one SGLang-owned action on one scheduler rank and await its reply."""
        from uuid import uuid4

        from sglang.srt.managers.io_struct import GetInternalStateReq

        rid = AUDIT_PREFIX + json.dumps(
            {"id": uuid4().hex, "rank": rank, "action": action, **payload},
            separators=(",", ":"),
        )
        future = asyncio.get_running_loop().create_future()
        manager.memt_audit_pending[rid] = future
        try:
            manager.auto_create_handle_loop()
            manager._dispatch_to_scheduler(GetInternalStateReq(rid=rid))
            async with asyncio.timeout(_AUDIT_TIMEOUT_SECONDS):
                state = await future
        finally:
            manager.memt_audit_pending.pop(rid, None)
        if not state.get("ok"):
            raise RuntimeError(state.get("error") or "memory control failed")
        return state["result"]

    @staticmethod
    def _is_publish_reply(rid: str, message: Any) -> bool:
        state = getattr(message, "internal_state", None) or {}
        if not state.get("ok"):
            return False
        try:
            envelope = json.loads(rid[len(control_prefix()) :])
        except ValueError:
            return False
        return envelope.get("action") == "publish"

    @staticmethod
    def _barrier_publish(manager: Any, rid: str, message: Any, channel: Any) -> None:
        """Hold the publish reply until every other rank applied the invalidation.

        A session's memory lives on one rank, but streaming slots can exist on any
        rank that served a turn for it. Handing the reply back immediately would let
        a client start the next turn while another rank still holds rows built
        before the publish, so the reply is delivered by ``_echo_and_confirm`` only
        after every rank reports the published version.
        """
        envelope = json.loads(rid[len(control_prefix()) :])
        target = int(
            (message.internal_state.get("result") or {}).get("published_version") or 0
        )
        dp_size = int(getattr(manager.server_args, "dp_size", 1) or 1)
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            if dp_size <= 1:
                channel.receive(message)
                return
            # Without a loop the fan-out cannot happen; reporting success would be
            # the fake barrier again, so this has to fail closed.
            state = dict(getattr(message, "internal_state", None) or {})
            state.update(
                ok=False,
                error="publish echo requires an event loop when dp_size > 1",
                error_type="SessionError",
            )
            message.internal_state = state
            channel.receive(message)
            return
        task = loop.create_task(
            _echo_and_confirm(manager, envelope, message, channel, target)
        )
        manager.memt_pending_barriers.add(task)
        task.add_done_callback(manager.memt_pending_barriers.discard)

    @staticmethod
    async def _echo_and_confirm(
        manager: Any, envelope: dict, message: Any, channel: Any, target: int
    ) -> None:
        session = envelope["session"]
        dp_size = int(getattr(manager.server_args, "dp_size", 1) or 1)
        try:
            for rank in range(dp_size):
                if rank == envelope["rank"]:
                    continue
                result = await call_rank(
                    manager, rank, "publish_echo", session=session, version=target
                )
                applied = int((result or {}).get("version") or 0)
                if applied != target:
                    raise RuntimeError(
                        f"rank {rank} applied version {applied}, expected {target}"
                    )
            # The owner keeps the session blocked until it learns the fan-out is
            # complete, so a failure below leaves it fail-closed instead of open.
            await call_rank(manager, envelope["rank"], "publish_confirm", session=session)
        except BaseException as error:
            # A rank that did not confirm may still hold pre-publish rows: the
            # publish must not be reported as globally successful.
            state = dict(getattr(message, "internal_state", None) or {})
            state.update(
                ok=False,
                error=f"publish echo failed: {error}",
                error_type="SessionError",
            )
            message.internal_state = state
            logger.warning("Publish barrier failed for %s: %s", session, error)
        finally:
            channel.receive(message)

    @staticmethod
    def memory_identity(model_config: Any, server_args: Any) -> dict:
        """Static identity MemT's session service reports and validates against."""
        from collections.abc import Mapping

        from sglang.srt.memory.config import hf_value

        hf_config = getattr(model_config, "hf_config", None)
        section = hf_value(hf_config, "memt")
        runtime = hf_value(hf_config, "memt_runtime")
        if not isinstance(runtime, dict):
            raise ValueError("HF config requires a top-level memt_runtime object")
        from sglang.srt.memory.runtime.config import RuntimeConfig

        pools = RuntimeConfig.from_hf_config(hf_config).pools()

        def section_value(key: str) -> Any:
            if isinstance(section, Mapping):
                return section.get(key)
            return getattr(section, key, None)

        chunk_tokens = section_value("chunk_tokens")
        if chunk_tokens is None:
            raise ValueError("HF config memt section requires chunk_tokens")
        max_prefill = getattr(server_args, "max_prefill_tokens", None) or chunk_tokens
        architectures = getattr(hf_config, "architectures", None) or []
        return {
            "schema_version": 1,
            "model": architectures[0] if architectures else type(model_config).__name__,
            "chunk_tokens": int(chunk_tokens),
            "max_prefill_tokens": int(max_prefill),
            "memt_runtime": dict(runtime),
            "pools": pools,
            "snapshot_identity": os.environ.get("MEMT_HF_SNAPSHOT_IDENTITY"),
            "memory_encoding": os.environ.get("MEMT_MEMORY_ENCODING"),
        }

    @staticmethod
    def install_http_routes(
        http_server: Any, model_config: Any, server_args: Any, tokenizer_manager: Any = None
    ):
        """Mount ``/memt/*`` on the running app, before it starts serving.

        Idempotent: a second installation would add a middleware layer that admits
        every generate request twice. The memory protocol is mounted here and only
        here; there is no second launcher that mounts it earlier.
        """
        from sglang.srt.memory.runtime.http import install_http

        app = getattr(http_server, "app", None)
        identity = memory_identity(model_config, server_args)
        dp_size = int(getattr(server_args, "dp_size", 1) or 1)
        # Audit routes are SGLang's own read-only additions, so they are installed
        # even if the protocol routes are already present.
        if tokenizer_manager is not None and app is not None:
            _install_audit_route(app, tokenizer_manager, dp_size)
        if app is not None and any(
            getattr(route, "path", None) == "/memt/capabilities" for route in app.routes
        ):
            return None
        return install_http(http_server, identity, dp_size=dp_size)

    @staticmethod
    def _install_audit_route(app: Any, manager: Any, dp_size: int) -> None:
        """Expose per-rank accounting and invalidation retry to acceptance tests.

        Both routes reveal session identifiers and pool internals, so they exist
        only when ``MEMT_AUDIT_TOKEN`` is set and require it in a header.
        """
        token = os.environ.get("MEMT_AUDIT_TOKEN")
        if not token:
            return

        def authorize(request: Request) -> None:
            if request.headers.get("x-memt-audit-token") != token:
                raise HTTPException(status_code=404)

        if not any(getattr(route, "path", None) == "/memt/audit" for route in app.routes):

            async def audit(request: Request) -> dict:
                authorize(request)
                try:
                    return {
                        "ranks": [
                            await call_rank(manager, rank, "audit") for rank in range(dp_size)
                        ]
                    }
                except Exception as e:
                    logger.exception("Error in /memt/audit")
                    return {"error": str(e), "type": type(e).__name__}

            app.add_api_route("/memt/audit", audit, methods=["GET"])

        if not any(
            getattr(route, "path", None) == "/memt/invalidation/confirm"
            for route in app.routes
        ):

            async def confirm(request: Request) -> dict:
                """Retry the KV invalidation fan-out without re-running the publish.

                MemT removes a published transaction, so a failed fan-out cannot be
                repaired by publishing again; only the invalidation is repeatable.
                """
                authorize(request)
                session = request.query_params.get("session")
                if not session:
                    raise HTTPException(status_code=400, detail="session is required")
                states = [
                    await call_rank(manager, rank, "audit") for rank in range(dp_size)
                ]
                owner = next(
                    (state for state in states if session in state["sessions"]["attached"]),
                    None,
                )
                if owner is None:
                    raise HTTPException(status_code=409, detail="unknown session")
                target = int(owner["sessions"]["published"].get(session, 0))
                for rank in range(dp_size):
                    if rank == owner["rank"]:
                        continue
                    result = await call_rank(
                        manager, rank, "publish_echo", session=session, version=target
                    )
                    applied = int((result or {}).get("version") or 0)
                    if applied != target:
                        raise HTTPException(
                            status_code=409,
                            detail=f"rank {rank} applied {applied}, expected {target}",
                        )
                await call_rank(manager, owner["rank"], "publish_confirm", session=session)
                return {"session": session, "version": target}

            app.add_api_route("/memt/invalidation/confirm", confirm, methods=["POST"])

_active_pool_idxs = Control._active_pool_idxs
_barrier_publish = Control._barrier_publish
_cache_accessor = Control._cache_accessor
_cache_count = Control._cache_count
_cache_tokens = Control._cache_tokens
_echo_and_confirm = Control._echo_and_confirm
_fence_session_requests = Control._fence_session_requests
_install_audit_route = Control._install_audit_route
_is_publish_reply = Control._is_publish_reply
_req_kv_tokens = Control._req_kv_tokens
_req_mamba_slots = Control._req_mamba_slots
_run_audit = Control._run_audit
_run_audit_control = Control._run_audit_control
_run_control = Control._run_control
audit_state = Control.audit_state
call_rank = Control.call_rank
control_prefix = Control.control_prefix
dispatch_control = Control.dispatch_control
execute_control = Control.execute_control
install_http_routes = Control.install_http_routes
install_tokenizer_control = Control.install_tokenizer_control
is_audit_rid = Control.is_audit_rid
is_control_rid = Control.is_control_rid
memory_identity = Control.memory_identity
patch_memt_sglang_hooks = Control.patch_memt_sglang_hooks
routes_memory_control = Control.routes_memory_control







































_AUDIT_TIMEOUT_SECONDS = 60.0














