"""Correlated control messages on SGLang's existing typed control channel.

GetInternalStateReq.rid carries the versioned JSON envelope. Ordinary messages
retain native handling. There is no new pickle message, socket or global flush.
"""

import asyncio
import json
import logging
import os
import re
import time
from uuid import uuid4

from sglang.srt.memory.protocol import (
    SNAPSHOT_FORMAT,
    CapacityError,
    MemoryRequest,
    PublishedCapacityError,
    RestoreRequired,
    SessionError,
    UnknownSessionError,
    validate_boolean,
)
from sglang.srt.memory.runtime.config import (
    MIGRATION_ACTIONS,
    control_timeout_seconds,
    coordinated_admission,
    host_capacity_bytes,
)
from sglang.srt.memory.kv.session import (
    close_kv,
    kv_status,
    open_kv,
    reclaim_kv,
    reset_kv,
)
from sglang.srt.memory.metrics import observe_placement, observe_publish
from sglang.srt.memory.runtime.snapshots import load_snapshot, save_snapshot
from sglang.srt.memory.ledger.stats import accounting, registry
from sglang.srt.memory.lifecycle.states import CommitPhase, RequestPhase
from sglang.srt.memory.resource import PoolKind
from sglang.srt.memory.resource.adapters import kv_bytes_per_token

PREFIX = "memt-control-v1:"

logger = logging.getLogger(__name__)



class Control:
    @staticmethod
    def _query_read_tokens(scheduler, request) -> int:
        """Token mass a query actually read: the prefix its slot already held.

        A query RID carries no length, so billing ``request.length or 0`` charged
        every cache hit with zero tokens. The ledger could then count hits but never
        price one, which is exactly the value a shadow warm-up is supposed to earn.
        """
        if request.length:
            return request.length
        try:
            return int(kv_status(scheduler, request.session).get("cached_tokens") or 0)
        except SessionError:
            return 0

    @staticmethod
    def worker_control(scheduler, envelope):
        worker = WorkerControl(scheduler)
        worker._decoupled = bool(
            getattr(scheduler, "_memt_decoupled_control", False)
        )
        return worker.dispatch(envelope)

_query_read_tokens = Control._query_read_tokens
worker_control = Control.worker_control


# Actions that change which sessions hold a GPU slot, so the placement gauges
# are re-read after them.
PLACEMENT_ACTIONS = frozenset(
    {"create", "close", "publish", "evict", "restore", "ensure_gpu", "make_gpu_room"}
)
# Auto restore and victim eviction run inside coordinated begin/prepare, so
# those actions can also change placement even though the envelope names are
# not migration verbs.
RESIDENCY_ACTIONS = PLACEMENT_ACTIONS | {"prepare", "begin"}


class ControlChannel:
    def __init__(self, manager, *, timeout=None):
        self.manager = manager
        self.timeout = control_timeout_seconds() if timeout is None else timeout
        self.pending = {}

    async def call(self, rank, action, **payload):
        from sglang.srt.managers.io_struct import GetInternalStateReq

        rid = PREFIX + json.dumps(
            {
                "id": uuid4().hex,
                "rank": rank,
                "action": action,
                # Scheduler-side publish timing needs the moment this message
                # left the caller: the wait before the scheduler reads it is
                # client-observed latency that no in-scheduler stage captures.
                "enqueued_ns": time.monotonic_ns(),
                **payload,
            },
            separators=(",", ":"),
        )
        future = asyncio.get_running_loop().create_future()
        self.pending[rid] = (rank, future)
        try:
            self.manager.auto_create_handle_loop()
            self.manager._dispatch_to_scheduler(GetInternalStateReq(rid=rid))
            async with asyncio.timeout(self.timeout):
                result = await future
            if not result["ok"]:
                # The worker reports type(error).__name__ (hooks.py). Anything
                # not named here collapses to SessionError, which silently
                # erases the one distinction recovery depends on: whether the
                # session is absent or merely busy. UnknownSessionError must be
                # mapped explicitly or _recover can never see it over the wire.
                error_type = {
                    "ValueError": ValueError,
                    "CapacityError": CapacityError,
                    "PublishedCapacityError": PublishedCapacityError,
                    "RestoreRequired": RestoreRequired,
                    "UnknownSessionError": UnknownSessionError,
                    "MigrationPending": TimeoutError,
                }.get(result.get("error_type"), SessionError)
                raise error_type(result["error"])
            return result["result"]
        finally:
            self.pending.pop(rid, None)

    def receive(self, message):
        pending = self.pending.get(message.rid)
        value = message.internal_state
        if value.get("deferred"):
            # The worker started work of its own and has not made a reply yet;
            # resolving now would report an unfinished action as its outcome.
            return
        if pending and value["rank"] == pending[0] and not pending[1].done():
            pending[1].set_result(value)


class WorkerControl:
    def __init__(self, scheduler):
        self.scheduler = scheduler
        self.runtime = scheduler.tp_worker.model_runner.model.memt_runtime
        self.sessions = self.runtime.worker_sessions
        self._residency_seen = {}
        if self.sessions.residency is None:
            capacity = host_capacity_bytes()
            if capacity:
                from sglang.srt.memory.system import new_tier_manager

                self.sessions.residency = new_tier_manager(self.sessions, capacity)

    def _reset_identity(self, envelope):
        sid = envelope["session"]
        return (self.sessions.instances.get(sid), envelope["action"],
                envelope.get("transaction"), envelope.get("memory_read"),
                envelope.get("enabled"))

    def _reset_native(self, envelope):
        reset_kv(self.scheduler, envelope["session"],
                 pending=self.sessions.pending_kv_reopen,
                 operation=self._reset_identity(envelope))

    def _guard_reopen(self, envelope):
        sid = envelope.get("session")
        pending = getattr(self.sessions, "pending_kv_reopen", {}).get(sid)
        if pending is None:
            return
        action = envelope["action"]
        self.sessions.require(sid, envelope.get("instance"))
        if pending[0] != self.sessions.instances.get(sid):
            raise SessionError("Native KV reopen belongs to another instance")
        if action in ("status", "fence"):
            return
        if self.scheduler.session_controller.get(sid) is not None:
            raise SessionError("Conflicting native session during KV reopen")
        if action == "close":
            return
        if action == "abort" and pending[1] == "publish" and pending[2] == envelope.get("transaction"):
            return
        if pending != self._reset_identity(envelope):
            raise SessionError("Native KV reopen required; retry original action or close")

    def dispatch(self, envelope):
        decoupled = getattr(self, "_decoupled", False)
        handlers = {
            "set_budget": "_set_budget",
            "set_eviction_hints": "_set_eviction_hints",
            "create": "_create",
            "begin": "_begin",
            "prepare": "_prepare",
            "fence": "_fence",
            "rewind": "_rewind",
            "publish": "_publish",
            "abort": "_abort",
            "status": "_status",
            "memory_read": "_memory_read",
            "kv_reset": "_kv_reset",
            "kv_reclaim": "_kv_reclaim",
            "reset": "_reset",
            "close": "_close",
            "export": "_export",
            "import": "_import",
            "evict": "_migrate",
            "restore": "_migrate",
            "ensure_gpu": "_migrate",
            "make_gpu_room": "_migrate",
            "set_config": "_set_config",
        }
        action = envelope["action"]
        if action not in handlers:
            raise ValueError("Unknown MemT control action")
        self._guard_reopen(envelope)
        instance = envelope.get("instance")
        if (
            instance is not None
            and not coordinated_admission(envelope)
            and action not in MIGRATION_ACTIONS | {"create"}
        ):
            session = envelope["session"]
            if action != "close" or self.sessions.contains(session):
                self.sessions.require(session, instance)
        start_ns = time.monotonic_ns()
        policy = getattr(self.scheduler, "vdq", None)
        rows = envelope.get("vdq_plan") if action == "prepare" else None
        if rows is not None:
            from sglang.srt.memory.planning import validate_plan
            validate_plan(rows)
            if not getattr(getattr(policy, "params", None), "multi_version", False):
                raise ValueError("memt_plan requires enabled VDQ multiversion")
            sid = envelope["session"]
            if rows[0][0] != self.scheduler.memory.published.get(sid, 0):
                raise SessionError("VDQ plan has a stale or unpublished base")
        if action == "begin":
            result = self._begin(envelope)
        elif action == "prepare":
            result = self._prepare(envelope)
        else:
            result = getattr(self, handlers[action])(envelope)
        if action == "prepare" and getattr(policy, "planner", None) is not None:
            if getattr(getattr(self.scheduler,"ps",None),"attn_tp_rank",0)==0:
                policy.planner.prepared_at(
                    envelope["request_id"], start_ns / 1e9,
                    enqueued_ns=envelope.get("enqueued_ns"),
                )
                admission = envelope.get("admission")
                if isinstance(admission, dict):
                    try:
                        policy.planner.note_admission(
                            envelope.get("request_id"),
                            session=envelope.get("session"),
                            info=admission,
                        )
                    except Exception:  # noqa: BLE001 - telemetry never decides a result
                        logger.warning("MemT admission telemetry failed", exc_info=True)
        if getattr(getattr(policy, "params", None), "multi_version", False):
            sid = envelope.get("session")
            if action in ("publish", "abort", "close", "reset", "import", "create"):
                policy.forecasts.pop(sid, None)
            elif action == "prepare":
                op = MemoryRequest.from_rid(envelope["request_id"]).operation
                if rows is not None:
                    policy.forecasts[sid] = (rows, op, envelope.get("transaction"))
                elif op != "shadow":
                    old = policy.forecasts.get(sid)
                    # A merged forward keeps its own buffered transaction's plan.
                    if not (old and op == old[1] == "commit" and old[2]
                            and old[2] == envelope.get("transaction")):
                        policy.forecasts.pop(sid, None)
        duration_ns = time.monotonic_ns() - start_ns
        envelope["_duration_ns"] = duration_ns

        if result is None:
            if action == "close":
                result = {"status": "closed"}
            else:
                session = envelope["session"]
                result = {
                    **self.sessions.status(session),
                    "memory_read": self.sessions.memory_read[session],
                }
        try:
            self._account(action, envelope)
        except Exception:  # noqa: BLE001 - accounting never decides a result
            logger.warning("MemT accounting failed for action %s", action, exc_info=True)
        terminal = getattr(self.scheduler, "terminal_delivery", None)
        if terminal is not None and action in ("fence", "status"):
            if action == "fence" and getattr(terminal, "inline_retirement", False):
                self._include_retirement(envelope, result, terminal)
            terminal.control_done(envelope, result, time.monotonic_ns())
        return result

    def _account(self, action, envelope):
        """Write this rank's share of the account once the action completed.

        The account lives here on purpose: this is the process that ranks
        sessions for eviction, so a counter kept by the tokenizer would never be
        read by the policy that needs it.

        Query and commit traffic is counted on the fence, because that is where
        the tokenizer states whether the request completed or was given up: a
        prepared request that never ran must not look like a read or a write.
        """
        stats = accounting(self.scheduler)
        session = envelope.get("session")
        if not isinstance(session, str):
            return
        tenant = envelope.get("tenant_id")
        instance = envelope.get("instance")
        duration_ns = envelope.get("_duration_ns", 0)
        # The counters are one account per DP rank, but the tenant binding is
        # the scheduling identity and has to be identical on every TP rank.
        if action == "close":
            registry.forget_tenant(session)
        else:
            registry.learn_tenant(session, tenant)
        if stats is None:
            return
        if action == "create":
            stats.bind(session, tenant, envelope.get("instance"))
        elif action == "close":
            # The lifecycle ended: retire the account instead of observing it,
            # or /memt/stats keeps listing a session that no longer exists.
            stats.release(session, tenant_id=tenant, instance=instance)
            self._residency_seen.pop(session, None)
            stats.drop_session(session)
            return
        else:
            stats.observe(session, tenant)
        if action in ("begin", "publish", "abort"):
            stats.record_transaction(
                session,
                action,
                tenant_id=tenant,
                scheduler=self.scheduler,
                duration_ns=duration_ns,
                transaction_id=envelope.get("transaction"),
                instance=instance,
                stages=envelope.get("_stages"),
                kv_reset=bool(envelope.get("_kv_reset", False)),
            )
            stats.track_lifecycle(
                "commit",
                envelope.get("transaction"),
                {
                    "begin": CommitPhase.CANDIDATE,
                    "publish": CommitPhase.PUBLISHED,
                    "abort": CommitPhase.ABORTED,
                }[action],
            )
            if action == "publish":
                observe_publish()
                self._credit_publish_slot(stats, session, tenant)
        elif action == "prepare":
            stats.track_lifecycle(
                "request", envelope.get("request_id"), RequestPhase.PREFILL
            )
        elif action == "fence":
            self._account_request(stats, envelope, tenant)
        elif action in ("kv_reset", "reset", "kv_reclaim"):
            stats.record_transaction(
                session,
                action,
                tenant_id=tenant,
                scheduler=self.scheduler,
                duration_ns=duration_ns,
                instance=instance,
            )
        elif action == "evict":
            # CL7: rows left the GPU without a read. Token counts are not part
            # of the migration envelope, so the eviction is counted here and
            # the bytes are priced by the migration domain.
            from sglang.srt.ledger.integration import record_cache_eviction

            record_cache_eviction(
                getattr(self.scheduler, "cost_tracker", None), session, reason="evict"
            )
        if action in RESIDENCY_ACTIONS:
            self._observe_placement()
            self._sync_residency(stats)

    def _set_budget(self, envelope):
        pool = getattr(self.sessions, "pool", None)
        setter = getattr(pool, "set_published_budget", None)
        if not callable(setter):
            raise ValueError("MemT state pool does not support published budget")
        return setter(envelope.get("slots"))

    def _set_eviction_hints(self, envelope):
        residency = getattr(self.sessions, "residency", None)
        eviction = getattr(residency, "eviction", None)
        policy = getattr(eviction, "policy", None)
        setter = getattr(policy, "set_hints", None)
        if not callable(setter):
            raise ValueError(
                "MemT eviction policy does not support adaptive hints"
            )
        return setter(envelope.get("hints") or {})

    def _credit_publish_slot(self, stats, session, tenant):
        """只有发布槽确实满额时，publish 才算“占到别人腾出的槽”。

        记账发生在 handler 返回之后，因此这里只能看到发布后的占用；用
        ``>= max_published`` 判断，宁可漏记（落成 unclaimed）也不虚记得益。
        """
        pool = getattr(self.sessions, "pool", None)
        if pool is None:
            return
        occupied = len(getattr(pool, "sessions", {}) or {})
        capacity = int(
            getattr(pool, "published_budget", None)
            or getattr(pool, "max_published", 0)
            or 0
        )
        if capacity and occupied >= capacity:
            stats.transfers.take(session=session, tenant=tenant or "")

    def _record_kv_release(self, session, tokens):
        """KV 回收是独立的受损事件：Mem 槽还在，但这一版 KV 没了。

        代价此刻不可知（取决于下次是否重放），所以只记 token 与字节，ns 记 0，
        汇总里用 harm_tokens 呈现，不用假的时长充数。
        """
        stats = accounting(self.scheduler)
        if stats is None or not tokens:
            return
        stats.transfers.release(
            session=session,
            tenant=stats.tenant_of.get(
                session, stats.retired_tenant.get(session, "")
            ),
            bytes=0,
            cost_ns=0,
            pool=PoolKind.KV,
            tokens=int(tokens),
            units=int(tokens),
        )

    def _account_request(self, stats, envelope, tenant):
        outcome = envelope.get("outcome")
        if outcome not in ("completed", "aborted"):
            # A recovery fence does not describe a client request.
            return
        request_id = envelope.get("request_id")
        stats.track_lifecycle("request", request_id, RequestPhase.DECODE)
        stats.track_lifecycle(
            "request",
            request_id,
            RequestPhase.FENCED if outcome == "completed" else RequestPhase.ABORTED,
        )
        request = MemoryRequest.from_rid(envelope["request_id"])
        instance = envelope.get("instance")
        prompt_tokens = envelope.get("prompt_tokens")
        reused_tokens = envelope.get("reused_tokens")
        latency_ms = float(envelope.get("latency_ms") or 0.0)
        at_ns = envelope.get("arrival_ns")
        if outcome == "aborted":
            stats.record_abort(
                request.session,
                request.operation,
                tenant_id=tenant,
                nonce=request.nonce,
                instance=instance,
            )
            return
        if request.operation == "commit":
            transaction = self.sessions.transactions.get(request.session)
            stats.record_commit(
                request.session,
                tokens_written=request.length or 0,
                tenant_id=tenant,
                reused_tokens=reused_tokens or 0,
                nonce=request.nonce,
                transaction_id=transaction.id if transaction is not None else None,
                instance=instance,
                duration_ms=latency_ms,
                at_ns=at_ns,
            )
            return
        read_tokens = (
            int(prompt_tokens)
            if isinstance(prompt_tokens, int)
            else _query_read_tokens(self.scheduler, request)
        )
        stats.record_query(
            request.session,
            tokens_read=read_tokens,
            tenant_id=tenant,
            scheduler=self.scheduler,
            prompt_tokens=read_tokens,
            reused_tokens=int(reused_tokens or 0),
            nonce=request.nonce,
            instance=instance,
            duration_ms=latency_ms,
            at_ns=at_ns,
        )
        if request.session not in self.runtime.kv_sessions:
            return
        # A query that can continue from retained KV did not pay to re-read it.
        try:
            status = kv_status(self.scheduler, request.session)
        except SessionError:
            # Accounting must never turn a completed fence into a failure.
            return
        hit = bool(status["resident"])
        stats.record_kv_event(
            request.session,
            hit=hit,
            tenant_id=tenant,
            tokens=read_tokens,
            scheduler=self.scheduler,
            instance=instance,
        )
        if not hit:
            # The session holds committed KV but it is not resident: the rows
            # were evicted, so this prefill is a rebuild rather than a cold
            # first pass. The enum is passed, not a label: the tracker keys on
            # ``RecomputeReason`` values ("eviction_miss"), so a hand-written
            # string would land in the unknown bucket.
            from sglang.srt.ledger.events.schema import RecomputeReason

            stats.record_recompute(
                request.session,
                tokens=read_tokens,
                tenant_id=tenant,
                scheduler=self.scheduler,
                reason=RecomputeReason.EVICTION,
                instance=instance,
            )

    def _record_place(self, stats, session, tenant, instance, resident, parked):
        pool = self.sessions.pool
        # ``nbytes`` covers every slot in the pool; one session holds one slot.
        slots = pool.max_published + pool.max_commits
        slot_bytes = (pool.nbytes // slots) if slots else 0
        stats.record_residency(
            session,
            "matrix",
            slot_bytes if resident else 0,
            tenant_id=tenant,
            instance=instance,
        )
        kv_bytes = 0
        per_token = kv_bytes_per_token(self.scheduler)
        if per_token:
            try:
                kv_bytes = int(kv_status(self.scheduler, session)["cached_tokens"]) * per_token
            except Exception:  # noqa: BLE001 - a session without KV holds none
                kv_bytes = 0
        stats.place_session(
            session,
            mem_bytes=slot_bytes if resident else 0,
            kv_bytes=kv_bytes,
        )
        residency = self.sessions.residency
        host = residency.host if residency is not None else None
        stats.record_residency(
            session,
            "host",
            host.slot_bytes if (host is not None and parked) else 0,
            tenant_id=tenant,
            instance=instance,
        )

    def _sync_residency(self, stats):
        """Close changed residency intervals for every session on the worker.

        A slot's bytes only change when placement changes. Coordinated
        begin/prepare can restore the acting session or evict victims inside
        their handler, so watching only the acting session would leave those
        transitions unbilled; reconciling the small active session set against
        the last recorded placement keeps byte-seconds exact.
        """
        pool = self.sessions.pool
        residency = self.sessions.residency
        cold = set(getattr(residency, "cold", {}) or ())
        active = set(getattr(self.sessions, "instances", {}) or ()) | set(pool.sessions) | cold
        for session in sorted(active):
            try:
                resident = pool.published(session) is not None
            except (SessionError, KeyError):
                resident = False
            parked = session in cold
            if self._residency_seen.get(session) == (resident, parked):
                continue
            tenant = stats.tenant_of.get(session) or stats.retired_tenant.get(session) or ""
            instance = (
                getattr(self.sessions, "instances", {}).get(session)
                or stats.instance_of.get(session)
            )
            self._record_place(stats, session, tenant, instance, resident, parked)
            self._residency_seen[session] = (resident, parked)

    def _observe_placement(self):
        pool = self.sessions.pool
        published = sum(
            1 for session in pool.sessions if pool.published(session) is not None
        )
        residency = self.sessions.residency
        host = residency.host if residency is not None else None
        observe_placement(published, host.used_slots() if host is not None else 0)

    def _create(self, envelope):
        session = envelope["session"]
        self.sessions.create(
            session,
            envelope.get("source"),
            memory_read=envelope.get("memory_read", True),
            instance=envelope.get("instance"),
        )
        if envelope.get("retain_kv"):
            try:
                open_kv(self.scheduler, session)
            except BaseException:
                self.sessions.reset(session, close=True)
                raise
            self.runtime.kv_sessions.add(session)

    def _begin(self, envelope):
        decoupled = getattr(self, "_decoupled", False)
        session = envelope["session"]
        transaction = envelope["transaction"]
        memory = getattr(self.scheduler, "memory", None)
        base_version = (
            memory.get_published_version(session)
            if memory is not None and hasattr(memory, "get_published_version")
            else None
        )
        return self._with_gpu_capacity(
            envelope,
            lambda: self.sessions.begin(
                session, transaction, base_version=base_version
            ),
            decoupled=decoupled,
        )

    def _prepare(self, envelope):
        decoupled = getattr(self, "_decoupled", False)
        request = MemoryRequest.from_rid(envelope["request_id"])
        if request.operation != "shadow":
            # Foreground work always wins over a speculative candidate prefill.
            # The admission token is shared by every session on this rank, so a
            # warm-up started for another session must yield too: it only ever
            # ran to fill slack, and a warm-up that cannot finish before this
            # submit has no value to anyone.
            self._retire_shadow_requests(request.session)
            self._retire_all_shadow_requests()
            memory = getattr(self.scheduler, "memory", None)
            if memory is not None:
                memory.before_native_prepare(request)
        return self._with_gpu_capacity(
            envelope,
            lambda **options: self.sessions.prepare(
                envelope["request_id"],
                envelope.get("transaction"),
                **options,
                receipt=envelope.get("receipt"),
                # Carried only by a commit segment whose forward is the
                # publish's: it names the tokens that segment contributes.
                payload=envelope.get("input_ids"),
            ),
            decoupled=decoupled,
        )

    def _retire_shadow_requests(self, session):
        rids = [
            (rid, record)
            for rid, record in self.sessions.requests.items()
            if record.request.operation == "shadow"
            and record.request.session == session
        ]
        for rid, record in rids:
            self._retire(record.request.session, rid)

    def _retire_all_shadow_requests(self):
        """Yield every warm-up: they hold the token the foreground submit needs."""
        rids = [
            (rid, record)
            for rid, record in self.sessions.requests.items()
            if record.request.operation == "shadow"
        ]
        for rid, record in rids:
            self._retire(record.request.session, rid)

    def _with_gpu_capacity(self, envelope, operation, *, decoupled=False):
        if not coordinated_admission(envelope):
            return operation()

        residency = self.sessions.residency
        session = envelope["session"]
        instance = envelope.get("instance")
        admission_id = envelope["admission_id"]
        if not isinstance(admission_id, str) or not re.fullmatch(
            r"[A-Za-z0-9_.-]{1,128}", admission_id
        ):
            raise ValueError("Invalid MemT admission_id")
        if residency is None or residency.eviction is None:
            raise SessionError("Coordinated MemT admission requires automatic eviction")
        from sglang.srt.memory.mem.residency import MigrationPending

        residency._check_topology(self.scheduler)
        begin = envelope["action"] == "begin"
        stream = getattr(self.scheduler, "forward_stream", None)

        empty_read = None

        def inspect():
            nonlocal empty_read
            self.sessions.require(session, instance)
            placement = residency.admission_state(session)
            if begin:
                needed = self.sessions.needs_begin(session, envelope["transaction"])
            else:
                request = MemoryRequest.from_rid(envelope["request_id"])
                if request.session != session or request.operation != "query":
                    raise ValueError("Coordinated prepare requires the addressed Query")
                if self.sessions.has_active_request(session):
                    raise SessionError("Session has an active request")
                empty_read = self.sessions.empty_reads.prove(
                    self.sessions, self.scheduler, session, instance, placement
                )
                needed = empty_read is None
            # A decoupled CPU-only admission must not wait for an in-flight
            # forward; the caller already proved it needs no slot transfer.
            if stream is not None and not decoupled:
                stream.synchronize()
            return needed, placement, self.sessions.pool.has_published_capacity()

        votes = residency._vote(self.scheduler, inspect)
        needed, placement, _ = votes[0]
        if any(vote[:2] != (needed, placement) for vote in votes):
            raise MigrationPending("TP ranks disagree on MemT admission preconditions")
        if needed and placement == "dram_resident":
            if decoupled:
                raise MigrationPending(
                    "Decoupled admission requires a GPU-resident session"
                )
            self._run_migration(
                {**envelope, "action": "ensure_gpu"}, admission_id, None
            )
        elif (
            needed and placement == "unallocated" and not all(vote[2] for vote in votes)
        ):
            if decoupled:
                raise PublishedCapacityError("No free MemT Published GPU slot")
            residency.make_gpu_room(
                self.scheduler, session, admission_id, instance=instance
            )

        def admit():
            try:
                if empty_read is not None:
                    return operation(empty_read=empty_read)
                return operation()
            finally:
                if stream is not None and not decoupled:
                    try:
                        stream.synchronize()
                    except RuntimeError as error:
                        raise MigrationPending(
                            "MemT admission synchronization failed"
                        ) from error

        def undo_admission():
            if begin:
                if session in self.sessions.transactions:
                    self.sessions.abort(session, envelope["transaction"])
            else:
                self._retire(session, envelope["request_id"])
            if placement == "unallocated":
                self.sessions.pool.release(session)

        # No other scheduler message runs between freeing capacity and pinning
        # the Published slot (or opening the transaction) on any TP rank.
        try:
            residency._vote(self.scheduler, admit)
        except MigrationPending:
            raise
        except (SessionError, ValueError):
            if needed or empty_read is not None:
                residency._vote(self.scheduler, undo_admission, pending=True)
            raise

    def _retire(self, session, rid=None):
        ids = self.sessions.fence(session, rid)
        stream = getattr(self.scheduler, "forward_stream", None)
        if stream is not None and ids:
            stream.synchronize()
        abort = getattr(self.scheduler, "abort_request", None)
        if abort is not None and ids:
            from sglang.srt.managers.io_struct import AbortReq

            for key in ids:
                abort(AbortReq(rid=key))
        shadow = getattr(getattr(self.scheduler, "memory", None), "shadow", None)
        if shadow is not None:
            for key in ids:
                # A warm-up killed here never reaches a batch result: a chunked
                # prefill is dropped by the scheduler's own abort path. Close its
                # bookkeeping now so the session can warm again later.
                shadow.on_request_retired(key)
        if stream is not None and ids:
            stream.synchronize()
        self.sessions.finalize_release(ids)

    def _include_retirement(self, envelope, result, terminal):
        """Observe native KV after a completed worker fence, before the next batch.

        A failed or ambiguous observation leaves the usual separate status poll.
        No release, counter mutation or client-visible acknowledgement is guessed.
        """
        sid = envelope["session"]
        pending = terminal.pending.get(sid)
        if (not pending or envelope.get("outcome") != "completed" or not isinstance(result,dict)
                or sid not in self.runtime.kv_sessions or sid in getattr(self.sessions,"pending_kv_reopen",{})
                or not envelope.get("instance") or not envelope.get("request_id")
                or pending[:2] != (envelope["request_id"], envelope["instance"])
                or self.sessions.instances.get(sid) != envelope["instance"]):
            return
        try:
            observed = self._status(envelope)
        except SessionError:
            # A normal status read will recheck identity and surface a real error.
            return
        kv = observed.get("kv") if isinstance(observed, dict) else None
        if isinstance(kv,dict) and kv.get("inflight") is False and not kv.get("history_lost"):
            result["native_retirement"] = {
                "instance": envelope["instance"], "request_id": envelope["request_id"],
                "session": sid, "kv": kv,
            }

    def _fence(self, envelope):
        self.sessions.require(envelope["session"])
        self._retire(envelope["session"], envelope.get("request_id"))

    def _rewind(self, envelope):
        """Undo the writes a preempted commit slice left in its candidate."""
        self.sessions.require(envelope["session"])
        self.sessions.rewind(envelope["request_id"])

    def _migrate(self, envelope):
        migration_id = envelope.get("migration_id")
        version = envelope.get("expected_version")
        if not isinstance(migration_id, str) or not re.fullmatch(
            r"[A-Za-z0-9_.-]{1,128}", migration_id
        ):
            raise ValueError("Invalid MemT migration_id")
        if version is not None and (type(version) is not int or version < 0):
            raise ValueError("expected_version must be a nonnegative integer")
        if self.sessions.residency is None:
            raise CapacityError("MemT Host state pool is disabled")
        if envelope["action"] == "make_gpu_room":
            return self.sessions.residency.make_gpu_room(
                self.scheduler,
                envelope["session"],
                migration_id,
                instance=envelope.get("instance"),
            )
        return self._run_migration(envelope, migration_id, version)

    def _run_migration(self, envelope, migration_id, version):
        from sglang.srt.memory.mem.residency import MigrationPending

        session = envelope["session"]
        residency = self.sessions.residency
        memory = getattr(self.scheduler, "memory", None)

        def close():
            self._close(envelope)
            if memory is not None:
                memory.close(session, native_released=True)

        def finish_close():
            if residency.finish_deferred_close(self.scheduler, session, close):
                raise UnknownSessionError("MemT session closed during migration")

        try:
            result = residency.migrate(
                self.scheduler,
                session,
                envelope["action"],
                migration_id,
                version,
                instance=envelope.get("instance"),
                request_id=envelope.get("request_id"),
            )
        except MigrationPending:
            raise
        except (SessionError, ValueError):
            finish_close()
            raise
        finish_close()
        # A replay returns the original outcome, which can differ from the
        # session's latest placement after a subsequent migration.
        current = residency.state(session)
        if result["residency"] != current:
            return {**result, "current_residency": current}
        return result

    def _publish(self, envelope):
        session = envelope["session"]
        memory_read = envelope.get("memory_read")
        memory = getattr(self.scheduler, "memory", None)
        stages: dict = {}
        kv_reset = False
        enqueued = envelope.get("enqueued_ns")
        if isinstance(enqueued, int):
            stages["queue_wait"] = round(
                (time.monotonic_ns() - enqueued) / 1e6, 3
            )
        mark = time.monotonic()

        def lap(name):
            nonlocal mark
            now = time.monotonic()
            stages[name] = round((now - mark) * 1000, 3)
            mark = now

        try:
            self.sessions.require_gpu_access(session)
            lap("admit")
            self._retire_shadow_requests(session)
            lap("retire_shadow")
            if self.sessions.has_active_request(session):
                raise SessionError("Fence completed requests before publishing")
            lap("active_check")
            current_version = (
                memory.get_published_version(session)
                if memory is not None and hasattr(memory, "get_published_version")
                else None
            )
            if session in self.runtime.kv_sessions:
                # Reject stale bases, invalid receipts and pinned generations
                # before native close.
                self.sessions.validate_publish(
                    session,
                    envelope["transaction"],
                    current_version=current_version,
                )
                self._reset_native(envelope)
                kv_reset = True
            lap("reset_kv")
            self.sessions.publish(
                session,
                envelope["transaction"],
                current_version=current_version,
            )
            lap("publish")
            if memory_read is not None:
                self.sessions.set_memory_read(session, memory_read)
        finally:
            if memory is not None:
                memory.record_publish_timing(session, stages)
            # The accounting pass runs after this handler returns and needs the
            # same stages and reset outcome; carry them on the envelope.
            envelope["_stages"] = stages
            envelope["_kv_reset"] = kv_reset
            # CL8: the same stages are the publish domain's waiting cost.
            from sglang.srt.ledger.integration import record_publish

            record_publish(
                getattr(self.scheduler, "cost_tracker", None), session, stages
            )
            if os.environ.get("MEMT_DEBUG_PUBLISH_STAGES") == "1":
                # Stage split is the only way to attribute a cold publish
                # without a profiler attached to the worker process.
                logger.info("publish stages %s session=%s", stages, session)

    def _abort(self, envelope):
        session = envelope["session"]
        self.sessions.transaction(session, envelope["transaction"])
        self._retire(session)
        pending = getattr(self.sessions, "pending_kv_reopen", {})
        resume = pending.get(session)
        if resume is not None:
            if resume[1:3] != ("publish", envelope["transaction"]):
                raise SessionError("Mismatched pending publish")
            # Recovery fences and aborts an open transaction. Reopen the empty
            # native session before discarding the candidate, so retry is safe.
            reset_kv(self.scheduler, session, pending=pending, operation=resume)
        self.sessions.abort(session, envelope["transaction"])
        if resume is not None:
            return {**self.sessions.status(session),
                    "memory_read": self.sessions.memory_read[session],
                    "native_history_lost": True}

    def _status(self, envelope):
        session = envelope["session"]
        self.sessions.require(session)
        result = {
            **self.sessions.status(session),
            "memory_read": self.sessions.memory_read[session],
        }
        if self.sessions.residency is not None:
            result["residency"] = self.sessions.residency.state(session)
            operation = self.sessions.residency.active.get(session)
            if operation is not None:
                result["migration_id"] = operation.id
        else:
            result["residency"] = (
                "gpu_resident"
                if self.sessions.pool.published(session)
                else "unallocated"
            )
        memory = getattr(self.scheduler, "memory", None)
        result["published_version"] = memory.published.get(session, 0) if memory else 0
        actual = getattr(self.scheduler, "max_total_num_tokens", None)
        if actual is not None:
            allocator = self.scheduler.token_to_kv_pool_allocator
            result["native_kv_capacity"] = {
                "full_tokens": actual,
                "swa_tokens": getattr(allocator, "_size_swa", None),
                "requested_full_tokens": self.scheduler.server_args.max_total_tokens,
            }
        if session in getattr(self.sessions, "pending_kv_reopen", {}):
            result["kv_recovery"] = "reopen_required"
            result["kv"] = {"inflight": False, "resident": False,
                            "history_lost": True, "mode": "reopen_required"}
        elif session in self.runtime.kv_sessions:
            result = {**result, "kv": kv_status(self.scheduler, session)}
        return result

    def _set_config(self, envelope):
        """Hot-swap tile / query-chunks on this scheduler rank.

        Called via ControlChannel from the HTTP layer so a single running
        service can sweep experiment arms without restarting.  Only hot-path
        knobs (prefill_tile, QUERY_CHUNKS flag, chunked_prefill_size) are
        honoured; startup-only knobs (GC freeze, CUDA graph) reject here.
        """
        from sglang.srt.memory.runtime import features

        # Validate a proposed runtime change before altering either live limit.
        sched = self.scheduler
        vdq = getattr(sched, "vdq", None)
        align = getattr(sched, "truncation_align_size", None)
        if align is not None and vdq is not None and vdq.planner.execution_window is not None:
            tile = envelope.get("prefill_tile")
            chunk = envelope.get("chunked_prefill_size")
            features.tail_alignment(
                align, backend=sched.server_args.attention_backend, explicit=True,
                tile=features.prefill_tile() if tile is None else int(tile),
                page=sched.page_size, window=vdq.planner.execution_window is not None,
                chunk=sched.chunked_prefill_size if chunk is None else int(chunk),
            )
        updated = {}
        tile = envelope.get("prefill_tile")
        if tile is not None:
            tile = int(tile)
            if tile < 0:
                raise ValueError("prefill_tile must be >= 0")
            features.set_runtime("prefill_tile", tile)
            updated["prefill_tile"] = tile
        qchunks = envelope.get("query_chunks")
        if qchunks is not None:
            features.set_runtime("enabled:QUERY_CHUNKS", 1 if qchunks else 0)
            updated["query_chunks"] = bool(qchunks)
        chunk = envelope.get("chunked_prefill_size")
        if chunk is not None:
            self.scheduler.chunked_prefill_size = int(chunk)
            updated["chunked_prefill_size"] = int(chunk)
        shrink = envelope.get("continuation_shrink")
        if shrink is not None:
            if type(shrink) is not bool and shrink not in (0, 1):
                raise ValueError("continuation_shrink must be a bool")
            features.set_runtime("continuation_shrink", 1 if shrink else 0)
            updated["continuation_shrink"] = bool(shrink)
        # Re-validate tile/chunk relationship after any change.
        current_tile = features.prefill_tile()
        current_chunk = getattr(self.scheduler, "chunked_prefill_size", None)
        if current_tile and current_chunk and current_chunk < current_tile:
            if "prefill_tile" in updated:
                features.runtime_config().pop("prefill_tile", None)
            raise ValueError(
                f"chunked_prefill_size={current_chunk} < prefill_tile={current_tile}"
            )
        return {
            "prefill_tile": current_tile,
            "query_chunks": features.enabled("QUERY_CHUNKS"),
            "chunked_prefill_size": current_chunk,
            "continuation_shrink": features.continuation_shrink(),
            "updated": updated,
        }

    def _memory_read(self, envelope):
        session = envelope["session"]
        self.sessions.require(session)
        if self.sessions.residency is not None:
            self.sessions.residency.require_available(session)
        enabled = envelope["enabled"]
        if session in self.sessions.transactions or self.sessions.has_active_request(
            session
        ):
            raise SessionError("Reading policy requires an idle session")
        if session in self.runtime.kv_sessions:
            self._reset_native(envelope)
        self.sessions.set_memory_read(session, enabled)
        return {"memory_read": enabled}

    def _kv_reset(self, envelope):
        session = envelope["session"]
        if self.sessions.residency is not None:
            self.sessions.residency.require_available(session)
        if session not in self.runtime.kv_sessions:
            raise SessionError("Session does not retain native KV")
        self._retire_shadow_requests(session)
        self._reset_native(envelope)

    def _kv_reclaim(self, envelope):
        """Release a session's physical KV without closing or resetting it.

        Only an idle session may be reclaimed: freeing rows an in-flight
        request is decoding on would corrupt the scheduler. The MemT matrix and
        the native token history both survive, so this is the safe "return the
        GPU rows" operation, not a session reset.
        """
        session = envelope["session"]
        if self.sessions.residency is not None:
            self.sessions.residency.require_available(session)
        if session not in self.runtime.kv_sessions:
            raise SessionError("Session does not retain native KV")
        self.sessions.require(session)
        if self.sessions.has_active_request(session):
            raise SessionError("KV reclaim requires an idle session")
        self._retire_shadow_requests(session)
        result = reclaim_kv(self.scheduler, session)
        self._record_kv_release(session, result.get("released_tokens", 0))
        from sglang.srt.memory.runtime import audit

        audit.lifecycle(
            "kv_reclaim",
            session,
            source="control",
            instance=self.sessions.instances.get(session),
            released_rows=result.get("released_tokens"),
            read_mode=self.sessions.memory_read.get(session),
        )
        return {
            **self.sessions.status(session),
            "kv": kv_status(self.scheduler, session),
            **result,
        }

    def _reset(self, envelope):
        session = envelope["session"]
        self.sessions.require_gpu_access(session)
        self._retire(session)
        if session in self.runtime.kv_sessions:
            self._reset_native(envelope)
        self.sessions.reset(session)

    def _close(self, envelope):
        session = envelope["session"]
        residency = self.sessions.residency
        if residency is not None:
            memory = getattr(self.scheduler, "memory", None)
            if session in residency.active and (
                memory is not None and session in memory._closing
            ):
                residency.pending_close.add(session)
            residency.require_available(session)
        self._retire(session)
        if session in self.runtime.kv_sessions:
            if session not in getattr(self.sessions, "pending_kv_reopen", {}):
                close_kv(self.scheduler, session)
            # The native close callback may already have removed this entry.
            self.runtime.kv_sessions.discard(session)
        self.sessions.reset(session, close=True)


    def _snapshot_slot(self, envelope, *, require_transaction):
        session = envelope["session"]
        self.sessions.require_gpu_access(session)
        transaction = envelope.get("transaction")
        if transaction is not None:
            slot = self.sessions.transaction(session, transaction).slot
        elif require_transaction or session in self.sessions.transactions:
            raise SessionError("Import or pending writes require a transaction")
        else:
            # An empty session exports metadata only, even before its first query.
            handle = self.sessions.pool.published(session)
            slot = handle.slot if handle is not None else None
        if self.sessions.has_active_request(session):
            raise SessionError("Snapshot requires no active request")
        return slot

    @staticmethod
    def _snapshot_options(envelope):
        if envelope["encoding"] != os.environ["MEMT_MEMORY_ENCODING"]:
            raise ValueError("Snapshot codec does not match the server's HF identity")
        return {
            "directory": os.environ.get("MEMT_STATE_DIRECTORY"),
            "identity": os.environ["MEMT_HF_SNAPSHOT_IDENTITY"],
        }

    def _import(self, envelope):
        slot = self._snapshot_slot(envelope, require_transaction=True)
        result = load_snapshot(
            self.sessions.pool,
            slot,
            envelope["file"],
            **self._snapshot_options(envelope),
        )
        self.sessions.transaction(
            envelope["session"], envelope["transaction"]
        ).has_memory = result["has_memory"]
        return result

    def _export(self, envelope):
        slot = self._snapshot_slot(envelope, require_transaction=False)
        transaction = envelope.get("transaction")
        has_memory = (
            self.sessions.transaction(envelope["session"], transaction).has_memory
            if transaction is not None
            else self.sessions.has_memory[envelope["session"]]
        )
        if self.scheduler.ps.attn_tp_rank == 0:
            return save_snapshot(
                self.sessions.pool,
                slot,
                envelope["file"],
                overwrite=validate_boolean(
                    envelope.get("overwrite", False), "overwrite"
                ),
                has_memory=has_memory,
                **self._snapshot_options(envelope),
            )
        return {
            "snapshot_id": envelope["file"],
            "file": envelope["file"],
            "format": SNAPSHOT_FORMAT,
            "has_memory": has_memory,
        }


