"""Correlated control messages on SGLang's existing typed control channel.

GetInternalStateReq.rid carries the versioned JSON envelope. Ordinary messages
retain native handling. There is no new pickle message, socket or global flush.
"""

import asyncio
import json
import logging
import os
import re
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
from sglang.srt.memory.runtime.kv import close_kv, kv_status, open_kv, reset_kv
from sglang.srt.memory.runtime.metrics import observe_placement, observe_publish
from sglang.srt.memory.runtime.snapshots import load_snapshot, save_snapshot
from sglang.srt.memory.runtime.stats import accounting

PREFIX = "memt-control-v1:"

logger = logging.getLogger(__name__)

# Actions that change which sessions hold a GPU slot, so the placement gauges
# are re-read after them.
PLACEMENT_ACTIONS = frozenset(
    {"create", "close", "publish", "evict", "restore", "ensure_gpu", "make_gpu_room"}
)


class ControlChannel:
    def __init__(self, manager, *, timeout=None):
        self.manager = manager
        self.timeout = control_timeout_seconds() if timeout is None else timeout
        self.pending = {}

    async def call(self, rank, action, **payload):
        from sglang.srt.managers.io_struct import GetInternalStateReq

        rid = PREFIX + json.dumps(
            {"id": uuid4().hex, "rank": rank, "action": action, **payload},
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
        if pending and value["rank"] == pending[0] and not pending[1].done():
            pending[1].set_result(value)


class WorkerControl:
    def __init__(self, scheduler):
        self.scheduler = scheduler
        self.runtime = scheduler.tp_worker.model_runner.model.memt_runtime
        self.sessions = self.runtime.worker_sessions
        if self.sessions.residency is None:
            capacity = host_capacity_bytes()
            if capacity:
                from sglang.srt.memory.runtime.residency import ResidencyManager

                self.sessions.residency = ResidencyManager(self.sessions, capacity)

    def dispatch(self, envelope):
        handlers = {
            "create": "_create",
            "begin": "_begin",
            "prepare": "_prepare",
            "fence": "_fence",
            "publish": "_publish",
            "abort": "_abort",
            "status": "_status",
            "memory_read": "_memory_read",
            "kv_reset": "_kv_reset",
            "reset": "_reset",
            "close": "_close",
            "export": "_export",
            "import": "_import",
            "evict": "_migrate",
            "restore": "_migrate",
            "ensure_gpu": "_migrate",
            "make_gpu_room": "_migrate",
        }
        action = envelope["action"]
        if action not in handlers:
            raise ValueError("Unknown MemT control action")
        instance = envelope.get("instance")
        if (
            instance is not None
            and not coordinated_admission(envelope)
            and action not in MIGRATION_ACTIONS | {"create"}
        ):
            session = envelope["session"]
            if action != "close" or self.sessions.contains(session):
                self.sessions.require(session, instance)
        result = getattr(self, handlers[action])(envelope)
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
        if stats is None:
            return
        session = envelope.get("session")
        if not isinstance(session, str):
            return
        tenant = envelope.get("tenant_id")
        if action == "create":
            stats.bind(session, tenant, envelope.get("instance"))
        else:
            stats.observe(session, tenant)
        if action in ("begin", "publish", "abort"):
            stats.record_transaction(session, action, tenant_id=tenant)
            if action == "publish":
                observe_publish()
        elif action == "fence":
            self._account_request(stats, envelope, tenant)
        if action in PLACEMENT_ACTIONS:
            self._observe_placement()

    def _account_request(self, stats, envelope, tenant):
        outcome = envelope.get("outcome")
        if outcome not in ("completed", "aborted"):
            # A recovery fence does not describe a client request.
            return
        request = MemoryRequest.from_rid(envelope["request_id"])
        if outcome == "aborted":
            stats.record_abort(request.session, request.operation, tenant_id=tenant)
            return
        if request.operation == "commit":
            stats.record_commit(
                request.session,
                tokens_written=request.length or 0,
                tenant_id=tenant,
            )
            return
        stats.record_query(
            request.session, tokens_read=request.length or 0, tenant_id=tenant
        )
        if request.session not in self.runtime.kv_sessions:
            return
        # A query that can continue from retained KV did not pay to re-read it.
        try:
            hit = bool(kv_status(self.scheduler, request.session)["resident"])
        except SessionError:
            # Accounting must never turn a completed fence into a failure.
            return
        stats.record_kv_event(request.session, hit=hit, tenant_id=tenant)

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
        session = envelope["session"]
        transaction = envelope["transaction"]
        return self._with_gpu_capacity(
            envelope, lambda: self.sessions.begin(session, transaction)
        )

    def _prepare(self, envelope):
        return self._with_gpu_capacity(
            envelope,
            lambda: self.sessions.prepare(
                envelope["request_id"],
                envelope.get("transaction"),
                receipt=envelope.get("receipt"),
            ),
        )

    def _with_gpu_capacity(self, envelope, operation):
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
        from sglang.srt.memory.runtime.residency import MigrationPending

        residency._check_topology(self.scheduler)
        begin = envelope["action"] == "begin"
        stream = getattr(self.scheduler, "forward_stream", None)

        def inspect():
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
                needed = True
            if stream is not None:
                stream.synchronize()
            return needed, placement, self.sessions.pool.has_published_capacity()

        votes = residency._vote(self.scheduler, inspect)
        needed, placement, _ = votes[0]
        if any(vote[:2] != (needed, placement) for vote in votes):
            raise MigrationPending("TP ranks disagree on MemT admission preconditions")
        if needed and placement == "dram_resident":
            self._run_migration(
                {**envelope, "action": "ensure_gpu"}, admission_id, None
            )
        elif (
            needed and placement == "unallocated" and not all(vote[2] for vote in votes)
        ):
            residency.make_gpu_room(
                self.scheduler, session, admission_id, instance=instance
            )

        def admit():
            try:
                return operation()
            finally:
                if stream is not None:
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
            if needed:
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
        if stream is not None and ids:
            stream.synchronize()
        self.sessions.finalize_release(ids)

    def _fence(self, envelope):
        self.sessions.require(envelope["session"])
        self._retire(envelope["session"], envelope.get("request_id"))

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
        from sglang.srt.memory.runtime.residency import MigrationPending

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
        self.sessions.require_gpu_access(session)
        if self.sessions.has_active_request(session):
            raise SessionError("Fence completed requests before publishing")
        if session in self.runtime.kv_sessions:
            self.sessions.transaction(session, envelope["transaction"])
            reset_kv(self.scheduler, session)
        self.sessions.publish(session, envelope["transaction"])
        if memory_read is not None:
            self.sessions.set_memory_read(session, memory_read)

    def _abort(self, envelope):
        session = envelope["session"]
        self.sessions.transaction(session, envelope["transaction"])
        self._retire(session)
        self.sessions.abort(session, envelope["transaction"])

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
        if session in self.runtime.kv_sessions:
            result = {**result, "kv": kv_status(self.scheduler, session)}
        return result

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
            reset_kv(self.scheduler, session)
        self.sessions.set_memory_read(session, enabled)
        return {"memory_read": enabled}

    def _kv_reset(self, envelope):
        session = envelope["session"]
        if self.sessions.residency is not None:
            self.sessions.residency.require_available(session)
        if session not in self.runtime.kv_sessions:
            raise SessionError("Session does not retain native KV")
        reset_kv(self.scheduler, session)

    def _reset(self, envelope):
        session = envelope["session"]
        self.sessions.require_gpu_access(session)
        self._retire(session)
        if session in self.runtime.kv_sessions:
            reset_kv(self.scheduler, session)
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


def worker_control(scheduler, envelope):
    return WorkerControl(scheduler).dispatch(envelope)
