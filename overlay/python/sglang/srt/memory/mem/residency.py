"""Published state residency and phase agreement among an owner's TP ranks."""

from collections import OrderedDict
from dataclasses import dataclass

import torch

from sglang.srt.memory.protocol import (
    CapacityError,
    PublishedCapacityError,
    RestoreRequired,
    SessionError,
    UnknownSessionError,
)
from sglang.srt.memory.mem.eviction import EvictionCoordinator
from sglang.srt.memory.mem.host import HostStatePool
from sglang.srt.memory.mem.transfer import TransferError, TransferManager
from sglang.srt.memory.runtime.config import auto_eviction_enabled
from sglang.srt.memory.ledger.stats import (
    account_migration,
    account_migration_failure,
)


class MigrationPending(SessionError):
    """A migration must be reconciled with its original identifier."""


@dataclass
class Migration:
    id: str
    action: str
    expected: int | None
    version: int
    source: object
    target: object
    phase: str = "prepared"
    stats: dict | None = None
    reuse_replica: bool = False


class ResidencyManager:
    def __init__(self, sessions, host_bytes, policy_factory):
        self.sessions = sessions
        self.gpu = sessions.pool
        self.host = HostStatePool.from_environment(self.gpu.layer_shapes, host_bytes)
        self.transfer = TransferManager(self.gpu, self.host)
        self.cold = {}
        # session -> (HostSlotHandle, version): read-only same-version host
        # replica kept after a restore while the GPU also holds the version.
        # Unlike cold (the authoritative copy when GPU has none), a replica is
        # discardable and lets a later evict skip the D2H copy.
        self.replicas = {}
        self.completed_writebacks = {}
        self.active = {}
        self.results = {}
        self.pending_close = set()

        # The ranking algorithm is injected by the composition root
        # (``memory.system``), which is what keeps this tier manager free of
        # any dependency on a scheduling policy.
        self.eviction = (
            EvictionCoordinator(self, policy_factory(self))
            if auto_eviction_enabled()
            else None
        )

    def state(self, session):
        operation = self.active.get(session)
        if operation is not None:
            if operation.phase == "failed_pending_cleanup":
                return operation.phase
            if operation.phase == "copied":
                return "host_valid" if operation.action == "evict" else "gpu_valid"
            if operation.phase in {"committed", "released"}:
                return (
                    "evict_committing"
                    if operation.action == "evict"
                    else "restore_committing"
                )
            return "evicting" if operation.action == "evict" else "restoring"
        if session in self.cold:
            return "dram_resident"
        return "gpu_resident" if self.gpu.published(session) else "unallocated"

    def require_available(self, session):
        if session in self.active:
            raise MigrationPending("MemT session has an unfinished migration")

    def admission_state(self, session):
        self.require_available(session)
        if session in self.pending_close:
            raise MigrationPending("MemT session is closing")
        return self.state(session)

    def snapshot(self) -> dict:
        counts = {
            "gpu_resident": 0,
            "dram_resident": len(self.cold),
            "replicas": len(self.replicas),
            "unallocated": 0,
            "active_migrations": len(self.active),
            "failed_pending_cleanup": 0,
            "source_release_pending": 0,
            "pending_close": len(self.pending_close),
        }

        for op in self.active.values():
            if op.phase == "failed_pending_cleanup":
                counts["failed_pending_cleanup"] += 1
            if op.phase == "committed":
                counts["source_release_pending"] += 1

        for session in self.sessions.memory_read:
            if session in self.active or session in self.cold:
                continue
            if self.gpu.published(session):
                counts["gpu_resident"] += 1
            else:
                counts["unallocated"] += 1

        if self.eviction is not None:
            snapshot = getattr(self.eviction.policy, "damage_snapshot", None)
            if snapshot is not None:
                counts["vdq_damage"] = snapshot()
        return counts

    def tenant_resources(self, tenant_of):
        """Actual published-state use by tenant; native KV is not attributable.

        GPU and host copies are separate resources: after a restore a session
        legitimately owns one of each. The policy consumes only GPU slot use;
        the complete view is exported for calibration and experiment reports.
        """
        resources = {
            "gpu": {
                "capacity_slots": getattr(
                    self.gpu, "published_budget", self.gpu.max_published
                ),
                "used_slots": {},
            },
            "dram": {
                "capacity_slots": self.host.max_slots,
                "used_slots": {},
            },
            # Native KV belongs to SGLang's token pool and has no authoritative
            # session-to-token ownership view here. Null is not zero.
            "kv_tokens": None,
        }
        for resource, sessions in (
            ("gpu", self.gpu.sessions),
            ("dram", self.cold),
            ("dram", self.replicas),
        ):
            for session in sessions:
                tenant = tenant_of(session)
                used = resources[resource]["used_slots"]
                used[tenant] = used.get(tenant, 0) + 1
        return resources

    def require_gpu_access(self, session):
        if self.admission_state(session) == "dram_resident":
            raise RestoreRequired("restore_required")

    def eviction_candidates(self, scheduler, requester, instance):
        self.sessions.require(requester, instance)
        memory = getattr(scheduler, "memory", None)
        controller = getattr(scheduler, "session_controller", None)
        eligible = {}
        for session, incarnation in self.sessions.evictable_published_sessions():
            if (
                session == requester
                or session in self.active
                or session in self.pending_close
            ):
                continue
            if memory is not None and not memory.can_evict(session):
                continue
            if controller is not None and not controller.is_idle(session):
                continue
            version = memory.get_published_version(session) if memory is not None else 0
            eligible[session] = (incarnation, version)
        return self.gpu.has_published_capacity(), eligible

    def register(self, session):
        if self.eviction is not None:
            self.eviction.policy.on_create(session)

    def touch(self, session):
        if self.eviction is not None:
            self.eviction.policy.on_access(session)

    @staticmethod
    def _check_topology(scheduler):
        ps = getattr(scheduler, "ps", None)
        if getattr(ps, "pp_size", 1) != 1 or getattr(ps, "attn_cp_size", 1) != 1:
            raise ValueError("MemT residency requires PP=1 and attention CP=1")

    def make_gpu_room(self, scheduler, session, request_id, *, instance=None):
        self._check_topology(scheduler)
        if self.eviction is None:
            raise PublishedCapacityError("Automatic MemT eviction is disabled")
        return self.eviction.make_room(scheduler, session, request_id, instance)

    def close(self, session):
        self.require_available(session)
        handle = self.cold.get(session)
        if handle is not None:
            self.host.release(handle)
            del self.cold[session]
        replica = self.replicas.pop(session, None)
        if replica is not None:
            self.host.release(replica[0])
        self.results.pop(session, None)
        self.pending_close.discard(session)
        if self.eviction is not None:
            self.eviction.forget(session)

    def _result(self, session, version, migration_id):
        # Deliberately free of rank-local measurements: every TP rank returns
        # this value and they are compared for agreement, so a transfer's
        # duration (which differs per rank) cannot be part of it.
        return {
            "residency": self.state(session),
            "published_version": version,
            "migration_id": migration_id,
        }

    def _remember(self, session, migration_id, action, expected, version, result):
        journal = self.results.setdefault(session, OrderedDict())
        journal[migration_id] = (action, expected, version, result)
        if len(journal) > 128:
            journal.popitem(last=False)

    def _reserve(self, session, migration_id, action, expected, scheduler, instance):
        self.sessions.require(session, instance)
        journal = self.results.get(session, {})
        if migration_id in journal:
            old_action, old_expected, version, result = journal[migration_id]
            if (old_action, old_expected) != (action, expected):
                raise SessionError(
                    "Migration ID already used with different parameters"
                )
            if isinstance(result, Exception):
                raise type(result)(str(result))
            return "finished", version, result

        memory = getattr(scheduler, "memory", None)
        version = memory.get_published_version(session) if memory is not None else 0
        operation = self.active.get(session)
        if operation is not None:
            if (operation.id, operation.action, operation.expected) != (
                migration_id,
                action,
                expected,
            ):
                raise MigrationPending("Retry using the original MemT migration ID")
            if version != operation.version:
                raise MigrationPending(
                    "Published MemT version changed during migration"
                )
            return "active", version, None
        if session in self.pending_close:
            raise MigrationPending("MemT session is closing")
        if expected is not None and expected != version:
            raise SessionError("Published MemT version changed")
        if memory is not None and not memory.can_evict(session):
            raise SessionError("MemT session has unfinished lifecycle work")
        gpu = self.gpu.published(session)
        host = self.cold.get(session)
        if (action == "evict" and host is not None) or (
            action != "evict" and host is None
        ):
            return "finished", version, self._result(session, version, migration_id)
        if (
            self.sessions.has_active_request(session)
            or session in self.sessions.transactions
        ):
            raise SessionError("Migration requires an idle MemT session")
        if action == "evict":
            replica = self.replicas.get(session)
            if replica is not None and replica[1] == version and gpu is not None:
                # A same-version host replica already exists: drop the GPU slot
                # without copying GPU->Host. This runs inside _vote(_reserve) on
                # every rank, so the branch is consistent as long as version and
                # the replica state agree across ranks.
                self.gpu.require_idle(gpu)
                prepare = getattr(self, "_reserve_replica", None)
                if prepare is not None:
                    return prepare(session, migration_id, expected, version, gpu, replica)
                self._convert_replica_to_cold(session, gpu, version)
                return "finished", version, self._result(
                    session, version, migration_id
                )
        if action == "evict" and gpu is None:
            raise SessionError("MemT session has no Published GPU state")
        stream = getattr(scheduler, "forward_stream", None)
        if stream is not None:
            stream.synchronize()
        if action == "evict":
            self.gpu.require_idle(gpu)
            source, target = gpu, self._allocate_host_with_reclaim(session)
        else:
            self.host.validate(host, session)
            source, target = host, self.gpu.allocate(session, "published")
        self.active[session] = Migration(
            migration_id, action, expected, version, source, target
        )
        return "active", version, None

    def _copy(self, operation):
        if operation.phase != "prepared":
            return
        try:
            if operation.action == "evict":
                operation.stats = self.transfer.copy_gpu_to_host(operation.source, operation.target)
            else:
                operation.stats = self.transfer.copy_host_to_gpu(operation.source, operation.target)
        except TransferError as error:
            if not error.settled:
                operation.phase = "failed_pending_cleanup"
                raise MigrationPending(
                    "MemT transfer completion could not be verified"
                ) from error
            raise
        except SessionError:
            raise
        except RuntimeError as error:
            operation.phase = "failed_pending_cleanup"
            raise MigrationPending(
                "MemT transfer completion could not be verified"
            ) from error
        operation.phase = "copied"

    def _settle_failed_copy(self, scheduler, operation):
        if operation.phase != "failed_pending_cleanup":
            return
        stream = getattr(scheduler, "forward_stream", None)
        if stream is not None:
            stream.synchronize()
        operation.phase = "prepared"

    def finish_deferred_close(self, scheduler, session, close):
        votes = self._vote(
            scheduler, lambda: (session in self.pending_close, session in self.active)
        )
        if any(closing for closing, _ in votes) and not any(
            active for _, active in votes
        ):
            self.pending_close.add(session)
            self._vote(scheduler, close, pending=True)
            self.pending_close.discard(session)
            return True
        return False

    def _commit(self, session, operation):
        if operation.phase != "copied":
            return
        if operation.action == "evict":
            self.host.validate(operation.target, session)
            self.gpu.unbind_published(session, operation.source)
            self.cold[session] = operation.target
        else:
            if self.cold.get(session) != operation.source:
                raise SessionError("Published Host state changed before restore")
            self.gpu.bind_published(session, operation.target)
            # Keep the host slot as a read-only same-version replica so a later
            # evict of an unchanged Published can skip the D2H copy.
            replica_handle = self.cold.pop(session)
            self.replicas[session] = (replica_handle, operation.version)
        operation.phase = "committed"

    def _release_source(self, operation):
        if operation.phase != "committed":
            return
        if operation.action == "evict":
            self.gpu.return_slot(operation.source)
        else:
            # Restore retains the host slot as a same-version replica (moved to
            # self.replicas in _commit), so there is nothing to release here.
            pass
        operation.phase = "released"

    def _convert_replica_to_cold(self, session, gpu, version):
        """Zero-copy evict: a same-version host replica already exists.

        Drop the GPU slot and promote the replica to the authoritative cold
        copy instead of copying GPU->Host. It is a no-op (the caller falls
        through to a normal evict) if the replica was already invalidated or
        its version changed, so a retry or a concurrent publish can never
        promote stale data.
        """
        replica = self.replicas.get(session)
        if replica is None or replica[1] != version:
            return
        handle, _ = replica
        self.gpu.unbind_published(session, gpu)
        self.gpu.return_slot(gpu)
        self.cold[session] = handle
        del self.replicas[session]

    def _reclaim_replicas(self):
        """Release every discardable host replica to free host slots.

        Only invoked when the host pool is full. Every replica is redundant
        (the GPU holds the same version), so dropping them loses no data.
        """
        for handle, _ in list(self.replicas.values()):
            self.host.release(handle)
        self.replicas.clear()

    def _allocate_host_with_reclaim(self, session):
        try:
            return self.host.allocate(session)
        except CapacityError:
            self._reclaim_replicas()
            return self.host.allocate(session)

    def invalidate_replica(self, session):
        """Drop a stale host replica after its published version changed.

        Called by MemoryMount on note_publish / echo_publish so a later evict
        can never promote a superseded copy. Per-rank; safe to call when no
        replica exists.
        """
        replica = self.replicas.pop(session, None)
        if replica is not None:
            self.host.release(replica[0])

    def _rollback(self, session, migration_id, instance):
        if instance is not None and self.sessions.instances.get(session) != instance:
            return
        operation = self.active.get(session)
        if (
            operation is None
            or operation.id != migration_id
            or operation.phase not in {"prepared", "copied"}
        ):
            return
        try:
            if operation.action == "evict":
                self.host.release(operation.target)
            else:
                self.gpu.return_slot(operation.target)
        except Exception:
            operation.phase = "failed_pending_cleanup"
            raise
        del self.active[session]

    @staticmethod
    def _vote(scheduler, operation, *, pending=False):
        try:
            local = (True, operation())
        except Exception as error:
            local = (False, (type(error).__name__, str(error)))
        size = getattr(getattr(scheduler, "ps", None), "attn_tp_size", 1)
        votes = [local] if size == 1 else [None] * size
        if size > 1:
            try:
                torch.distributed.all_gather_object(
                    votes, local, group=scheduler.attn_tp_cpu_group
                )
            except RuntimeError as error:
                raise MigrationPending("MemT TP migration agreement failed") from error
        for ok, value in votes:
            if not ok and value[0] == "MigrationPending":
                raise MigrationPending(value[1])
        for ok, value in votes:
            if not ok:
                kind, message = value
                error_type = (
                    MigrationPending
                    if pending
                    else {
                        "CapacityError": CapacityError,
                        "PublishedCapacityError": PublishedCapacityError,
                        "UnknownSessionError": UnknownSessionError,
                        "MigrationPending": MigrationPending,
                        "ValueError": ValueError,
                    }.get(kind, SessionError)
                )
                raise error_type(message)
        return [value for _, value in votes]

    def migrate(
        self,
        scheduler,
        session,
        action,
        migration_id,
        expected=None,
        *,
        instance=None,
        request_id=None,
    ):
        self._check_topology(scheduler)
        if action == "evict" or self.eviction is None:
            return self._migrate(
                scheduler,
                session,
                action,
                migration_id,
                expected,
                instance=instance,
                request_id=request_id,
            )

        # A recovering Restore cannot branch on a rank-local eviction journal.
        # All ranks must enter the same collectives even if one lost its receipt.
        pending = self._vote(
            scheduler, lambda: self.eviction.pending(session, migration_id)
        )
        if any(pending):
            self.make_gpu_room(scheduler, session, migration_id, instance=instance)
        try:
            return self._migrate(
                scheduler,
                session,
                action,
                migration_id,
                expected,
                instance=instance,
                request_id=request_id,
                retry_capacity=True,
            )
        except PublishedCapacityError:
            self.make_gpu_room(scheduler, session, migration_id, instance=instance)
            return self._migrate(
                scheduler,
                session,
                action,
                migration_id,
                expected,
                instance=instance,
                request_id=request_id,
            )

    def _migrate(
        self,
        scheduler,
        session,
        action,
        migration_id,
        expected=None,
        *,
        instance=None,
        retry_capacity=False,
        request_id=None,
    ):
        try:
            votes = self._vote(
                scheduler,
                lambda: self._reserve(
                    session, migration_id, action, expected, scheduler, instance
                ),
            )
            if any(vote[:2] != votes[0][:2] for vote in votes):
                raise MigrationPending("TP ranks disagree on MemT residency or version")
            stage, version, result = votes[0]
            if stage == "finished":
                if any(vote[2] != result for vote in votes):
                    raise MigrationPending(
                        "TP ranks disagree on the MemT migration result"
                    )
                if action != "ensure_gpu":
                    self._remember(
                        session, migration_id, action, expected, version, result
                    )
                return result
            operation = self.active[session]
            # Once any rank has committed, a retry may only finish that operation.
            phases = self._vote(scheduler, lambda: operation.phase)
            if "failed_pending_cleanup" in phases:
                self._vote(
                    scheduler,
                    lambda: self._settle_failed_copy(scheduler, operation),
                    pending=True,
                )
                # The previous transfer may be partial even after synchronization.
                raise SessionError(
                    "Incomplete MemT transfer discarded; retry with a new ID"
                )
            commit_started = any(phase in {"committed", "released"} for phase in phases)
            self._vote(scheduler, lambda: self._copy(operation), pending=commit_started)
        except MigrationPending:
            raise
        except (SessionError, ValueError) as error:
            self._vote(
                scheduler,
                lambda: self._rollback(session, migration_id, instance),
                pending=True,
            )
            if not (
                isinstance(error, CapacityError)
                or not self.sessions.contains(session)
            ):
                # A transfer that raised is a failure, never a cost; capacity
                # refusals are admission retries and are not counted at all.
                account_migration_failure(scheduler, session, action, error)
            if (
                not (retry_capacity and isinstance(error, PublishedCapacityError))
                and self.sessions.contains(session)
                and (instance is None or self.sessions.instances[session] == instance)
                and migration_id not in self.results.get(session, {})
            ):
                self._remember(session, migration_id, action, expected, expected, error)
            raise error
        self._vote(scheduler, lambda: self._commit(session, operation), pending=True)
        self._vote(scheduler, lambda: self._release_source(operation), pending=True)
        if operation.reuse_replica:
            # No bytes transferred: preserve the fast path's accounting.
            del self.active[session]
            result = self._result(session, version, migration_id)
            self._remember(session, migration_id, action, expected, version, result)
            return result
        stats = operation.stats
        if operation.action == "evict" and str(migration_id).startswith("auto-") and self.eviction is not None:
            self.completed_writebacks[migration_id] = float((stats or {}).get("duration") or 0.)
            if len(self.completed_writebacks) > 1024:
                self.completed_writebacks.pop(next(iter(self.completed_writebacks)))
        if operation.action != "evict" and self.eviction is not None:
            settle = getattr(self.eviction.policy, "restored", None)
            if settle is not None:
                settle(session, version, float((stats or {}).get("duration") or 0.))
        del self.active[session]
        result = self._result(session, version, migration_id)
        self._remember(session, migration_id, action, expected, version, result)
        # Accounted where the transfer actually finished: a short migration can
        # complete between two gauge samples, and its bytes would be lost. The
        # request identifier links a restore to the query that paid for it, which
        # is what the counterfactual interference replay needs.
        account_migration(
            scheduler, session, migration_id, action, stats, request_id=request_id
        )
        return result
