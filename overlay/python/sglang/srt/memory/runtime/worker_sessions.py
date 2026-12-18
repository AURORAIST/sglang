"""Worker control operations run between forwards, after the forward stream fence.

Tokenizer admission validates external input. Forward consumes prepared records;
unknown/retired request IDs are inert, including requests still being aborted by
the native scheduler. Published state is never a writer's destination: a commit
writes its final state back into its transaction's private candidate slot.
"""

from dataclasses import dataclass, field

from sglang.srt.memory.protocol import (
    CapacityError,
    MemoryRequest,
    ReceiptStatus,
    SessionError,
    TransactionStatus,
    UnknownSessionError,
)
from sglang.srt.memory.runtime import audit
from sglang.srt.memory.runtime.config import (
    MAX_TRANSACTION_RECEIPTS,
    lazy_slots_enabled,
)
from sglang.srt.memory.runtime.state import SlotHandle


@dataclass
class Transaction:
    id: str
    handle: SlotHandle
    receipts: dict = field(default_factory=dict)
    has_memory: bool = False

    @property
    def slot(self):
        return self.handle.slot


@dataclass
class StateLease:
    request: MemoryRequest
    handle: SlotHandle
    state: str = "active"


@dataclass
class PreparedRequest:
    request: MemoryRequest
    lease: StateLease
    complete: bool = False
    receipt: str | None = None
    accessed: bool = False

    @property
    def slot(self):
        return self.lease.handle.slot


class WorkerSessions:
    def __init__(self, pool):
        self.pool = pool
        self.transactions = {}
        self.requests = {}
        self.retiring = {}
        self.residency = None
        self.deferred_slots = {}
        self.latest = {}
        self.memory_read = {}  # Also registers sessions without a GPU slot.
        self.has_memory = {}
        self.instances = {}

    def create(self, session, source=None, *, memory_read=True, instance=None):
        if self.contains(session):
            raise SessionError("Session already exists")
        if len(self.memory_read) >= self.pool.max_sessions:
            raise CapacityError("MemT session capacity exhausted")
        if lazy_slots_enabled():
            if source is not None:
                self.require_gpu_access(source)
                if source in self.pool.sessions:
                    self.pool.ensure(session, source=source)
        else:
            # Baseline: reserve the Published GPU slot at create time and keep it
            # for the whole session lifetime, exactly as before lazy allocation.
            if source is not None and source not in self.pool.sessions:
                raise SessionError("Source session does not exist")
            self.pool.ensure(session, source=source)
        self.memory_read[session] = memory_read
        self.instances[session] = instance
        self.has_memory[session] = (
            self.has_memory[source] if source is not None else False
        )
        if self.residency is not None:
            self.residency.register(session)
        audit.lifecycle(
            "create",
            session,
            instance=instance,
            read_mode=bool(memory_read),
            cloned=source is not None,
        )

    def contains(self, session):
        return session in self.memory_read

    def require(self, session, instance=None):
        if not self.contains(session) or (
            instance is not None and self.instances[session] != instance
        ):
            # Distinct class: the service drops its tokenizer entry only for
            # this error, so it must not be reported for a session that exists.
            raise UnknownSessionError("Unknown session; create_session first")

    def require_gpu_access(self, session):
        self.require(session)
        if self.residency is not None:
            self.residency.require_gpu_access(session)

    def _ensure_published_slot(self, session):
        if session not in self.pool.sessions:
            self.pool.ensure(session)
        return self.pool.published(session)

    def has_active_request(self, session):
        return any(
            record.request.session == session
            for record in (*self.requests.values(), *self.retiring.values())
        )

    def set_memory_read(self, session, enabled):
        self.require(session)
        if session in self.transactions or self.has_active_request(session):
            raise SessionError("Reading policy requires an idle session")
        self.memory_read[session] = enabled
        audit.lifecycle(
            "memory_read",
            session,
            instance=self.instances.get(session),
            read_mode=bool(enabled),
        )

    def _copy(self, source, destination):
        for storage in self.pool.storage.values():
            storage[destination].copy_(storage[source])

    def needs_begin(self, session, transaction):
        self.require(session)
        if session in self.transactions:
            if self.transactions[session].id == transaction:
                return False
            raise SessionError("Session already has a transaction")
        if not isinstance(transaction, str) or not transaction:
            raise ValueError("A transaction ID is required")
        if len(self.transactions) >= self.pool.max_commits:
            raise CapacityError("Transaction capacity exhausted")
        return True

    def begin(self, session, transaction):
        self.require_gpu_access(session)
        if not self.needs_begin(session, transaction):
            return
        published = self._ensure_published_slot(session)
        handle = self.pool.allocate(session, "candidate", transaction)
        try:
            self._copy(published.slot, handle.slot)
        except BaseException:
            self.pool.return_slot(handle)
            raise
        self.transactions[session] = Transaction(
            transaction, handle, has_memory=self.has_memory[session]
        )

    def transaction(self, session, transaction):
        self.require(session)
        value = self.transactions.get(session)
        if value is None or value.id != transaction:
            raise SessionError("Unknown transaction")
        self.pool.validate(
            value.handle, owner=session, role="candidate", transaction=transaction
        )
        return value

    def prepare(self, rid, transaction=None, *, receipt=None):
        request = MemoryRequest.from_rid(rid)
        receipt = receipt or request.nonce
        self.require_gpu_access(request.session)
        if self.has_active_request(request.session):
            raise SessionError("Session has an active request")
        if request.operation == "commit":
            transaction_state = self.transaction(request.session, transaction)
            if len(transaction_state.receipts) >= MAX_TRANSACTION_RECEIPTS:
                raise CapacityError(
                    f"Publish or abort after {MAX_TRANSACTION_RECEIPTS} requests"
                )
            if receipt in transaction_state.receipts:
                raise SessionError(
                    "Commit nonce already used; inspect transaction status"
                )
            handle = transaction_state.handle
            transaction_state.receipts[receipt] = ReceiptStatus.PENDING
        elif request.operation == "shadow":
            # Shadow KV is a read-only query against the unpublished candidate.
            # The lease keeps publish/abort from recycling that slot mid-prefill.
            handle = self.transaction(request.session, transaction).handle
        else:
            handle = self._ensure_published_slot(request.session)
        self.pool.pin(handle)
        self.requests[rid] = PreparedRequest(
            request, StateLease(request, handle), receipt=receipt
        )

    def note_request_access(self, rid):
        record = self.requests.get(rid)
        if (
            record is not None
            and not record.accessed
            and (
                record.request.operation == "commit"
                or self.memory_read[record.request.session]
            )
        ):
            record.accessed = True
            if self.residency is not None:
                self.residency.touch(record.request.session)

    def evictable_published_sessions(self):
        leased = {
            record.request.session
            for records in (self.requests, self.retiring)
            for record in records.values()
        }
        return [
            (session, self.instances[session])
            for session in self.pool.sessions
            if session in self.instances
            and session not in leased
            and session not in self.transactions
            and session not in self.deferred_slots
        ]

    def advance(self, rid, count):
        """Record a commit whose forward already wrote the transaction slot."""
        record = self.requests[rid]
        if record.complete or count != record.request.length:
            raise RuntimeError("Commit must finish in exactly one forward")
        record.complete = True
        transaction_state = self.transactions[record.request.session]
        transaction_state.receipts[record.receipt] = ReceiptStatus.APPLIED
        transaction_state.has_memory = True

    def fence(self, session, rid=None):
        """Retire exact IDs; late native steps become no-ops.

        A commit retired before its forward never wrote the transaction slot. Its
        receipt becomes aborted, so the transaction can no longer be published.
        """
        for key, record in list(self.requests.items()):
            if record.request.session != session or (rid is not None and key != rid):
                continue
            del self.requests[key]
            record.lease.state = "release_pending"
            self.retiring[key] = record
            if record.request.operation == "commit" and not record.complete:
                self.transactions[session].receipts[
                    record.receipt
                ] = ReceiptStatus.ABORTED

        return [
            key
            for key, record in self.retiring.items()
            if record.request.session == session and (rid is None or key == rid)
        ]

    def finalize_release(self, request_ids):
        for rid in request_ids:
            record = self.retiring.pop(rid, None)
            if record is not None:
                self.pool.unpin(record.lease.handle)
                record.lease.state = "released"

    def release_deferred(self, session):
        handles = self.deferred_slots.get(session)
        while handles:
            self.pool.return_slot(handles[-1])
            handles.pop()
        self.deferred_slots.pop(session, None)

    def publish(self, session, transaction):
        transaction_state = self.transaction(session, transaction)
        if self.has_active_request(session):
            raise SessionError("Fence completed requests before publishing")
        if any(
            value != ReceiptStatus.APPLIED
            for value in transaction_state.receipts.values()
        ):
            raise SessionError("Transaction has incomplete/aborted requests")
        self.release_deferred(session)
        old = self.pool.published(session)
        self.pool.promote(session, old, transaction_state.handle, transaction)
        self.deferred_slots.setdefault(session, []).append(old)
        self.has_memory[session] = transaction_state.has_memory
        self.latest[session] = {
            "transaction": transaction_state.id,
            "status": TransactionStatus.PUBLISHED,
            "receipts": dict(transaction_state.receipts),
        }
        del self.transactions[session]
        if self.residency is not None:
            self.residency.touch(session)

    def abort(self, session, transaction):
        transaction_state = self.transaction(session, transaction)
        if self.has_active_request(session):
            raise SessionError("Fence requests before aborting")
        self.pool.return_slot(transaction_state.handle)
        self.latest[session] = {
            "transaction": transaction_state.id,
            "status": TransactionStatus.ABORTED,
            "receipts": dict(transaction_state.receipts),
        }
        del self.transactions[session]

    def resource_snapshot(self) -> dict:
        return {
            "gpu": self.pool.snapshot(),
            "host": self.residency.host.snapshot() if self.residency is not None else {},
            "residency": self.residency.snapshot() if self.residency is not None else {},
            "sessions": {
                "logical": len(self.memory_read),
                "active_leases": len(self.requests),
                "retiring_leases": len(self.retiring),
                "transactions": len(self.transactions),
            },
        }

    def audit_slots(self):
        pool = self.pool
        host = self.residency.host if self.residency is not None else None
        eviction = self.residency.eviction if self.residency is not None else None
        return {
            "auto_eviction": eviction.audit() if eviction is not None else None,
            "gpu_used": pool.max_published + pool.max_commits - pool.free_slots,
            "host_used": host.used_slots() if host is not None else 0,
            "active_leases": len(self.requests),
            "retiring_leases": len(self.retiring),
            "published": {
                session: {
                    "slot": handle.slot,
                    "generation": handle.generation,
                }
                for session in pool.sessions
                if (handle := pool.published(session)) is not None
            },
        }

    def status(self, session):
        self.require(session)
        transaction_state = self.transactions.get(session)
        if transaction_state is not None:
            return {
                "transaction": transaction_state.id,
                "status": TransactionStatus.OPEN,
                "receipts": dict(transaction_state.receipts),
                "has_memory": self.has_memory[session],
            }
        return {
            **self.latest.get(session, {"status": TransactionStatus.IDLE}),
            "has_memory": self.has_memory[session],
        }

    def reset(self, session, *, close=False):
        if close and not self.contains(session):
            # A close whose acknowledgement was lost is retried against a worker
            # that already applied it. Repeating the request must reach the same
            # state, not raise: the tokenizer cannot distinguish "never applied"
            # from "applied, reply dropped", and refusing here left the session
            # unrecoverable and its slot reserved for the process lifetime.
            return
        self.require(session)
        if self.has_active_request(session):
            raise SessionError("Fence requests before resetting")
        self.release_deferred(session)
        if session in self.transactions:
            self.abort(session, self.transactions[session].id)
        if close:
            if self.residency is not None:
                self.residency.close(session)
            self.pool.release(session)
            self.instances.pop(session, None)
            self.memory_read.pop(session, None)
            self.has_memory.pop(session, None)
        else:
            slot = self.pool.sessions.get(session)
            if slot is not None:
                for storage in self.pool.storage.values():
                    storage[slot].zero_()
            self.has_memory[session] = False
        self.latest.pop(session, None)
