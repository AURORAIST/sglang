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
from .empty_read import EmptyRead, EmptyReadPolicy
from .features import enabled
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
    # Published version the candidate was copied from. Publish refuses a
    # mismatched base so an old transaction can never overwrite newer state.
    base_version: int | None = None
    # Tokens this transaction will write, accumulated from commit segments that
    # were buffered instead of forwarded one by one. Their forward is the
    # publish's, so the payload belongs to the transaction, not to a segment.
    payload: list = field(default_factory=list)

    # Only the opt-in lifecycle guard sets this. Segment acceptance alone
    # does not certify that the merged forward reached the candidate.
    pending_forward: str | None = None

    @property
    def slot(self):
        return self.handle.slot


@dataclass
class StateLease:
    request: MemoryRequest
    handle: SlotHandle | None
    state: str = "active"
    empty: EmptyRead | None = None


@dataclass
class PreparedRequest:
    request: MemoryRequest
    lease: StateLease
    complete: bool = False
    receipt: str | None = None
    accessed: bool = False
    # Payload tokens an admission prepended so a commit segment could continue
    # the segment before it. The step plan bills only the new tokens.
    carried: int = 0
    # This commit segment was accepted into its transaction's buffer instead of
    # being forwarded: its tokens are written by the publish's single forward.
    buffered: bool = False
    # Payload tokens this commit's forwards have already written. A payload the
    # scheduler sliced reports one slice at a time, so the receipt only counts as
    # applied once every token of the payload is in the candidate.
    written: int = 0

    @property
    def slot(self):
        if self.lease.handle is None:
            raise SessionError("Logical empty read has no physical slot")
        return self.lease.handle.slot


class WorkerSessions:
    def __init__(self, pool):
        self.pool = pool
        self.lifecycle_trace = None
        self.empty_reads = EmptyReadPolicy(enabled("EMPTY_READ"))
        self.transactions = {}
        self.requests = {}
        self.retiring = {}
        self.residency = None
        self.deferred_slots = {}
        self.latest = {}
        self.memory_read = {}  # Also registers sessions without a GPU slot.
        self.has_memory = {}
        self.instances = {}
        # Worker-local continuation only after a confirmed native close.
        self.pending_kv_reopen = {}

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
        self.empty_reads.created(session, instance, source, session in self.pool.sessions)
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

    def reads_physical(self, request):
        record = self.requests[request.rid]
        token = record.lease.empty
        if token is not None:
            self.empty_reads.validate(self, request, token)
            return False
        return self.memory_read[request.session]

    def _ensure_published_slot(self, session):
        self.empty_reads.invalidate(session)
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
        self.pool.copy_slot(source, destination)

    def needs_begin(self, session, transaction):
        self.require(session)
        if session in self.transactions:
            if self.transactions[session].id == transaction:
                return False
            raise SessionError("Session already has a transaction")
        if not isinstance(transaction, str) or not transaction:
            raise ValueError("A transaction ID is required")
        if self.empty_reads.enabled and any(
            r.request.session == session and r.lease.empty is not None
            for group in (self.requests, self.retiring) for r in group.values()
        ):
            raise SessionError("Fence the logical read before opening a transaction")
        if len(self.transactions) >= self.pool.max_commits:
            raise CapacityError("Transaction capacity exhausted")
        return True

    def begin(self, session, transaction, *, base_version=None):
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
            transaction,
            handle,
            has_memory=self.has_memory[session],
            base_version=base_version,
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

    def prepare(self, rid, transaction=None, *, receipt=None, payload=None, empty_read=None):
        request = MemoryRequest.from_rid(rid)
        receipt = receipt or request.nonce
        self.require_gpu_access(request.session)
        if self.has_active_request(request.session):
            raise SessionError("Session has an active request")
        if empty_read is not None:
            self.empty_reads.validate(self, request, empty_read)
            if transaction is not None or payload is not None:
                raise SessionError("Empty reads cannot carry transaction data")
            self.requests[rid] = PreparedRequest(
                request, StateLease(request, None, empty=empty_read), receipt=receipt
            )
            self._trace_event("empty_acquire", request.session, None, rid=rid,
                              version=empty_read.version)
            return
        transaction_state = None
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
            if payload is not None and len(payload) != request.length:
                raise ValueError("A buffered commit segment must carry its tokens")
            handle = transaction_state.handle
            transaction_state.receipts[receipt] = ReceiptStatus.PENDING
        elif request.operation == "shadow":
            # Shadow KV is a read-only query against the unpublished candidate.
            # The lease keeps publish/abort from recycling that slot mid-prefill.
            handle = self.transaction(request.session, transaction).handle
        else:
            handle = self._ensure_published_slot(request.session)
        self.pool.pin(handle)
        record = PreparedRequest(
            request,
            StateLease(request, handle),
            receipt=receipt,
            buffered=payload is not None,
        )
        if payload is not None:
            # Accepted, not written: publish runs these tokens as one forward.
            transaction_state.payload.extend(payload)
        self.requests[rid] = record

    def note_request_access(self, rid):
        record = self.requests.get(rid)
        if (
            record is not None
            and not record.accessed
            and record.lease.empty is None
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

    def configure_lifecycle_trace(self, *, run_id=None, capacity=1024):
        from .lifecycle_trace import LifecycleTrace
        self.lifecycle_trace = None if run_id is None else LifecycleTrace(
            run_id=run_id, capacity=capacity)
        return self.lifecycle_trace

    def _trace_event(self, kind, session, handle, **fields):
        if self.lifecycle_trace is not None:
            self.lifecycle_trace.record(kind, session, self.instances.get(session), handle, **fields)

    def advance(self, rid, count):
        """Record the payload a commit's forward already wrote.

        One payload may be forwarded in several scheduler slices; the receipt
        only becomes applied once the last slice is in, so a commit that never
        finishes its prefill can never be published.
        """
        record = self.requests[rid]
        if record.complete:
            raise RuntimeError("Commit already finished")
        if type(count) is not int or count < 1:
            raise RuntimeError("A commit forward writes at least one token")
        if record.written + count > record.request.length:
            raise RuntimeError("Commit slices exceed the payload")
        record.written += count
        if self.lifecycle_trace is not None:
            session = record.request.session
            self._trace_event("write", session, record.lease.handle, rid=rid,
                              transaction=getattr(self.transactions.get(session), "id", None),
                              start=record.written-count, end=record.written)
        if record.written < record.request.length:
            return
        record.complete = True
        transaction_state = self.transactions[record.request.session]
        transaction_state.receipts[record.receipt] = ReceiptStatus.APPLIED
        transaction_state.has_memory = True

    def rewind(self, rid):
        """Put a commit's candidate back to the state its transaction started with.

        A preempted slice is retried from its first token, so the rows the
        earlier slices wrote have to be undone first; the published slot the
        transaction started from is what they are overwritten with. A query has
        no write state of its own to undo.
        """
        record = self.requests.get(rid)
        if record is None or record.complete or record.request.operation != "commit":
            return
        published = self.pool.published(record.request.session)
        if published is not None and published.slot != record.slot:
            self._copy(published.slot, record.slot)
        if self.lifecycle_trace is not None:
            self._trace_event("rewind", record.request.session, record.lease.handle,
                              rid=rid, previous_end=record.written)
        record.written = 0

    def take_payload(self, session, transaction):
        """Hand the buffered payload to the one forward that will write it."""
        transaction_state = self.transaction(session, transaction)
        payload = list(transaction_state.payload)
        transaction_state.payload.clear()
        if self.lifecycle_trace is not None:
            self._trace_event("handoff", session, transaction_state.handle,
                              transaction=transaction, tokens=len(payload))
        return payload

    def buffered_length(self, session, transaction):
        """Tokens this transaction has accepted but not written yet."""
        return len(self.transaction(session, transaction).payload)

    def fence(self, session, rid=None):
        """Retire exact IDs; late native steps become no-ops.

        A commit retired before its forward never wrote the transaction slot. Its
        receipt becomes aborted, so the transaction can no longer be published.
        A buffered segment is the exception: it has no forward of its own, and
        the publish writes its tokens, so the receipt stays applied.
        """
        for key, record in list(self.requests.items()):
            if record.request.session != session or (rid is not None and key != rid):
                continue
            del self.requests[key]
            record.lease.state = "release_pending"
            self.retiring[key] = record
            if record.request.operation == "commit" and not record.complete:
                self.transactions[session].receipts[record.receipt] = (
                    ReceiptStatus.APPLIED
                    if record.buffered
                    else ReceiptStatus.ABORTED
                )

        return [
            key
            for key, record in self.retiring.items()
            if record.request.session == session and (rid is None or key == rid)
        ]

    def finalize_release(self, request_ids):
        for rid in request_ids:
            record = self.retiring.pop(rid, None)
            if record is not None:
                if record.lease.empty is None:
                    self.pool.unpin(record.lease.handle)
                else:
                    self._trace_event("empty_release", record.request.session, None,
                                      rid=rid, version=record.lease.empty.version)
                record.lease.state = "released"
                if self.lifecycle_trace is not None and record.lease.empty is None:
                    self._trace_event("unpin", record.request.session, record.lease.handle, rid=rid)

    def release_deferred(self, session):
        handles = self.deferred_slots.get(session)
        while handles:
            self.pool.return_slot(handles[-1])
            returned = handles.pop()
            if self.lifecycle_trace is not None:
                self._trace_event("return_slot", session, returned)
        self.deferred_slots.pop(session, None)

    def validate_publish(self, session, transaction, *, current_version=None):
        transaction_state = self.transaction(session, transaction)
        if (
            transaction_state.base_version is not None
            and current_version is not None
            and transaction_state.base_version != current_version
        ):
            raise SessionError(
                "Transaction base version is stale; abort and begin again"
            )
        if self.has_active_request(session):
            raise SessionError("Fence completed requests before publishing")
        if any(
            value != ReceiptStatus.APPLIED
            for value in transaction_state.receipts.values()
        ):
            raise SessionError("Transaction has incomplete/aborted requests")
        # Preflight every handle before native reset or partial deferred cleanup.
        old = self.pool.published(session)
        if old is None:
            raise SessionError("No published MemT state to replace")
        self.pool.require_idle(old)
        self.pool.require_idle(transaction_state.handle)
        for handle in self.deferred_slots.get(session, ()):
            self.pool.require_idle(handle)
        return transaction_state

    def publish(self, session, transaction, *, current_version=None):
        transaction_state = self.validate_publish(
            session, transaction, current_version=current_version
        )
        self.release_deferred(session)
        old = self.pool.published(session)
        self.pool.promote(session, old, transaction_state.handle, transaction)
        self.deferred_slots.setdefault(session, []).append(old)
        if self.lifecycle_trace is not None:
            self._trace_event("promote", session, transaction_state.handle,
                              transaction=transaction, base_version=current_version,
                              old_slot=old.slot, old_generation=old.generation)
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
        if self.lifecycle_trace is not None:
            self._trace_event("abort_return", session, transaction_state.handle,
                              transaction=transaction)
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
        self.empty_reads.invalidate(session)
        self.release_deferred(session)
        if session in self.transactions:
            self.abort(session, self.transactions[session].id)
        if close:
            if self.residency is not None:
                self.residency.close(session)
            self.pool.release(session)
            self.pending_kv_reopen.pop(session, None)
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
