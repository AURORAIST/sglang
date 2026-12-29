"""Opt-in lifecycle checks for serialized CPU experiments; no serving factory changes."""
from ..protocol import MemoryRequest, SessionError
from ..resource.batch_capacity import begin_claim
from ..runtime.worker_sessions import WorkerSessions



class Actions:
    @staticmethod
    def begin_batch(manager, writers):
        """Validate all writer identities before L1 checks the physical peak."""
        seen = {}
        claims = []
        for session, instance, tx in writers:
            claim = begin_claim(manager, session, instance, tx)
            key = (session, instance)
            if key in seen:
                if seen[key] != tx:
                    raise SessionError("Competing transactions on one session instance")
                continue
            seen[key] = tx
            claims.append(claim)
        return tuple(claims)

begin_batch = Actions.begin_batch



class GuardedSessions(WorkerSessions):
    """Keep the handoff obligation on the candidate transaction until fully written."""

    def take_payload(self, session, transaction):
        from ..mount import SessionMemory
        tx = self.transaction(session, transaction)
        if tx.pending_forward is not None:
            raise SessionError("Merged commit already handed off")
        if tx.payload:
            if self.has_active_request(session):
                raise SessionError("Retire buffered segments before handoff")
            merged = SessionMemory._merged_request(session, transaction, len(tx.payload))
            if merged.nonce in tx.receipts:
                raise SessionError("Merged receipt already used")
            tx.pending_forward = merged.rid
        return super().take_payload(session, transaction)

    def prepare(self, rid, transaction=None, *, receipt=None, payload=None):
        req = MemoryRequest.from_rid(rid)
        if req.operation == "commit":
            tx = self.transaction(req.session, transaction)
            if tx.pending_forward is not None and (
                rid != tx.pending_forward or payload is not None
                or (receipt is not None and receipt != req.nonce)
            ):
                raise SessionError("Only the outstanding merged forward may write")
        return super().prepare(rid, transaction, receipt=receipt, payload=payload)

    def advance(self, rid, count):
        record = self.requests[rid]
        tx = self.transaction(record.request.session, record.lease.handle.transaction)
        if record.buffered or record.request.operation != "commit" or record.lease.handle != tx.handle:
            raise SessionError("Not a live candidate write")
        super().advance(rid, count)
        if record.complete and tx.pending_forward == rid:
            tx.pending_forward = None

    def validate_publish(self, session, transaction, *, current_version=None):
        tx = super().validate_publish(session, transaction, current_version=current_version)
        if tx.payload or tx.pending_forward is not None:
            raise SessionError("Buffered writes not confirmed; finish the forward or abort")
        return tx
