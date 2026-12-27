"""Opt-in CPU validation of migration stages. Never installed by the serving factory."""
from .residency import Migration, ResidencyManager


class ReceiptResidency(ResidencyManager):
    """Use one recorder per serialized worker. Events are local, not TP votes."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.events = []

    def _reserve_replica(self, session, migration_id, expected, version, gpu, replica):
        # Remove the handle from the discardable set while it is a target.
        self.host.validate(replica[0], session)
        op = Migration(migration_id, "evict", expected, version, gpu, replica[0],
                       phase="copied", reuse_replica=True)
        self.active[session] = op
        del self.replicas[session]
        return "active", version, None

    def _slots(self):
        device = {("device", None, h.slot, h.generation) for h in self.gpu._allocated.values()}
        with self.host._lock:
            host = {("host", h.chunk, h.slot, h.generation)
                    for chunk in self.host._chunks.values() for h in chunk.allocated.values()}
        return device | host

    def _stage(self, name, sid, key, action, call):
        before = self._slots()
        op = self.active.get(sid)
        error = None
        result = None
        try:
            result = call()
            return result
        except Exception as exc:
            error = type(exc).__name__
            raise
        finally:
            after = self._slots()
            op = self.active.get(sid) or op
            if op and op.id != key:
                op = None
            def identity(h):
                return ("host" if hasattr(h,"chunk") else "device",
                        getattr(h,"chunk",None),h.slot,h.generation)
            self.events.append(dict(
                seq=len(self.events), session=sid, instance=self.sessions.instances.get(sid),
                migration=key, action=action, stage=name, error=error,
                phase=op.phase if op else None,
                version=op.version if op else (result[1] if result and name=="reserve" else None),
                source=identity(op.source) if op else None,
                target=identity(op.target) if op else None,
                reused=bool(op and op.reuse_replica),
                allocated=sorted(after-before), returned=sorted(before-after),
                state=self.state(sid), active=sid in self.active,
                replica=sid in self.replicas))

    def _reserve(self, session, migration_id, action, expected, scheduler, instance):
        fn = super()._reserve
        return self._stage("reserve",session,migration_id,action,
                           lambda:fn(session,migration_id,action,expected,scheduler,instance))

    def _copy(self, operation):
        return self._stage("copy",operation.source.owner,operation.id,operation.action,
                           lambda:super(ReceiptResidency,self)._copy(operation))

    def _commit(self, session, operation):
        return self._stage("commit",session,operation.id,operation.action,
                           lambda:super(ReceiptResidency,self)._commit(session,operation))

    def _release_source(self, operation):
        def release():
            if operation.action == "evict" and operation.phase == "committed":
                h = operation.source
                # Only reconcile against this worker's original pool and generation.
                if h.pool is self.gpu._identity:
                    current = self.gpu._allocated.get(h.slot)
                    free = current is None and h.slot in self.gpu._free
                    reused = current is not None and current.generation > h.generation
                    if free or reused:
                        operation.phase = "released"
                        return
            return super(ReceiptResidency,self)._release_source(operation)
        return self._stage("release",operation.source.owner,operation.id,operation.action,release)

    def _rollback(self, session, migration_id, instance):
        op = self.active.get(session)
        def rollback():
            if (op and op.id == migration_id and op.reuse_replica and op.phase == "copied"
                    and (instance is None or self.sessions.instances.get(session) == instance)):
                self.replicas[session] = (op.target,op.version)
                del self.active[session]
                return
            return super(ReceiptResidency,self)._rollback(session,migration_id,instance)
        return self._stage("rollback",session,migration_id,op.action if op else None,rollback)
