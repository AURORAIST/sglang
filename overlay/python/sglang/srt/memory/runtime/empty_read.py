"""A zero-state read is tied to a pristine session incarnation, never shared data."""
from dataclasses import dataclass

from ..protocol import SessionError


@dataclass(frozen=True)
class EmptyRead:
    session: str
    instance: str
    version: int = 0


class EmptyReadPolicy:
    def __init__(self, enabled):
        self.enabled = enabled
        self.pristine = {}

    def created(self, sid, instance, source, bound):
        if self.enabled and instance and source is None and not bound:
            self.pristine[sid] = EmptyRead(sid, instance)

    def invalidate(self, sid):
        # Never infer emptiness again from has_memory, even after abort or reset.
        self.pristine.pop(sid, None)

    def prove(self, sessions, scheduler, sid, instance, placement):
        token = self.pristine.get(sid)
        if token is None or placement != "unallocated" or token.instance != instance:
            return None
        model = getattr(getattr(scheduler, "model_config", None), "hf_config", None)
        memory = getattr(scheduler, "memory", None)
        if (getattr(model, "model_type", None) != "memt_qwen3_5_moe"
                or memory is None or memory.get_published_version(sid) != token.version
                or not memory.can_evict(sid) or not self.current(sessions, token)):
            return None
        return token

    def current(self, sessions, token):
        sid = token.session
        mgr = sessions.residency
        return (self.pristine.get(sid) is token
                and sessions.instances.get(sid) == token.instance
                and sessions.memory_read.get(sid) and not sessions.has_memory[sid]
                and sid not in sessions.transactions and sid not in sessions.latest
                and sid not in sessions.pending_kv_reopen and sid not in sessions.deferred_slots
                and sid not in sessions.pool.sessions and mgr is not None
                and sid not in mgr.cold and sid not in mgr.active
                and sid not in mgr.replicas and sid not in mgr.pending_close)

    def validate(self, sessions, request, token):
        if (request.operation != "query" or token.session != request.session
                or not self.current(sessions, token)):
            raise SessionError("Stale or invalid empty-state read")
