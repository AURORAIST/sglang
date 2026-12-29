"""Explicit, process-local tickets for serialized CPU lifecycle validation."""
from dataclasses import dataclass, replace

from ..kv.session import reclaim_kv, _cache
from ..protocol import SessionError
from ..resource.ownership import native_held, kv_pages
from ..runtime.control import WorkerControl


@dataclass(frozen=True, eq=False)
class Ticket:
    session: str
    instance: str
    rid: str
    lease: object
    handle: object
    attempt: int = 0


class Retirement:
    """Exactly one coordinator per worker. Keep the original ticket with each callback."""

    def __init__(self, control):
        self.control = control
        self.workers = control.sessions
        self.live = {}

    def bind(self, rid, instance):
        w = self.workers
        record = w.requests[rid]
        sid = record.request.session
        if instance is None:
            raise SessionError("Missing instance")
        w.require(sid, instance)
        old = self.live.get(rid)
        if old is not None and old.lease is record.lease:
            return old
        ticket = Ticket(sid, instance, rid, record.lease, record.lease.handle)
        self.live[rid] = ticket
        return ticket

    def _record(self, t, *, retiring=False):
        w = self.workers
        if self.live.get(t.rid) is not t or w.instances.get(t.session) != t.instance:
            return None
        rec = w.requests.get(t.rid)
        if rec is None and retiring:
            rec = w.retiring.get(t.rid)
        if rec is None or rec.lease is not t.lease or rec.lease.handle != t.handle:
            return None
        w.pool.validate(t.handle, owner=t.session)
        return rec

    def advance(self, t, offset, count):
        rec = self._record(t)
        if rec is None or rec.complete or rec.request.operation != "commit":
            return False
        if type(offset) is not int or offset != rec.written:
            return False
        self.workers.advance(t.rid, count)
        return True

    def retract(self, t):
        rec = self._record(t)
        if rec is None or rec.complete:
            return None
        if rec.request.operation == "commit" and rec.written:
            self.workers.rewind(t.rid)
        new = replace(t, attempt=t.attempt+1)
        self.live[t.rid] = new
        return new

    def retire(self, t):
        if self._record(t, retiring=True) is None:
            return False
        WorkerControl._retire(self.control, t.session, t.rid)
        if t.lease.state != "released":
            raise SessionError("Retirement incomplete")
        if self.live.get(t.rid) is t:
            del self.live[t.rid]
        return True


@dataclass(frozen=True, eq=False)
class Reclaim:
    session: str
    instance: str
    version: int
    slot: object
    row: int
    generation: int
    history: tuple
    pages: frozenset
    mamba: frozenset
    extent: tuple



class RetirementOps:
    @staticmethod
    def _history(native):
        if native is None or native._inflight or len(native.req_nodes) != 1:
            raise SessionError("No unique idle history")
        req = next(iter(native.req_nodes.values())).req
        return tuple(req.origin_input_ids) + tuple(req.output_ids or ())

    @staticmethod
    def plan_reclaim(scheduler, sid, instance, confirmed_history):
        """CPU, dense paged KV. Caller supplies the acknowledged history, not just a length."""
        mem = scheduler.memory
        w = mem.runtime.worker_sessions
        if instance is None:
            raise SessionError("Missing instance")
        w.require(sid, instance)
        pending = getattr(mem, "_uncertain_reclaims", {}).get((sid, instance))
        if pending is not None:
            raise ReclaimUncertain(dict(pending[1]))
        if (w.has_active_request(sid) or sid in w.transactions or not mem.can_evict(sid)
                or sid in w.deferred_slots or sid in w.residency.pending_close):
            raise SessionError("Session protected")
        w.residency.require_available(sid)
        cache = _cache(scheduler)
        slot = cache.slots.get(sid)
        if slot is None:
            return None
        version = mem.get_published_version(sid)
        if (slot.memory_version != version or cache.memory_versions.get(sid) != version
                or slot.cache_protected_len or slot.last_node is not None
                or sid in cache.shadow_slots or sid in cache.commit_slots):
            raise SessionError("Unverified prefix or ownership")
        ids = _history(scheduler.session_controller.get(sid))
        if (not ids or confirmed_history is None or tuple(confirmed_history) != ids
                or len(ids) < slot.kv_committed_len or
                (slot.prefix_token_ids is not None and
                 ids[:len(slot.prefix_token_ids)] != tuple(slot.prefix_token_ids))):
            raise SessionError("Unconfirmed history")
        holder = cache.req_to_token_pool
        pages = kv_pages(holder, slot, cache.page_size)
        held = native_held(holder, [slot])
        if pages is None or held["mamba"] is None:
            raise SessionError("Cannot verify native indices")
        extent = (slot.kv_committed_len, slot.kv.kv_allocated_len)
        if not 0 <= extent[0] <= extent[1]:
            raise SessionError("Invalid KV extent")
        return Reclaim(sid, instance, version, slot, pages["row"], pages["generation"], ids,
                       frozenset(pages["pages"]), frozenset(held["mamba"]), extent)

    @staticmethod
    def execute_reclaim(scheduler, plan):
        """No future credit. Return measured free-count deltas after native release."""
        current = plan_reclaim(scheduler,plan.session,plan.instance,plan.history)
        if current is None or current.slot is not plan.slot:
            return None
        if (current.version,current.row,current.generation) != (plan.version,plan.row,plan.generation):
            raise SessionError("Changed slot generation")
        if (current.pages, current.mamba, current.extent) != (plan.pages, plan.mamba, plan.extent):
            raise SessionError("Native ownership changed")
        cache = _cache(scheduler)
        h = cache.req_to_token_pool
        a = getattr(h,"mamba_allocator",None)
        def free():
            return (h.available_size(),cache.token_to_kv_pool_allocator.available_size(),
                    a.available_size() if a is not None else 0)
        before = free()
        def observed():
            return dict(zip(("row","kv","mamba"),(y-x for x,y in zip(before,free()))))
        mem = scheduler.memory
        def uncertain(delta):
            if not hasattr(mem, "_uncertain_reclaims"):
                mem._uncertain_reclaims = {}
            mem._uncertain_reclaims[(plan.session, plan.instance)] = (plan, dict(delta))
            return ReclaimUncertain(delta)
        try:
            reclaim_kv(scheduler,plan.session)
        except Exception as exc:
            raise uncertain(observed()) from exc
        delta = observed()
        expected = dict(row=1, kv=len(plan.pages)*cache.page_size, mamba=len(plan.mamba))
        if delta != expected:
            raise uncertain(delta)
        return delta

_history = RetirementOps._history
execute_reclaim = RetirementOps.execute_reclaim
plan_reclaim = RetirementOps.plan_reclaim





class ReclaimUncertain(SessionError):
    def __init__(self, observed):
        super().__init__("Partial or unverified native release; reconcile before reuse")
        self.observed = observed


