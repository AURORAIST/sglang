"""First primitive of a visible service plan. No allocator or policy writes.

The direct head and its first preparation share one remaining service quote.
A selected preparation is not approval of a later extend. After every receipt
the caller captures new counters and asks again. Single serialized worker.
"""
from dataclasses import dataclass, replace
from ..lifecycle.retirement import plan_reclaim
from ..protocol import SessionError
from ..resource.batch_capacity import Claim
from .unified import _binding, _gate, _identity, _fresh_capacity, _rank


@dataclass(frozen=True)
class Target:
    session: str
    instance: str
    version: int
    # Acknowledged history for reclaim. A length alone is not sufficient.
    history: tuple | None = None


@dataclass(frozen=True)
class First:
    action: str
    selected: tuple | None
    target: tuple | None
    transaction: str | None
    witness: tuple | None
    reasons: tuple
    loss: float | int | None

    def recheck(self, planner, barrier, options, *, targets, ranks, epoch,
                now, live=(), decode_ready=False):
        """Refresh from the worker. A different first primitive needs a new decision."""
        if self.selected is None:
            return False
        new = recommend(planner, barrier, options, targets=targets, ranks=ranks,
                        epoch=epoch, now=now, live=live, decode_ready=decode_ready)
        return (self.selected, self.action, self.target, self.transaction, self.witness) == (
            new.selected, new.action, new.target, new.transaction, new.witness)



class Staged:
    @staticmethod
    def _handle(h):
        return (getattr(h,"chunk",None), h.slot, h.generation)

    @staticmethod
    def _native(b, o, target):
        """Read a physical identity under the caller's serialization. No free credit."""
        w = b.scheduler.memory.runtime.worker_sessions
        m = w.residency
        action, sid = o.dependency, target.session
        w.require(o.head.session, o.instance)
        w.require(sid, target.instance)
        if action == "reclaim":
            p = plan_reclaim(b.scheduler, sid, target.instance, target.history)
            if p is None:
                return None
            # A target must relieve an actual, freshly observed native shortage.
            c = b.scheduler.memory._streaming_cache()
            h = c.req_to_token_pool
            k = c.token_to_kv_pool_allocator
            r = next(iter(o.phases[0].live))
            claims = o.phases[0].live[r]
            if any(x.amounts.get("adder") or x.amounts.get("adder_mamba") for x in claims):
                return None
            if any(type(x.amounts.get(dim,0)) is not int or x.amounts.get(dim,0)<0
                   for x in claims for dim in ("row","mamba","kv")):
                return None
            needs = {x.key: x.amounts for x in claims}
            if len(needs) != len(claims):
                return None
            cap = {"row":h.available_size(), "kv":k.available_size(),
                   "mamba":h.mamba_allocator.schedulable_available_size()}
            release = {"row":1,"kv":len(p.pages)*c.page_size,"mamba":len(p.mamba)}
            if not any(release[k] and sum(d.get(k,0) for d in needs.values())>cap[k] for k in cap):
                return None
            return ("native", id(p.slot), p.row, p.generation, p.pages, p.mamba,
                    p.extent, p.history), {}
        published = m.gpu.published(sid)
        cold = m.cold.get(sid)
        if action == "evict" and published is not None and cold is None:
            if m.gpu.published(o.head.session) is not None or m.gpu.has_published_capacity():
                return None
            m.gpu.require_idle(published)
            replica = m.replicas.get(sid)
            if replica is not None and replica[1] == target.version:
                m.host.validate(replica[0], sid)
                return ("replica", _handle(published), _handle(replica[0])), {}
            return ("write", _handle(published)), {"host": 1}
        if action == "restore" and cold is not None and published is None:
            m.host.validate(cold, sid)
            return ("host", _handle(cold)), {"device": 1, "published": 1}
        if action == "materialize" and cold is None and published is None:
            if target.version != 0 or w.has_memory.get(sid) is not False:
                return None
            return ("empty",), {"device": 1, "published": 1}
        if action == "begin" and published is not None and cold is None:
            return ("published", _handle(published)), {"device": 1, "candidate": 1}
        return None

    @staticmethod
    def recommend(planner, barrier, options, *, targets, ranks, epoch, now,
                  live=(), decode_ready=False):
        """Targets are proposals from placement. The owner still validates every action."""
        return _recommend(planner, barrier, options, targets=targets, ranks=ranks,
                          epoch=epoch, now=now, live=live, decode_ready=decode_ready,
                          probe=_native)

    @staticmethod
    def _recommend(planner, barrier, options, *, targets, ranks, epoch, now,
                   live, decode_ready, probe):
        mem = barrier.scheduler.memory
        w = mem.runtime.worker_sessions
        evidence = {}
        inputs = {}
        pinned = {planner.p._session(r) for r in live}

        def gate(o, rs):
            h = o.head
            rid, sid = h.req.rid, h.session
            inputs[rid] = o
            a = o.dependency
            if a is None:
                if sid in pinned:
                    return "lease"
                why = _gate(barrier, o, rs, epoch)
                if why == "ready":
                    evidence[rid] = None, _binding(barrier, o)
                return why
            if a not in ("reclaim", "evict", "materialize", "restore", "begin"):
                return "unsupported_dependency"
            invalid = _identity(barrier, o)
            if invalid:
                return invalid
            if len(rs) != 1:
                return "refresh_ranks"
            if o.service is None:
                return "unknown_service"
            if getattr(mem, "_uncertain_reclaims", {}):
                return "reconcile"
            t = targets.get(rid)
            if not isinstance(t, Target) or not t.instance:
                return "missing_target"
            if a in ("reclaim", "evict"):
                if t.session == sid or (a == "evict" and t.session != h.victim):
                    return "reject_victim"
            elif (t.session, t.instance, t.version) != (sid, o.instance, o.version):
                return "reject_target"
            if a == "begin" and (not h.commit or not o.transaction):
                return "transaction"
            if h.commit and (not isinstance(o.transaction, str) or not o.transaction):
                return "transaction"
            if not h.commit and not (o.native_hit is True or
                                   (o.native_hit is False and o.history is True)):
                return "history_required"
            for s, inst, v in ((sid, o.instance, o.version), (t.session, t.instance, t.version)):
                if barrier.instance_of(s) != inst:
                    return "reject_instance"
                if type(v) is not int or v < 0 or mem.get_published_version(s) != v:
                    return "reject_version"
                if s in pinned or w.has_active_request(s):
                    return "lease"
                if s in w.transactions:
                    return "transaction"
                if s in w.residency.active or s in w.residency.pending_close:
                    return "migration"
                if (s in mem.publishing or s in mem.invalidation_pending
                        or (s,inst) in barrier.unsettled or not mem.can_evict(s)):
                    return "wait"
            if len(o.phases) != 1 or o.phases[0].epoch != epoch:
                return "refresh"
            phase, rank = o.phases[0], rs[0]
            current = phase.live.get(rank, ())
            key = (sid, o.instance, rid)
            own = [c for c in current if c.key[:3] == key]
            # Replace exactly one not-yet-issued extent. Preserve every other
            # simultaneous reservation, never erase a live increment or receipt.
            if (len(own) != 1 or own[0].key != key or phase.completed
                    or not {"kv","mamba"} <= own[0].amounts.keys()):
                return "missing_claim"
            try:
                observation = probe(barrier, o, t)
            except SessionError:
                return "protected"
            if observation is None:
                return "refresh_target"
            witness, demand = observation
            claim = Claim((*key, a, t.session, t.instance, t.version), demand)
            claims = [claim if c is own[0] else c for c in current]
            pre = replace(phase, name=a, live={rank: claims})
            reason = _fresh_capacity(barrier, rs, (pre,), epoch)
            if reason == "ready":
                evidence[rid] = (t.session, t.instance, t.version), witness
            return reason

        score = _rank(planner, options, gate, ranks=ranks, now=now, live=live,
                      decode_ready=decode_ready)
        action, target, witness = score.outcome, None, None
        if score.selected:
            rid = score.selected[2]
            if rid in evidence:
                action = inputs[rid].dependency or action
                target, witness = evidence[rid]
        return First(action, score.selected, target, score.transaction, witness,
                     score.reasons, score.loss)

_handle = Staged._handle
_native = Staged._native
_recommend = Staged._recommend
recommend = Staged.recommend







