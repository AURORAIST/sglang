"""Read-only proposal over existing service heads. Never reserves or dispatches."""
from copy import copy
from dataclasses import dataclass, replace
from math import isfinite

from ..ledger.service_path import Service
from ..resource.batch_capacity import check, sample
from ..lifecycle.prefix import prefix_action


@dataclass(frozen=True)
class Option:
    head: object
    instance: str
    version: int
    phases: tuple
    service: Service | None
    native_hit: bool | None
    history: bool | None
    dependency: str | None = None
    cancelled: bool = False
    # Binding comes from the existing control plane, including the request attempt.
    attempt: int = 0
    transaction: str | None = None


@dataclass(frozen=True)
class Proposal:
    def recheck(self, barrier, options, *, ranks, epoch):
        """Validate the original decision, never retarget it to a new attempt."""
        def stop(reason):
            return Proposal(None, "recheck:"+reason, self.reasons, self.slack, None)
        if self.selected is None:
            return stop("no_selection")
        sid, inst, rid, attempt, version = self.selected
        matches = [o for o in options if o.head.req.rid == rid]
        if len(matches) != 1:
            return stop("ambiguous" if matches else "cancelled")
        o = matches[0]
        if (o.head.session, o.instance) != (sid, inst):
            return stop("reject_instance")
        if o.attempt != attempt:
            return stop("reject_attempt")
        if o.version != version:
            return stop("reject_version")
        if o.transaction != self.transaction or o.head.commit != (self.outcome == "commit"):
            return stop("reject_transaction")
        reason = _gate(barrier, o, tuple(ranks), epoch)
        if reason != "ready":
            return stop(reason)
        return self if self.binding == _binding(barrier, o) else stop("reject_generation")

    selected: tuple | None
    outcome: str
    reasons: tuple
    slack: tuple
    loss: float | int | None
    transaction: str | None = None
    binding: tuple | None = None



class Unified:
    @staticmethod
    def _binding(b, o):
        """Distinguish reused transaction names and recycled publication slots."""
        w = b.scheduler.memory.runtime.worker_sessions
        sid = o.head.session
        if o.head.commit:
            h = w.transactions[sid].handle
        else:
            lookup = getattr(w.residency.gpu,"published",None)
            h = lookup(sid) if callable(lookup) else None
        physical = None if h is None else (h.pool, h.slot, h.generation)
        return physical, o.native_hit, o.history

    @staticmethod
    def _fresh_capacity(b, ranks, phases, epoch):
        """One local CPU worker. Never substitute local counters for another rank."""
        if len(ranks) != 1:
            return "refresh_ranks"
        rank = ranks[0]
        mem = b.scheduler.memory
        cache = mem._streaming_cache()
        if cache is None:
            return "refresh"
        fresh = sample(mem.runtime.worker_sessions.residency, epoch,
                       holder=cache.req_to_token_pool, kv=cache.token_to_kv_pool_allocator)
        capped = []
        for phase in phases:
            old = phase.samples.get(rank)
            if old is None or old.epoch != epoch:
                return "refresh"
            # Counters not supplied by this worker are never trusted as fresh.
            free = {pool: old.free.get(pool) for pool in fresh.free}
            for pool, value in fresh.free.items():
                prior = free.get(pool)
                free[pool] = (min(prior,value) if type(prior) is int and type(value) is int
                              and prior >= 0 and value >= 0 else None)
            # Adder reservations and reflected amounts require a new native adder snapshot.
            if old.reflected or any(c.amounts.get("adder") for c in phase.live[rank]):
                return "refresh_adder"
            capped.append(replace(phase,samples={rank:replace(old,free=free)}))
        result = check(ranks,capped)
        if result.status != "fits":
            return result.status+":"+str((result.blocked or result.unknown)[0][2])
        return "ready"

    @staticmethod
    def _identity(b, o):
        if (type(o.attempt) is not int or o.attempt < 0 or type(o.version) is not int
                or o.version < 0 or type(o.cancelled) is not bool
                or type(o.head.commit) is not bool):
            return "invalid_identity"
        if (getattr(o.head.req, "sid", o.head.session) != o.head.session
                or getattr(o.head.req, "commit", o.head.commit) != o.head.commit):
            return "invalid_identity"
        if o.cancelled:
            return "cancelled"
        if not o.instance or b.instance_of(o.head.session) != o.instance:
            return "reject_instance"
        return None

    @staticmethod
    def _gate(b, o, ranks, epoch):
        sid = o.head.session
        mem = b.scheduler.memory
        w = mem.runtime.worker_sessions
        invalid = _identity(b, o)
        if invalid:
            return invalid
        if (sid,o.instance) in getattr(mem,"_uncertain_reclaims",{}):
            return "reconcile"
        if o.dependency is not None:
            return (o.dependency if isinstance(o.dependency, str) and o.dependency
                    and o.dependency != "ready" else "invalid_dependency")
        if w.has_active_request(sid):
            return "lease"
        if sid in w.residency.active or sid in w.residency.pending_close:
            return "migration"
        if sid in w.residency.cold:
            return "restore"
        if o.head.commit:
            tx = w.transactions.get(sid)
            if tx is None or not o.transaction or tx.id != o.transaction:
                return "transaction"
            if hasattr(w, "transaction"):
                from ..protocol import SessionError
                try:
                    w.transaction(sid, o.transaction)
                except SessionError:
                    return "transaction"
            if tx.pending_forward is not None and tx.pending_forward != o.head.req.rid:
                return "pending_forward"
            if (sid in mem.publishing or sid in mem.invalidation_pending
                    or (sid,o.instance) in b.unsettled):
                return "wait"
            if o.version != mem.get_published_version(sid):
                return "reject_version"
        else:
            if sid in w.transactions:
                return "transaction"
            lookup = getattr(w.residency.gpu, "published", None)
            if callable(lookup) and lookup(sid) is None:
                return "materialize"
            path = prefix_action(b,sid,o.instance,o.version,native_hit=o.native_hit,
                                 complete_history=o.history)
            if path not in ("reuse","rebuild"):
                return path
        if not o.phases or any(p.epoch!=epoch for p in o.phases):
            return "refresh"
        for phase in o.phases:
            for rank in ranks:
                claims = phase.live.get(rank,())
                if not any(c.key[:3]==(sid,o.instance,o.head.req.rid) for c in claims):
                    return "missing_claim"
                if not any(c.key[:3] == (sid,o.instance,o.head.req.rid)
                           and {"kv", "mamba"} <= c.amounts.keys() for c in claims):
                    return "missing_demand"
                if getattr(mem,"_uncertain_reclaims",{}) and any(
                    c.amounts.get(pool,0)!=0 for c in claims for pool in ("kv","mamba","row")
                ):
                    return "reconcile"
        capacity = _fresh_capacity(b,ranks,o.phases,epoch)
        if capacity != "ready":
            return capacity
        return "ready" if o.service is not None else "unknown_service"

    @staticmethod
    def propose(planner, barrier, options, *, ranks, epoch, now, live=(), decode_ready=False):
        """One first action only. Inputs must be newly captured by the serialized caller."""
        options = tuple(options)
        out = _rank(planner, options, lambda o, rs: _gate(barrier, o, rs, epoch),
                    ranks=ranks, now=now, live=live, decode_ready=decode_ready)
        if out.selected:
            o = next(o for o in options if o.head.req.rid == out.selected[2] and o.head.arrival <= now)
            return replace(out, binding=_binding(barrier, o))
        return out

    @staticmethod
    def _rank(planner, options, gate, *, ranks, now, live, decode_ready):
        """One common ranking pass for direct actions and preparation plans."""
        ranks=tuple(ranks)
        if (not isfinite(now) or not ranks or len(set(ranks)) != len(ranks)
                or planner.p.params.objective not in ("slack_fit", "tail")):
            raise ValueError("Requires current time, ranks and the active joint scheduler")
        reasons, slack, ready, bindings = [], [], [], {}
        transactions = {}
        for o in options:
            h=o.head
            if not isfinite(h.arrival) or (planner.p.params.objective != "tail" and (not isfinite(h.budget) or h.budget <= 0)):
                raise ValueError("Invalid arrival or SLO budget")
            if h.arrival>now:
                continue
            key=(h.session,o.instance,h.req.rid,o.attempt,o.version)
            if h.req.rid in bindings:
                raise ValueError("Ambiguous request identity")
            bindings[h.req.rid]=key
            transactions[h.req.rid]=o.transaction
            reason=gate(o,ranks)
            reasons.append((h.req.rid,reason))
            if reason!="ready":
                continue
            ready.append(replace(h,charge=o.service.total))
            if planner.p.params.objective != "tail":
                slack.append((h.req.rid,h.deadline-now-o.service.total))
        if live and not decode_ready:
            return Proposal(None,"recheck_decode",tuple(reasons),tuple(slack),None)
        if not ready:
            return Proposal(None,"decode" if live else "wait",tuple(reasons),tuple(slack),None)
        # Isolate the planner's counters and score. Existing service ranking and tie breaks.
        shadow=copy(planner)
        shadow.counters=planner.counters.copy()
        winner=shadow._select(ready,live,[],now,bool(live))
        key=bindings[winner.req.rid] if winner is not None else None
        return Proposal(key,shadow.last_score["selected"],tuple(reasons),tuple(slack),
                        shadow.last_score.get("best_loss", shadow.last_score.get("peak_ms")), transactions[key[2]] if key else None)

_binding = Unified._binding
_fresh_capacity = Unified._fresh_capacity
_gate = Unified._gate
_identity = Unified._identity
_rank = Unified._rank
propose = Unified.propose











