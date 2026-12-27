"""Rolling service opportunities. One planner per VDQ scheduler, times in seconds.

The native adder is the final authority for KV allocation. Proposals mutate
neither its lists nor the tenant ledger. Only dispatch consumes opportunities.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import inf
from time import perf_counter_ns


@dataclass(frozen=True)
class Head:
    req: object
    tenant: str
    session: object
    arrival: float
    deadline: float
    charge: float
    commit: bool
    victim: object
    service: float
    protected: bool
    behind: bool
    dependent: object = None
    forecast: float = inf
    budget: float = .120


class ServicePlanner:
    def __init__(self, policy):
        import os
        self.audit_capacity = os.environ.get("MEMT_VDQ_AUDIT_CAPACITY") == "1"
        self.p = policy
        self.missed = {}
        self.failed = set()
        self.last_score = {}
        self.counters = Counter()
        self.dispatched = set()
        self.batches = {}
        self.wait_since = {}
        self.last = {}
        self.plan = None
        self.pending = {}
        self.usage = defaultdict(Counter)
        self.service = defaultdict(Counter)
        self.token_counts = {}
        self._time = 0
        self.prepared = {}
        self.published_seconds = Counter()
        self.protected_collisions = 0
        self.force_decode = 0

    def prepared_at(self, rid, start):
        self.prepared[rid] = start
        while len(self.prepared) > 8192:
            self.prepared.pop(next(iter(self.prepared)))

    def control_sample(self, queue):
        # Rank zero is authoritative for the control plane wall clock.
        p = self.p
        timed = {}
        for r in queue:
            start = self.prepared.pop(r.rid,None)
            if start is not None:
                timed[r.rid] = start
        published, self.published_seconds = self.published_seconds, Counter()
        return (timed, dict(published), p.actions.predict("cp"))

    def settle_control(self, sample, stamp):
        timed, published, publish_price = sample
        p = self.p
        p.actions.predictions["cp"] = publish_price
        for rid,t in timed.items():
            if rid in p.arrival:
                p.arrival[rid] = min(t,stamp)
                if p.guard is not None:
                    p.guard.arrival[rid] = p.arrival[rid]
        for k,dt in published.items():
            self.record(k,"publish",dt)
            p.ledger.charge(k,dt,stamp)

    def forget(self, rid):
        self.prepared.pop(rid, None)
        self.missed.pop(rid, None)
        self.dispatched.discard(rid)
        self.failed.discard(rid)
        self.token_counts.pop(rid, None)

    def record(self, tenant, item, value):
        self.usage[tenant][item] += value

    def observe_output(self, req, now):
        p = self.p
        if p.is_commit(req):
            return
        rid = req.rid
        n = len(getattr(req, "output_ids", ()) or ())
        if n <= self.token_counts.get(rid, 0):
            return
        self.token_counts[rid] = n
        first = rid not in p.last_token
        start = p.arrival.get(rid, now) if first else p.last_token[rid]
        bound = (p.params.first_ms(req) if first else p.params.gap_ms) / 1000
        stats = self.service[p.tenant(req)]
        stats["first" if first else "gaps"] += 1
        stats["late_first" if first else "late_gap"] += int(now > start + bound + 1e-9)
        if now > start + bound + 1e-9 and rid not in self.failed:
            self.failed.add(rid)
            stats["failed_queries"] += 1
        p.last_token[rid] = now

    def _shape(self, reqs, lengths=None):
        if lengths is None or len(lengths) != len(reqs):
            lengths = [len(getattr(r, "origin_input_ids", ()) or ()) for r in reqs]
        commits = sum(self.p.is_commit(r) for r in reqs)
        kind = "q" if not commits else "c" if commits == len(reqs) else "m"
        # Total and longest length identify the packed shape, not session identities.
        bucket = lambda x: max(1, int(x)).bit_length()
        return (kind, len(reqs), bucket(sum(lengths)), bucket(max(lengths, default=0)))

    def observe_extend(self, batch, seconds):
        if seconds <= 0 or not batch.reqs:
            return
        key = self._shape(batch.reqs, getattr(batch, "extend_lens", None))
        n, old = self.batches.get(key, (0, seconds))
        cfg = self.p.params
        delta = max(-old*cfg.clip, min(old*cfg.clip, seconds-old))
        self.batches[key] = (n+1, old+cfg.alpha*delta)

    def packed(self, reqs):
        if not reqs:
            return 0.
        p = self.p
        setup = compute = 0.
        for r in reqs:
            fee = p.predict_cost_s(r)
            external = p.quotes.get(r.rid, {}).get("seconds", 0.)
            if p.is_commit(r):
                external += p.actions.predict("cp")
            setup += external
            compute += max(0., fee-external)
        n, fitted = self.batches.get(self._shape(reqs), (0, 0.))
        # Never extrapolate batching savings to a shape that has not run.
        return setup + (fitted if n >= 3 else compute)

    def decode(self, width):
        if not width:
            return 0.
        name = "d"+str(width)
        a = self.p.actions
        return a.predict(name if a.observed.get(name) else "d")

    def begin(self):
        self.plan = None
        self.pending = {}

    def _heads(self, queue, live, taken, skip, now):
        p = self.p
        cfg = p.params
        occupied = [*live, *taken]
        if len(occupied) >= cfg.decode_width:
            return []
        counts = Counter(p.tenant(r) for r in occupied)
        reserved = {p._session(r) for r in occupied if p._session(r) is not None}
        victims = {p.quotes.get(r.rid, {}).get("victim") for r in occupied}
        victims.discard(None)
        heads = {}
        for i, r in enumerate(queue):
            sid = p._session(r)
            if sid in reserved or sid in victims:
                continue
            key = ("s", sid) if sid is not None else ("r", r.rid)
            # A prepared Commit is the gate for this session. Worker checks versions.
            order = (not p.is_commit(r), p.arrival.get(r.rid, now), i)
            if key not in heads or order < heads[key][0]:
                heads[key] = (order, r)
        out = []
        for _, r in heads.values():
            if r.rid in skip:
                continue
            k = p.tenant(r)
            quote = p.quotes.get(r.rid, {})
            victim = quote.get("victim")
            if counts[k] >= cfg.max_per_tenant:
                self.counters["lane_blocked"] += 1
                continue
            if quote.get("blocked") or victim in victims or victim in reserved:
                self.counters["resource_blocked"] += 1
                continue
            if any(a.rid == r.rid for a in occupied):
                continue
            sid = p._session(r)
            start = p.arrival.get(r.rid, now)
            cost = p.predict_cost_s(r)
            limit = p.chain_start(r, now)
            budget = (cfg.ttft_ms if p.is_commit(r) else cfg.first_ms(r))/1000.
            deadline = min(start+budget, limit+cost)
            dependent = None
            if cfg.objective != "joint218":
                # Only an actual query can lose its SLO. A declared future
                # chain is a forecast, not another observed query.
                deadline = start + budget
                if p.is_commit(r):
                    deadline = inf
                    for other in queue:
                        if sid is not None and p._session(other)==sid and not p.is_commit(other):
                            due = (p.arrival.get(other.rid, now) + cfg.first_ms(other)/1000.
                                   - p.predict_cost_s(other))
                            if due < deadline:
                                deadline, dependent = due, other.rid
            elif p.is_commit(r):
                for other in queue:
                    if sid is not None and p._session(other)==sid and not p.is_commit(other):
                        deadline = min(deadline, p.score(other, now=now))
            lead = self._spent(k, now)
            protected = (self.missed.get(r.rid, 0) >= cfg.max_deferrals
                         or now-start >= 2*budget)
            behind = bool(p.guard and p.guard.is_behind(k, now))
            out.append(Head(r,k,sid,start,deadline,cost,p.is_commit(r),victim,lead,protected,behind,
                            dependent,limit+cost,budget))
        return out

    def _spent(self, tenant, now):
        ledger = self.p.ledger
        dt = max(0., now-ledger.stamp.get(tenant, now))
        decay = 0.5**(dt/ledger.halflife_s) if ledger.halflife_s > 0 else 1.
        return ledger.value.get(tenant, 0.)*decay/self.p.params.tenant_weights.get(tenant, 1.)

    def _select(self, heads, live, selected, now, allow_decode):
        if self.p.params.objective == "joint218":
            return self._select218(heads, live, selected, now, allow_decode)
        return self._slo_first(heads, live, selected, now, allow_decode)

    def _slo_first(self, heads, live, selected, now, allow_decode):
        """Compare the same arrived queries for every legal next action.

        For a queued request outside the proposed batch, its next possible
        service is a lower bound, not a reservation. A failing query can lose
        its binary SLO once only; subsequent delays still affect fairness.
        """
        p, cfg = self.p, self.p.params
        fit = cfg.objective in ("slack_fit", "slot_fit")
        gap = cfg.gap_ms / 1000.
        current = self.decode(len(live))
        active = []
        for r in live:
            if p.is_commit(r):
                continue
            last = p.last_token.get(r.rid)
            due = (p.arrival.get(r.rid, now) + cfg.first_ms(r)/1000. if last is None else last + gap)
            active.append((r.rid, p.tenant(r), due, p.chain_start(r, now)+current))
        prefix = [self.pending[r.rid] for r in selected if r.rid in self.pending]
        levels = [h.service for h in heads] + [self._spent(p.tenant(r), now) for r in live]
        floor = min(levels)
        window = cfg.window_ms / 1000.
        # No resource fairness or deferral filter is allowed to remove an
        # otherwise legal alternative before comparing predicted SLO losses.
        choices = list(heads)
        if (live and allow_decode) or selected:
            choices.append(None)
        self.protected_collisions += int(sum(h.protected for h in heads)>1)
        base_width = len(live) + sum(not p.is_commit(r) for r in selected)
        wait = [(x, min(x.deadline,x.forecast)-x.charge) for x in heads
                if min(x.deadline,x.forecast) < inf]
        eps = 1e-9
        # Candidates of the same duration displace the same other heads.
        # Cache their common latest-start check for this decision only.
        waiting_by_boundary = {}
        safe_limit = min((due for rid, _, due, _ in active
                          if rid not in self.failed and now+current <= due+1e-9),
                         default=inf)
        # Optional closed-loop simulator projection. Blocked requests may lose
        # a deadline, but never become dispatch candidates through this path.
        affected = getattr(self, "affected_projection", None)
        def evaluate(h):
            group = selected if h is None else [*selected, h.req]
            if fit and h is not None and not selected:
                n = max(1, len(getattr(h.req,"origin_input_ids",()) or ())).bit_length()
                shape = ("c" if h.commit else "q", 1, n, n)
                cost = self.packed(group) if self.batches.get(shape,(0,))[0]>=3 else h.charge
            else:
                cost = self.packed(group)
            width = base_width + int(h is not None and not h.commit)
            extended = now + cost
            next_token = extended + (self.decode(width) if live else 0.)
            # None means issue Decode now, or close an already built prefix.
            boundary = extended if group else next_token
            missed = {}
            overdue = 0.
            def check(rid, tenant, finish, due):
                nonlocal overdue
                if due == inf or finish <= due + eps:
                    return
                overdue = max(overdue, finish - due)
                if rid not in self.failed and now <= due + eps:
                    missed[rid] = tenant
            chain_risk = 0
            for rid, tenant, due, forecast in active:
                check(rid, tenant, next_token, due)
                chain_risk += int(now <= forecast and next_token > forecast + eps)
            def head_loss(x, finish):
                nonlocal chain_risk
                if not x.commit or x.dependent is not None:
                    check(x.dependent if x.commit else x.req.rid, x.tenant, finish, x.deadline)
                chain_risk += int(now <= x.forecast and finish > x.forecast + eps)
            for x in prefix:
                head_loss(x, extended)
            if fit:
                # A queue head omitted from the prefix can only use a second
                # Extend before Decode if both fit the next healthy token.
                # Otherwise reserve a Decode step before its own service.
                token_cost = self.decode(width) if live and group else 0.
                shape = (boundary,token_cost)
                if shape not in waiting_by_boundary:
                    projections = []
                    for x, latest in wait:
                        finish = boundary+x.charge
                        if token_cost and finish+token_cost > safe_limit+eps:
                            finish += token_cost
                        if finish > min(x.deadline,x.forecast)+eps:
                            projections.append((x,finish))
                    waiting_by_boundary[shape] = projections
                for x, finish in waiting_by_boundary[shape]:
                    if x is not h:
                        head_loss(x, finish)
                if h is not None:
                    head_loss(h, extended)
            else:
                for x, latest in wait:
                    if x is h:
                        head_loss(x, extended)
                    elif boundary > latest + eps:
                        head_loss(x, boundary+x.charge)
            if affected is not None:
                for rid, tenant, finish, due in affected(h, boundary):
                    check(rid, tenant, finish, due)
            # The second key is fairness among plans with equal losses only.
            worst = max(Counter(missed.values()).values(),default=0)
            if h is None:
                # If every extension is harmless, do not idle behind Decode
                # unless a service lead would push a running tenant further back.
                fair = (1, 1, 0, 0, floor, inf, 0, 0, "")
            else:
                priority = getattr(h.req,"priority",None)
                fair = (0 if h.protected else 1, 0 if h.behind else 1,
                        int(h.service>floor+window), -self.missed.get(h.req.rid,0),
                        h.service if h.service>floor+window else floor,
                        h.arrival, priority is None, priority or 0, h.req.rid)
            if fit:
                # 1. Preserve query SLO and avoid concentrating losses.
                # 2. Preserve a healthy service opportunity if still feasible.
                # 3. Spend a usable gap on a waiting head rather than rewarding
                #    a 12 ms step for leaving an already late query unserved.
                blocked = next_token > safe_limit+eps
                aging = 0. if h is None else (now-h.arrival)/h.budget
                # Among protected requests, a long context may have used its
                # larger TTFT budget already. Compare extra wall time directly.
                excess = 0. if h is None else max(0.,now-h.arrival-h.budget)
                expiry = (inf if h is None else min(h.deadline,h.forecast)-h.charge)
                urgent = h is not None and now <= expiry+eps and expiry < now+current
                if cfg.objective == "slot_fit" and len(heads)>1 and live:
                    # A new query pins a slot through Decode. When several
                    # heads compete, save viable queries first, then rescue
                    # overdue queries before speculative chain forecasts.
                    viable = h is not None and not h.commit and extended <= h.deadline+eps
                    debt = excess if h is not None and not h.commit else 0.
                    return (len(missed), worst, blocked, not viable, -debt,
                            chain_risk, fair[0], -excess, fair[1], not urgent,
                            h is None, fair[2], -aging, overdue, fair[3], fair[4],
                            fair[6], fair[7], cost, fair[8])
                return (len(missed), worst, chain_risk, blocked, fair[0], -excess,
                        fair[1], not urgent, h is None, fair[2], -aging, overdue,
                        fair[3], fair[4], fair[6], fair[7], cost, fair[8])
            # Within equal predicted loss prefer a protected/behind tenant,
            # avoid pathological lateness, then favor fair service and cost.
            return (len(missed), worst, chain_risk, fair[0], fair[1], overdue,
                    fair[2], fair[3], fair[4], fair[5], fair[6], fair[7],
                    cost if h is not None else current, fair[8])
        scored = [(evaluate(h),h) for h in choices]
        key, winner = min(scored, key=lambda item:item[0])
        self.counters["slo_comparisons"] += 1
        self.counters["actions_evaluated"] += len(scored)
        self.counters["slo_ties"] += int(sum(k[0]==key[0] for k,_ in scored)>1)
        self.counters["protection_yielded_to_slo"] += int(
            any(x is not None and x.protected and k[0]>key[0] for k,x in scored))
        if fit and live:
            self.counters["fit_defer" if winner is None else "fit_extend"] += 1
        self.last_score = dict(choices=len(scored), best_loss=key[0], chain_risk=key[2],
                               worst_loss=max(k[0] for k,_ in scored),
                               selected="decode" if winner is None and not selected else
                                        "seal" if winner is None else
                                        "commit" if winner.commit else "prefill")
        return winner



    def _select218(self, heads, live, selected, now, allow_decode):
        p = self.p
        cfg = p.params
        floor = min([h.service for h in heads]+[self._spent(p.tenant(x), now) for x in live])
        within = [h for h in heads if h.service <= floor+cfg.window_ms/1000.
                  or h.protected or h.behind]
        # If all waiting tenants lead running tenants, advance the running floor.
        if not within and live and allow_decode and not selected and self.force_decode < cfg.max_deferrals:
            return None
        pool = within or heads
        forced = [h for h in pool if h.protected]
        if forced:
            if len(forced)>1:
                self.protected_collisions += 1
            pool = [min(forced,key=lambda h:(h.arrival, -self.missed.get(h.req.rid,0),h.req.rid))]
        priority = lambda h: (getattr(h.req,"priority",None) is None,getattr(h.req,"priority",None) or 0)
        best_priority = min(map(priority,pool))
        pool = [h for h in pool if priority(h)==best_priority]
        # Up to three independent heads plus a cheapest feasible alternative.
        order = sorted(pool,key=lambda h:(not h.behind,h.deadline-h.charge,h.arrival,h.req.rid))
        shortlist = order[:3]
        cheap = min(pool,key=lambda h:h.charge)
        if all(h.req.rid != cheap.req.rid for h in shortlist):
            shortlist.append(cheap)
        gap = cfg.gap_ms/1000.
        ttft = cfg.ttft_ms/1000.
        d = self.decode(len(live))
        active = [(p.tenant(r), min((p.last_token[r.rid]+gap if r.rid in p.last_token else p.arrival.get(r.rid,now)+ttft),
                    p.chain_start(r,now)+d)) for r in live]
        def loss(h):
            # Same observations on both branches: service each shortlisted head
            # once and each current decode stream once. Replan after the first batch.
            group = [*selected]+([] if h is None else [h.req])
            duration = self.packed(group)
            clock = now + duration
            tokens = self.decode(len(live)+sum(not p.is_commit(r) for r in group)) if live else 0.
            outcomes = [(k,clock+tokens-deadline,gap) for k,deadline in active]
            for other in selected:
                due = min(p.arrival.get(other.rid,now)+ttft,
                          p.chain_start(other,now)+p.predict_cost_s(other))
                outcomes.append((p.tenant(other),clock-due,ttft))
            if h is not None:
                outcomes.append((h.tenant,clock-h.deadline,ttft))
            clock += tokens
            for x in shortlist:
                if x is not h:
                    clock += x.charge
                    outcomes.append((x.tenant,clock-x.deadline,ttft))
            late = Counter(k for k,slack,_ in outcomes if slack > 1e-9)
            severe = sum(s>b for _,s,b in outcomes)
            # Protect the next token when adding a prefix alone creates a stall.
            violation = sum(now+d<=deadline+1e-9 and now+duration+tokens>deadline+1e-9
                            for _,deadline in active)
            return (severe, max(late.values(), default=0), sum(late.values()), violation,
                    max((s for _,s,_ in outcomes),default=0.),clock,
                    h.service if h is not None else floor)
        choices = list(shortlist)
        # A bounded escape never blocks all work behind a missed deadline.
        if live and allow_decode and (selected or (not forced and self.force_decode<cfg.max_deferrals)):
            choices.append(None)
        return min(choices,key=loss)

    def candidates(self, queue, live, adder, *, allow_decode=True, ready=None):
        """Yield a suggestion, then inspect what the native adder actually accepted."""
        self.begin()
        skip = set()
        now = self.p.now()
        first = True
        while True:
            start = perf_counter_ns()
            selected = list(adder.can_run_list)
            heads = self._heads(queue, live, selected, skip, now)
            if ready is not None:
                heads = [h for h in heads if ready(h.req)]
            if first:
                self.plan = {h.req.rid:(h.tenant,h.arrival) for h in heads}
                first = False
            if not heads:
                self._elapsed(start)
                return
            choice = self._select(heads, live, selected, now, allow_decode)
            self._elapsed(start)
            if choice is None:
                self.p.vetoes += 1
                return
            rid = choice.req.rid
            skip.add(rid)
            self.pending[rid] = choice
            yield choice.req
            if not any(r.rid == rid for r in adder.can_run_list):
                self.pending.pop(rid,None)
                self.plan.pop(rid,None)
                self.counters["native_reject"] += 1

    def _elapsed(self, start):
        self._time += perf_counter_ns()-start
        self.counters["searches"] += 1

    def dispatch(self, reqs, decode=False):
        """Called once at the native dispatch boundary, never during a queue scan."""
        if self.plan is None:
            return
        ids = {r.rid for r in reqs}
        accepted = ids.intersection(self.pending)
        if not accepted and not (decode and ids and self.plan):
            self.begin()
            return
        accepted_tenants = {self.pending[i].tenant for i in accepted}
        if accepted:
            self.force_decode = 0
        else:
            self.force_decode += 1
        for rid in sorted(accepted):
            h = self.pending[rid]
            if rid in self.dispatched:
                continue
            self.p.record_start(h.req)
            self.dispatched.add(rid)
            self.p.admitted += 1
            self.missed.pop(rid,None)
            if self.p.guard:
                self.p.guard.boosted += int(h.behind)
                self.p.guard.forced += int(h.protected)
            self.counters["commit" if h.commit else "prefill"] += 1
        for rid in self.pending.keys() - ids:
            self.plan.pop(rid,None)
        for rid,(tenant,arrival) in self.plan.items():
            if rid in accepted or rid not in self.p.arrival:
                continue
            if accepted and tenant in accepted_tenants:
                # A younger sibling can still bypass this request.
                if not any(self.pending[i].arrival>arrival for i in accepted):
                    continue
            if not accepted and not any(self.p.tenant(r)!=tenant for r in reqs):
                continue
            self.missed[rid] = self.missed.get(rid,0)+1
            if self.missed[rid] > self.p.params.max_deferrals:
                self.counters["past_protection"] += 1
            self.counters["opportunities_lost"] += 1
        self.last = dict(eligible=len(self.plan), accepted=len(accepted), decode=bool(decode),
                         protected=sum(self.pending[i].protected for i in accepted))
        self.begin()

    def snapshot(self):
        return dict(counters=dict(self.counters),last=self.last,waiting=len(self.missed),
                    objective=self.p.params.objective, last_score=self.last_score,
                    slo_profile=self.p.params.slo_profile, ttft_base_ms=self.p.params.ttft_ms,
                    gap_ms=self.p.params.gap_ms,
                    failed_in_flight=len(self.failed),
                    protected_collisions=self.protected_collisions,
                    max_skips=max(self.missed.values(),default=0),search_ms=self._time/1e6,
                    shapes=len(self.batches),calibrated_shapes=sum(n>=3 for n,_ in self.batches.values()),
                    observed_service={k:dict(v) for k,v in self.service.items()},
                    resources={k:dict(v) for k,v in self.usage.items()})


    def placement(self, scheduler, manager, policy, requester, instance, common):
        """Leader proposal during coordinated admission, before pinning a slot.

        No mutation of pool/leases. The caller validates against the common TP set.
        A bounded retry is allowed only for a concrete ongoing service opportunity.
        """
        from sglang.srt.memory.ledger.cost import WRITEBACK, RESTORE
        p = self.p
        now = p.now()
        key = (requester, instance)
        start, tries = self.wait_since.get(key, (now, 0))
        deadline = p.params.ttft_ms/1000.
        window = p.params.window_ms/1000.
        live = list(getattr(getattr(scheduler,"running_batch",None),"reqs",()) or ())
        waiting = list(getattr(scheduler,"waiting_queue",()) or ())
        due = {p._session(r) for r in waiting}
        restoring = requester in manager.cold
        restore = p.transfers.predict(RESTORE)
        write = p.transfers.predict(WRITEBACK)
        if p.params.objective != "joint218":
            # Physical blocking is write-back (if needed) plus current restore.
            # Neither a debt nor a hypothetical later reuse spends link time now.
            d = self.decode(len(live))
            limits = []
            for r in live:
                if p.is_commit(r) or r.rid in self.failed:
                    continue
                last = p.last_token.get(r.rid)
                token_due = (p.arrival.get(r.rid, now)+p.params.first_ms(r)/1000. if last is None
                             else last+p.params.gap_ms/1000.)
                if now+d <= token_due+1e-9:
                    limits.append(token_due-now-d)
            next_start = {}
            for r in waiting:
                if not p.is_commit(r) and r.rid not in self.failed:
                    sid = p._session(r)
                    latest = p.arrival.get(r.rid, now)+p.params.first_ms(r)/1000.-p.predict_cost_s(r)
                    next_start[sid] = min(latest,next_start.get(sid,inf))
            def rank(item):
                sid, _, version = item
                replica = manager.replicas.get(sid)
                wb = 0. if replica and replica[1]==version else write
                physical = wb + (restore if restoring else 0.)
                affected = sum(physical > slack+1e-9 for slack in limits)
                latest = next_start.get(sid,inf)
                affected += int(now <= latest and now+physical+restore > latest+1e-9)
                tenant = p._tenant_of(sid)
                debt = policy.balance.get(tenant,0.) if policy.raw else 0.
                reuse = 1. if sid in due else policy._weight(sid)
                return (affected, min(restore,max(0.,debt)/5),
                        -self._spent(tenant,now), physical+reuse*restore, physical)
            victim = min(common,key=rank)
            burden = rank(victim)[-1]
            bounded = tries < p.params.max_deferrals and now-start < min(window,deadline)
            postpone = bounded and any(burden > x+1e-9 for x in limits)
            return victim, postpone, start, tries, burden

        def price(item):
            session, _, version = item
            replica = manager.replicas.get(session)
            wb = 0. if replica and replica[1]==version else write
            tenant = p._tenant_of(session)
            debt = policy.balance.get(tenant,0.) if policy.raw else 0.
            damage = min(restore, max(0.,debt)/5)
            reuse = 1. if session in due else policy._weight(session)
            return (wb+reuse*restore+damage, -self._spent(tenant,now))
        victim = min(common,key=price)
        burden = price(victim)[0] + (restore if restoring else 0.)
        d = self.decode(len(live))
        remaining = min((p.last_token.get(r.rid,now)+p.params.gap_ms/1000.-now-d
                         for r in live),default=inf)
        # Waiting one step can help an already running decoder, but cannot
        # magically release a published slot. Charge at most one retry per step.
        bounded = tries < p.params.max_deferrals and now-start < min(window,deadline)
        postpone = bool(live and 0 <= remaining < burden and bounded)
        return victim, postpone, start, tries, burden

    def apply_placement(self, requester, instance, decision):
        victim, postpone, start, tries, burden = decision
        key = requester, instance
        if postpone:
            self.wait_since[key] = start, tries+1
            self.counters["migration_deferred"] += 1
        else:
            self.wait_since.pop(key,None)
            self.counters["migration_selected"] += 1
        while len(self.wait_since) > 4096:
            self.wait_since.pop(next(iter(self.wait_since)))
        return victim, postpone

