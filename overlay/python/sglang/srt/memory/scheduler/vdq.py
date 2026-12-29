"""VDQ: the joint mem+KV scheduling policy.

It is the top of the decision stack and depends downward only:

* ordering and admission use the tenant ledger and the action cost table
  (``memkv``);
* the decode/prefill choice compares the predicted decode step with the
  token-gap objective and the waiting head's first-token slack;
* charging turns an observed batch duration into ledger seconds;
* the report reads the tier manager's snapshot, which is where the GPU/DRAM
  split of published state becomes visible.

It holds no reference to the scheduler: identity and commit classification are
injected callables (``adapters.py``), and the tier reader is an injected
callable too, which keeps this file free of SGLang internals.
"""

from __future__ import annotations

import time
from math import isfinite

from sglang.srt.memory.ledger.cost import (
    COMMIT,
    DECODE,
    MIXED,
    PREFILL,
    PUBLISH,
    QUERY,
    RESTORE,
    WRITEBACK,
    ActionCost,
    ActionKey,
)
from sglang.srt.memory.ledger.pricing import default_migration_cost
from sglang.srt.memory.memkv.ledger import TenantLedger
from sglang.srt.memory.params import Params
from sglang.srt.memory.scheduler.fairness import TenantFairnessController


class VdqScheduler:
    def __init__(
        self,
        params: Params,
        session_of,
        tenant_of,
        classify,
        tiers=None,
        commit_of=None,
        state_of=None,
    ):
        self.params = params
        self._session_of = session_of
        self._tenant_of = tenant_of
        # batch -> Action, the only scheduler-shaped input this policy accepts.
        self._classify = classify
        # Callable -> tier counts, or None when no tier manager exists.
        self._tiers = tiers
        # req -> bool / session -> residency state, injected by ``memory.system``.
        # Both are optional so a policy can be priced without a runtime.
        self._commit_of = commit_of
        self._state_of = state_of
        self.actions = ActionCost(
            {
                "p0": params.prefill_short_ms / 1000.0,
                "p1": params.prefill_long_ms / 1000.0,
                "d": params.decode_ms / 1000.0,
                "mixed": params.prefill_long_ms / 1000.0,
                **{f"d{n}": params.decode_ms / 1000.0
                   for n in range(1, params.decode_width + 1)},
                "c0": params.commit_short_ms / 1000.0,
                "c1": params.commit_long_ms / 1000.0,
                "cp": params.publish_ms / 1000.0,
            },
            alpha=params.alpha,
            clip=params.clip,
            short_tokens=params.short_tokens,
            adaptive=params.adaptive_cost,
            noise_target=params.cost_noise_target,
            change_threshold=params.cost_change_threshold,
            change_samples=params.cost_change_samples,
            error_beta=params.cost_error_beta,
        )
        self.ledger = TenantLedger(halflife_s=params.ledger_halflife_ms / 1000.0)
        # The process-wide transfer price the migration funnel corrects, so an
        # admission score and an eviction score cannot disagree.
        self.transfers = default_migration_cost()
        self.arrival: dict[str, float] = {}
        self.last_token: dict[str, float] = {}
        self.deferred_prefills = 0
        self.deferrals = 0
        self.admitted = 0
        self.rejected = 0
        # Admissions kept back because a cheaper waiting action could use the
        # step that this one cannot finish inside its own first-token objective.
        self.cost_deferrals = 0
        self._clock: float | None = None
        from sglang.srt.memory.planning import PhysicalPages
        self.pages = PhysicalPages() if params.physical_kv else None
        self.forecasts = {}
        self.propagated = 0
        self.guard = None
        self.quotes = {}
        self.quote_errors = 0
        self.cost_plan = {}
        self.resource_time = {}
        self.prev_slots = {}
        self.prev_raw_slots = {}
        self.slot_stamp = None
        self.vetoes = self.started = 0
        self.last_quote_counts = {}
        self.fairness = (
            TenantFairnessController(params) if params.fair_scheduling else None
        )
        self.fairness_admitted = 0
        self.fairness_deferred = 0
        self.fairness_forced = 0
        self.fairness_deferrals: dict[str, int] = {}
        from sglang.srt.memory.scheduler.service_plan import ServicePlanner
        self.planner = ServicePlanner(self)

    def attach(self, guard):
        self.guard = guard
        guard.ledger = self.ledger
        if self.fairness is not None:
            guard.fairness = self.fairness
            guard._shared_fairness = True

    def settle_resources(self, now, slots, capacity, transfers):
        # Integrate the previous sample, never charge new owners retroactively.
        dt = 0. if self.slot_stamp is None else max(0., now - self.slot_stamp)
        for name, items in (
            ("mem", self.prev_slots),
            ("slot_s", self.prev_raw_slots),
            ("writeback", transfers),
        ):
            for tenant, value in items.items():
                seconds = value * dt if name in ("mem", "slot_s") else value
                if seconds > 0:
                    totals = self.resource_time.setdefault(
                        tenant, {"mem": 0., "writeback": 0., "slot_s": 0.}
                    )
                    totals[name] = totals.get(name, 0.) + seconds
                    self.planner.record(tenant, name, seconds)
                    if self.fairness is not None:
                        if name == "slot_s":
                            self.fairness.note_resource(
                                tenant, "gpu_slot_s", seconds, now
                            )
                        elif name == "writeback":
                            self.fairness.note_resource(
                                tenant, "writeback_s", seconds, now
                            )
                    if name != "slot_s":
                        # slot_s is a reporting-only raw unit. The fairness
                        # ledger keeps billing the normalized slot share.
                        self.ledger.charge(tenant, seconds, now)
        self.prev_slots = {k: v / max(1, capacity) for k, v in slots.items()}
        self.prev_raw_slots = {k: float(v) for k, v in slots.items()}
        self.slot_stamp = now

    def record_start(self, req):
        self.started += 1
        if self.fairness_deferrals:
            self.fairness_deferrals.pop(self.tenant(req), None)
        if self.guard is not None:
            self.guard._serve(self.tenant(req))

    def protect_decode(self, running, selected, req):
        # A tentative extension can be dropped without undoing native allocations.
        if not running:
            self.deferrals = 0
            return False
        batch = [*selected, req]
        delay = sum(self.predict_cost_s(r) for r in batch)
        saved = self.deferrals, self.deferred_prefills
        veto = self.decode_is_urgent(running, batch, proposed_delay=delay)
        if selected:
            self.deferrals, self.deferred_prefills = saved
        self.vetoes += int(veto)
        return veto

    # -- the clock ----------------------------------------------------------

    def set_clock(self, now: float | None) -> None:
        """Pin ``now`` for this step, shared by every attention-TP rank.

        Admission is evaluated per rank, but the forward the ranks then run is
        one batch: a rank that reads its own clock can hold back a prefill the
        other rank starts, and from that step on the two ranks run different
        batches and block each other in the collectives. One clock per step,
        handed out by the batch leader, keeps every rank's decision identical.
        """
        self._clock = now

    def now(self) -> float:
        return time.monotonic() if self._clock is None else self._clock

    # -- identity -----------------------------------------------------------

    def _session(self, req) -> str | None:
        return self._session_of(req)

    def tenant(self, req) -> str:
        return self._tenant_of(self._session(req))

    def _in_flight(self, reqs) -> dict[str, int]:
        counts: dict[str, int] = {}
        for req in reqs:
            tenant = self.tenant(req)
            counts[tenant] = counts.get(tenant, 0) + 1
        return counts

    # -- action pricing -----------------------------------------------------

    def is_commit(self, req) -> bool:
        """Whether this request starts a commit; only the runtime knows."""
        return bool(self._commit_of(req)) if self._commit_of is not None else False

    def _session_state(self, req) -> str | None:
        if self._state_of is None:
            return None
        try:
            return self._state_of(self._session(req))
        except Exception:  # a missing tier view must never gate scheduling
            return None

    def _gpu_full(self) -> bool:
        """Whether admitting a new session would force another one out."""
        if self._tiers is None:
            return False
        try:
            resources = (self._tiers() or {}).get("resources") or {}
        except Exception:
            return False
        gpu = resources.get("gpu") or {}
        capacity = gpu.get("capacity_slots")
        used = sum((gpu.get("used_slots") or {}).values())
        return bool(capacity) and used >= capacity

    def predict_cost_s(self, req) -> float:
        """Predicted seconds this request's own action occupies the device.

        A commit pays its publish as well as its prefill; a request whose state
        lives on the host pays the restore before it can run; a new session on a
        full GPU tier pays the write-back that makes room for it. Charging these
        here is what puts the calibrated priors into admission instead of only
        into the report.
        """
        return self._service_cost(req, detailed=False)

    def action_tokens(self, req) -> int:
        """Proposed work only. Prefix matching and native admission may change it."""
        span = getattr(req, "extend_range", None)
        try:
            start = int(getattr(span, "start"))
            end = int(getattr(span, "end"))
            current = end - start
        except (TypeError, ValueError, AttributeError):
            current = 0
        if current <= 0:
            full = getattr(req, "full_untruncated_fill_ids", None)
            prefix = getattr(req, "prefix_indices", None)
            try:
                current = len(full) - len(prefix)
            except (TypeError, AttributeError):
                current = 0
        if current <= 0:
            current = len(getattr(req, "origin_input_ids", ()) or ())
        limit = getattr(req, "chunk_tokens_limit", None)
        if isinstance(limit, int) and limit > 0:
            current = min(current, limit)
        return max(1, int(current))

    def service_path(self, req):
        """Read the same prediction as admission, without adding a second fee."""
        return self._service_cost(req, detailed=True)


    def _service_cost(self, req, *, detailed):
        # Preserve the calibrated policy. Per-action spans are audited separately.
        tokens = len(getattr(req, "origin_input_ids", ()) or ())
        commit = self.is_commit(req)
        compute = self.actions.predict(
            ActionKey.batch(COMMIT if commit else QUERY, tokens=tokens)
        )
        publish = self.actions.predict(ActionKey(PUBLISH)) if commit else 0.
        quote = self.quotes.get(req.rid)
        if quote is not None:
            transfer, write = quote["seconds"], 0.
        else:
            state = self._session_state(req)
            transfer = self.transfers.predict(RESTORE) if state == "dram_resident" else 0.
            write = (self.transfers.predict(WRITEBACK)
                     if state in ("dram_resident", "unallocated") and self._gpu_full()
                     else 0.)
        if detailed:
            from sglang.srt.memory.ledger.service_path import Service
            return Service(compute, publish, transfer + write)
        # Preserve the established floating-point addition order on the hot path.
        return compute + publish + transfer + write

    def score(self, req, *, now=None, chained=False) -> float:
        """Admission/ordering key: the deadline minus the action it will run."""
        now = self.now() if now is None else now
        if self.params.cost_aware:
            cost = self.predict_cost_s(req)
        else:
            # Prefill-only pricing, the pre-cost-aware behaviour.
            tokens = len(getattr(req, "origin_input_ids", ()) or ())
            cost = self.actions.predict(ActionKey.batch(QUERY, tokens=tokens))
        chain = self.params.chain_bonus_ms / 1000.0 if chained else 0.0
        start = self.arrival.get(req.rid, now)
        if self.params.objective == "tail":
            return start - cost
        own = start + self.params.first_ms(req) / 1000.0 - cost - chain
        return min(own, self.chain_start(req, now))

    def chain_start(self, req, now):
        if not self.params.multi_version:
            return float("inf")
        plan = self.forecasts.get(self._session(req))
        if not plan:
            return float("inf")
        rows, operation, _ = plan
        if (operation == "commit") != self.is_commit(req):
            return float("inf")
        from sglang.srt.memory.planning import Forecast
        prediction = Forecast(rows, self.arrival.get(req.rid, now), operation == "commit")
        return prediction.latest(self, req, self.predict_cost_s(req))

    # Compatibility for standalone VDQ policy probes. The live dispatcher
    # consumes ServicePlanner.candidates and never combines these two APIs.
    def _defer_for_cheaper(self, req, waited: float, waiting_reqs) -> bool:
        """Keep back an action that cannot meet its own objective this step.

        Deferring loses nothing: the request would miss the objective even if it
        started now, and the existing deadline rule admits it unconditionally
        once it is late, so a cheap head can only replace a step that was
        already too late.
        """
        cost = self.predict_cost_s(req)
        if self.params.objective == "tail" or waited + cost <= self.params.ttft_ms / 1000.0:
            return False
        return any(
            other.rid != req.rid and not self.quotes.get(other.rid, {}).get("blocked")
            and self.predict_cost_s(other) < cost
            for other in waiting_reqs
        )

    # -- request lifecycle --------------------------------------------------

    def on_queued(self, req) -> None:
        now = self.now()
        if req.rid not in self.arrival:
            self.arrival[req.rid] = now
            if self.fairness is not None:
                self.fairness.note_demand(self.tenant(req), req, now)
        self.planner.native_entry(req.rid, time.monotonic())

    def on_abort(self, req) -> None:
        self.planner.forget(req.rid)
        self.arrival.pop(req.rid, None)
        if self.forecasts:
            self.forecasts.pop(self._session(req), None)
        self.last_token.pop(req.rid, None)

    # -- admission ----------------------------------------------------------

    def admit(self, req, inflight_reqs, waiting_reqs=()) -> bool:
        """One tenant's prefill, checked against width, cap and fairness.

        A tenant that is not in flight is raised to the current floor first,
        exactly like the executor's ``enter``: idle time earns no credit, so a
        tenant that returns after a pause is not starved by the others.  A
        request that has already waited past the first-token objective is
        admitted regardless, which keeps a skewed ledger from starving it
        forever.

        The decode width is enforced here rather than by rewriting SGLang's
        ``max_running_requests``: the server parameter stays whatever the
        operator launched with, and this policy simply refuses to start more
        work than one step can serve.
        """
        tenant = self.tenant(req)
        now = self.now()
        if self.fairness is not None:
            self.fairness.refresh_if_due(now)
        if len(inflight_reqs) >= self.params.decode_width:
            self.rejected += 1
            return False
        counts = self._in_flight(inflight_reqs)
        if counts.get(tenant, 0) >= self.params.max_per_tenant:
            self.rejected += 1
            return False
        quote = self.quotes.get(req.rid, {})
        victim = quote.get("victim")
        if quote.get("blocked") or (victim is not None and any(
            self.quotes.get(other.rid, {}).get("victim") == victim
            for other in inflight_reqs if other.rid != req.rid
        )):
            self.rejected += 1
            return False
        # Already selected requests may still occur in the native waiting list.
        competing = {r.rid:r for r in (*inflight_reqs, *waiting_reqs)
                     if not self.quotes.get(r.rid, {}).get("blocked")}.values()
        competing_counts = self._in_flight(competing)
        competing_counts = {t:self.params.tenant_weights.get(t, 1.) for t in competing_counts}
        floor = self.ledger.floor(competing_counts, now)
        if tenant not in counts:
            self.ledger.reenter(tenant, floor, competing_counts.get(tenant, 1), now)
        waited = now - self.arrival.get(req.rid, now)
        g = self.guard
        if g is not None and g.is_behind(tenant, now):
            g.boosted += 1
            self.admitted += 1
            return True
        if self.params.objective != "tail" and waited >= self.params.ttft_ms / 1000.0:
            self.admitted += 1
            return True
        under = self.fairness is not None and self.fairness.is_under(tenant)
        over = self.fairness is not None and self.fairness.is_over(tenant)
        if under:
            self.fairness_deferrals.pop(tenant, None)
            self.fairness_admitted += 1
            self.admitted += 1
            return True
        if over and any(
            other.rid != req.rid
            and self.tenant(other) != tenant
            and self.fairness.is_under(self.tenant(other))
            for other in waiting_reqs
        ):
            yielded = self.fairness_deferrals.get(tenant, 0)
            if yielded < self.params.max_deferrals:
                self.fairness_deferrals[tenant] = yielded + 1
                self.rejected += 1
                self.fairness_deferred += 1
                return False
            self.fairness_deferrals[tenant] = 0
            self.fairness_forced += 1
            self.admitted += 1
            return True
        defer = self.cost_plan.get(req.rid)
        if defer is None:
            defer = self._cost_gate(req, now, waiting_reqs)
        if defer:
            # The step is better spent on a cheaper action; the deadline rule
            # above admits this one once it is late, so it cannot starve.
            self.rejected += 1
            self.cost_deferrals += 1
            return False
        if self.ledger.normalized(tenant, competing_counts, now) > (
            floor + self.params.window_ms / 1000.0
        ):
            if g is not None:
                if g.deferrals.get(tenant, 0) >= self.params.max_deferrals:
                    g.forced += 1
                    self.admitted += 1
                    return True
                g.yielded += 1
                g.deferrals[tenant] = g.deferrals.get(tenant, 0) + 1
            self.rejected += 1
            return False
        self.admitted += 1
        return True

    def _cost_gate(self, req, now, waiting_reqs, cheapest=None, queries=None):
        waited = now - self.arrival.get(req.rid, now)
        if self.params.objective == "tail" or not self.params.cost_aware or waited >= self.params.ttft_ms / 1000.:
            return False
        if self.guard is not None and self.guard.is_behind(self.tenant(req), now):
            return False
        if self.chain_start(req, now) <= now:
            return False
        if self.is_commit(req) and self._session(req) is not None:
            if queries is None:
                queries = {self._session(r) for r in waiting_reqs if not self.is_commit(r)}
            if self._session(req) in queries:
                return False
        if cheapest is None:
            return self._defer_for_cheaper(req, waited, waiting_reqs)
        cost = self.predict_cost_s(req)
        return waited + cost > self.params.ttft_ms / 1000. and cheapest < cost

    def order(self, queue, *, plan_admission=False) -> None:
        """Earliest deadline first, minus the action cost, in place."""
        self.cost_plan = {}
        if not queue:
            return
        now = self.now()
        if self.fairness is not None:
            self.fairness.refresh_if_due(now)
        sessions = [self._session(req) for req in queue]
        from collections import Counter
        counts = Counter(s for s in sessions if s is not None)
        duplicate = {s for s, n in counts.items() if n > 1}
        # Only a queued commit can release a version. Do not promote every
        # query with the same session ID. No bypass of the runtime fence.
        if self.params.cost_aware:
            next_due = {}
            for item, session in zip(queue, sessions):
                if session in duplicate and not self.is_commit(item):
                    next_due[session] = min(next_due.get(session, float("inf")),
                                             self.score(item, now=now))

        if plan_admission and self.params.cost_aware:
            cheapest = min((self.predict_cost_s(r) for r in queue
                            if not self.quotes.get(r.rid, {}).get("blocked")), default=float("inf"))
            queries = {self._session(r) for r in queue if not self.is_commit(r)}
            self.cost_plan = {r.rid:self._cost_gate(r, now, queue, cheapest, queries) for r in queue}

        def deadline(req):
            session = self._session(req)
            if not self.params.cost_aware:
                return self.score(req, now=now, chained=session in duplicate)
            own = self.score(req, now=now)
            if session in next_due and self.is_commit(req):
                return min(own, next_due[session] - self.predict_cost_s(req))
            return own

        def fairness_rank(req):
            if self.fairness is None:
                return 1
            tenant = self.tenant(req)
            if self.params.objective != "tail" and now - self.arrival.get(req.rid, now) >= self.params.ttft_ms / 1000.0:
                return 1
            if self.fairness.is_under(tenant):
                return 0
            if self.fairness.is_over(tenant):
                return 2
            return 1

        def key(req):
            # Priority scheduling, when enabled, still wins over the heuristic.
            priority = getattr(req, "priority", None)
            return (
                priority is None,
                priority if priority is not None else 0,
                0 if self.guard is not None and self.guard.is_behind(self.tenant(req), now) else 1,
                self.cost_plan.get(req.rid, False),
                fairness_rank(req),
                deadline(req),
            )

        if self.forecasts:
            self.propagated += sum(self.chain_start(req, now) <= now for req in queue)
        queue.sort(key=key)

    def decode_is_urgent(self, running_reqs, waiting_reqs=(), *, proposed_delay=None) -> bool:
        """True when the next token of a running stream is about to be late.

        Deferring a prefill is only allowed while the waiting head still has
        first-token slack, and never more than ``max_deferrals`` steps in a row.
        Without both bounds a machine whose decode step is already longer than
        the gap objective would defer prefills forever.
        """
        if not running_reqs:
            self.deferrals = 0
            return False
        if self.deferrals >= self.params.max_deferrals:
            self.deferrals = 0
            return False
        now = self.now()
        if self.params.objective == "tail":
            # The live path uses the planner directly. Standalone probes retain
            # the same age order without consulting the old budget fields.
            live_age = max((now - self.last_token.get(r.rid, self.arrival.get(r.rid, now))
                            for r in running_reqs if not self.is_commit(r)), default=0.)
            head_age = max((now - self.arrival.get(r.rid, now) for r in waiting_reqs), default=0.)
            return bool(getattr(self.planner, "last_forward_was_extend", False) or live_age > head_age)
        ttft = self.params.ttft_ms / 1000.0
        if waiting_reqs:
            slack = min(
                self.arrival.get(req.rid, now) + ttft - now for req in waiting_reqs
            )
            if slack <= 0:
                self.deferrals = 0
                return False
        gap = self.params.gap_ms / 1000.0
        step = self.actions.predict_decode(len(running_reqs))
        if self.params.cost_aware and waiting_reqs:
            # Consider one possible admission, without assuming the next
            # batch can delay decode for free. Keep the bounded escape above.
            head = min(waiting_reqs, key=lambda req: self.score(req, now=now))
            step += self.predict_cost_s(head) if proposed_delay is None else proposed_delay
        if self.forecasts and waiting_reqs:
            # A live decode may be the last predecessor of several publishes.
            head = min(waiting_reqs, key=lambda req: self.score(req, now=now))
            delay = self.predict_cost_s(head) if proposed_delay is None else proposed_delay
            live_deadline = min(self.chain_start(req, now) for req in running_reqs)
            if live_deadline < min(now + delay, self.score(head, now=now)):
                self.deferrals += 1
                self.deferred_prefills += 1
                return True
        for req in running_reqs:
            last = self.last_token.get(req.rid)
            if last is not None and now - last + step >= gap:
                self.deferred_prefills += 1
                self.deferrals += 1
                return True
        self.deferrals = 0
        return False

    # -- charging -----------------------------------------------------------

    def on_batch(self, batch, duration_s: float) -> None:
        """Calibrate the action this batch performed, then charge its tenants."""
        reqs = list(getattr(batch, "reqs", ()) or ())
        if not isfinite(duration_s) or duration_s <= 0 or not reqs:
            return
        action = self._classify(batch)
        if action.kind == "mixed":
            key = ActionKey.batch(
                MIXED,
                tokens=action.tokens,
                count=getattr(action, "count", len(reqs)),
            )
        elif action.kind == DECODE:
            key = ActionKey.decode(len(reqs), tokens=action.tokens)
        else:
            key = ActionKey.batch(
                COMMIT if action.kind == COMMIT else QUERY,
                tokens=action.tokens,
                count=getattr(action, "count", len(reqs)),
            )
        self.actions.observe(key, duration_s)
        if action.kind != DECODE:
            self.planner.observe_extend(batch, duration_s)
        share = duration_s / len(reqs)
        now = self.now()
        phase = "decode" if action.kind == DECODE else "extend"
        if self.params.objective == "tail":
            self.planner.last_forward_was_extend = phase == "extend"
        for req in reqs:
            tokens = len(getattr(req, "origin_input_ids", ()) or ()) + len(
                getattr(req, "output_ids", ()) or ()
            )
            hold = (
                self.params.kv_weight
                * tokens
                * duration_s
                / max(self.params.kv_base, 1)
            )
            tenant = self.tenant(req)
            self.planner.record(tenant, "compute", share)
            self.planner.record(tenant, phase, share)
            if self.pages is None:
                self.planner.record(tenant, "kv", hold)
            if self.fairness is not None:
                self.fairness.note_resource(tenant, "compute_s", share, now)
                if self.pages is None:
                    self.fairness.note_resource(tenant, "kv_hold_s", hold, now)
            self.ledger.charge(tenant, share + (hold if self.pages is None else 0.), now)
            self.planner.observe_output(req, now)
            if getattr(req, "finished", lambda: False)():
                self.on_abort(req)

    def observe_publish(self, seconds: float) -> None:
        """Publish is a commit's second half; price it with its own class."""
        self.actions.observe(ActionKey(PUBLISH), seconds)

    def snapshot(self) -> dict:
        from sglang.srt.memory.ledger.pricing import default_migration_cost

        report = {
            "enabled": True,
            "policy": self.params.policy,
            "decode_width": self.params.decode_width,
            "max_per_tenant": self.params.max_per_tenant,
            "window_ms": self.params.window_ms,
            "ledger_halflife_ms": self.params.ledger_halflife_ms,
            "admitted": self.admitted,
            "rejected": self.rejected,
            "cost_aware": self.params.cost_aware,
            "cost_deferrals": self.cost_deferrals,
            "deferred_prefills": self.deferred_prefills,
            "ledger_s": self.ledger.snapshot(),
            "version_plans": len(self.forecasts),
            "critical_plan_checks": self.propagated,
            "physical_kv": self.pages.snapshot() if self.pages is not None else None,
            **self.actions.snapshot(),
            # The transfer price is a process-wide table, reported here so the
            # experiment view shows every action class in one place.
            "migrations": default_migration_cost().snapshot(),
        }
        report["service_plan"] = self.planner.snapshot()
        report["joint"] = dict(shared_guard=self.guard is not None, started=self.started,
                               decode_vetoes=self.vetoes, resource_seconds=self.resource_time,
                               quotes=self.last_quote_counts, quote_errors=self.quote_errors)
        if self._tiers is not None:
            # GPU vs DRAM placement of published state, owned by the tier
            # manager; the scheduler only reports it.
            report["tiers"] = self._tiers()
        if self.fairness is not None:
            self.fairness.refresh_if_due(self.now())
            report["fairness"] = self.fairness.snapshot()
            report["fairness_actions"] = {
                "admitted": self.fairness_admitted,
                "deferred": self.fairness_deferred,
                "forced": self.fairness_forced,
            }
        return report
