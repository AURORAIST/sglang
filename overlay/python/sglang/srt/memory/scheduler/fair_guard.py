"""Tenant fairness guard on the native admission and dispatch path.

Three bounds, all read from ``Params``:

* at most ``max_per_tenant`` requests of one tenant run at the same time; more
  wait in the queue instead of being admitted;
* a tenant whose recent service leads the cheapest competing tenant by more than
  ``window_ms`` yields the step to the tenants behind it;
* a tenant that has yielded ``max_deferrals`` times in a row is served next, so
  the window can never starve it.

A tenant that just missed the first-token or the token-gap objective is boosted
ahead of the others and skips the window check. That is the back-pressure the
two objectives need: without it the violation would only be a number in a
report, and a straggler would keep yielding to the tenant already ahead of it.

Nothing here schedules a step: the guard answers "may this request start" and
"in which order", and SGLang's loop keeps owning the step. Every hook is only
called when ``MEMT_FAIR_GUARD=1``, which is what keeps the native path
unchanged for every other deployment.
"""

from __future__ import annotations

import time

from sglang.srt.memory.memkv.ledger import TenantLedger
from sglang.srt.memory.params import Params
from sglang.srt.memory.scheduler.fairness import TenantFairnessController


class FairGuard:
    def __init__(self, params: Params, session_of, tenant_of):
        self.params = params
        self.output_counts = {}
        self._session_of = session_of
        self._tenant_of = tenant_of
        # Recent service per tenant, normalised by that tenant's concurrency, so
        # a busy tenant is compared on rate rather than on lifetime spend.
        self.ledger = TenantLedger(halflife_s=params.ledger_halflife_ms / 1000.0)
        self.arrival: dict[str, float] = {}
        self.last_token: dict[str, float] = {}
        # Requests whose first token has been observed; TTFT is measured once.
        self.first_token: set[str] = set()
        # Consecutive steps each tenant yielded to the tenants behind it.
        self.deferrals: dict[str, int] = {}
        # Moment each tenant's last objective violation was observed.
        self.behind: dict[str, float] = {}
        self.admitted = 0
        self.queued = 0
        self.yielded = 0
        # Served although the window said to yield: bounded deferral or boost.
        self.forced = 0
        self.boosted = 0
        self.ttft_violations = 0
        self.gap_violations = 0
        self.fairness = (
            TenantFairnessController(params) if params.fair_scheduling else None
        )
        self._shared_fairness = False
        self.fairness_admitted = 0
        self.fairness_yielded = 0
        self.fairness_forced = 0
        self._clock: float | None = None

    # -- the clock ----------------------------------------------------------

    def set_clock(self, now: float | None) -> None:
        """Pin ``now`` for this step, shared by every attention-TP rank.

        The guard decides per rank which prefill starts, but the ranks then run
        one batch: a rank reading its own clock can yield a request the other
        rank serves, and the two ranks run different batches from then on and
        block each other in the collectives.
        """
        self._clock = now

    def now(self) -> float:
        return time.monotonic() if self._clock is None else self._clock

    # -- identity -----------------------------------------------------------

    def tenant(self, req) -> str:
        return self._tenant_of(self._session_of(req))

    def _in_flight(self, reqs) -> dict[str, int]:
        counts: dict[str, int] = {}
        for req in reqs:
            tenant = self.tenant(req)
            counts[tenant] = counts.get(tenant, 0) + 1
        return counts

    # -- request lifecycle --------------------------------------------------

    def on_queued(self, req) -> None:
        now = self.now()
        if req.rid not in self.arrival:
            self.arrival[req.rid] = now
            if self.fairness is not None and not self._shared_fairness:
                self.fairness.note_demand(self.tenant(req), req, now)

    def on_abort(self, req) -> None:
        self.arrival.pop(req.rid, None)
        self.last_token.pop(req.rid, None)
        self.first_token.discard(req.rid)
        self.output_counts.pop(req.rid, None)

    # -- admission ----------------------------------------------------------

    def is_behind(self, tenant: str, now: float | None = None) -> bool:
        """Whether this tenant is currently missing a protected objective."""
        if self.params.objective == "tail":
            return False
        stamp = self.behind.get(tenant)
        if stamp is None:
            return False
        now = self.now() if now is None else now
        if now - stamp > self.params.ttft_ms / 1000.0:
            # One objective window has passed without a new violation.
            self.behind.pop(tenant, None)
            return False
        return True

    def admit(self, req, inflight_reqs, waiting_reqs=()) -> bool:
        """May this request start in this step, given who it competes with?"""
        tenant = self.tenant(req)
        now = self.now()
        if self.fairness is not None:
            self.fairness.refresh_if_due(now)
        counts = self._in_flight(inflight_reqs)
        if counts.get(tenant, 0) >= self.params.max_per_tenant:
            # Queue instead of admitting: the tenant already uses its lanes.
            self.queued += 1
            return False
        competing = (*inflight_reqs, *waiting_reqs)
        competing_counts = self._in_flight(competing)
        floor = self.ledger.floor(competing_counts, now)
        if tenant not in counts:
            # No credit for idle time: a returning tenant starts at the floor.
            self.ledger.reenter(tenant, floor, competing_counts.get(tenant, 1), now)
        if self.is_behind(tenant, now):
            self.boosted += 1
            self._serve(tenant)
            return True
        if self.fairness is not None and self.fairness.is_under(tenant):
            self.fairness_admitted += 1
            self._serve(tenant)
            return True
        lead = self.ledger.normalized(tenant, competing_counts, now) - floor
        fairness_over = (
            self.fairness is not None and self.fairness.is_over(tenant)
        )
        under_waiting = fairness_over and any(
            other.rid != req.rid
            and self.tenant(other) != tenant
            and self.fairness.is_under(self.tenant(other))
            for other in waiting_reqs
        )
        if lead > self.params.window_ms / 1000.0 or under_waiting:
            yielded = self.deferrals.get(tenant, 0)
            if yielded < self.params.max_deferrals:
                self.deferrals[tenant] = yielded + 1
                self.yielded += 1
                if under_waiting:
                    self.fairness_yielded += 1
                return False
            # Bounded: after ``max_deferrals`` yields the tenant is served, so
            # the leading quantity cannot starve it.
            self.deferrals[tenant] = 0
            self.forced += 1
            if under_waiting:
                self.fairness_forced += 1
            self._serve(tenant)
            return True
        self._serve(tenant)
        return True

    def _serve(self, tenant: str) -> None:
        self.deferrals[tenant] = 0
        self.behind.pop(tenant, None)
        self.admitted += 1

    def order(self, queue, *, preserve_order=False) -> None:
        """Stable inside each protection class with VDQ. Standalone uses FIFO."""
        if not queue:
            return
        now = self.now()
        if self.fairness is not None:
            self.fairness.refresh_if_due(now)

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
            priority = getattr(req, "priority", None)
            return (
                priority is None,
                priority if priority is not None else 0,
                0 if self.is_behind(self.tenant(req), now) else 1,
                fairness_rank(req),
                0 if preserve_order else self.arrival.get(req.rid, now),
            )

        queue.sort(key=key)

    # -- observations -------------------------------------------------------

    def observe_outputs(self, batch, policy):
        """Scheduler-visible output progress only. HTTP delivery is measured by the client."""
        if self.params.objective == "tail":
            for req in batch.reqs:
                if req.finished():
                    self.on_abort(req)
            return
        now = policy.now()
        for req in batch.reqs:
            rid = req.rid
            n = len(getattr(req, "output_ids", ()) or ())
            if not policy.is_commit(req) and n > self.output_counts.get(rid, 0):
                self.output_counts[rid] = n
                tenant = self.tenant(req)
                if rid not in self.first_token:
                    self.first_token.add(rid)
                    if now - self.arrival.get(rid, now) > self.params.first_ms(req) / 1000. + 1e-9:
                        self.ttft_violations += 1
                        self.behind[tenant] = now
                elif now - self.last_token[rid] > self.params.gap_ms / 1000. + 1e-9:
                    self.gap_violations += 1
                    self.behind[tenant] = now
                self.last_token[rid] = now
            if getattr(req, "finished", lambda: False)():
                self.on_abort(req)

    def on_batch(self, batch, duration_s: float) -> None:
        """Charge recent service and record the two protected objectives."""
        reqs = list(getattr(batch, "reqs", ()) or ())
        if duration_s <= 0 or not reqs:
            return
        now = self.now()
        gap = None if self.params.objective == "tail" else self.params.gap_ms / 1000.0
        share = duration_s / len(reqs)
        for req in reqs:
            tenant = self.tenant(req)
            if self.fairness is not None and not self._shared_fairness:
                self.fairness.note_resource(tenant, "compute_s", share, now)
            arrival = self.arrival.get(req.rid)
            if gap is not None and arrival is not None and req.rid not in self.first_token:
                self.first_token.add(req.rid)
                if now - arrival > self.params.first_ms(req)/1000. + 1e-9:
                    self.ttft_violations += 1
                    self.behind[tenant] = now
            last = self.last_token.get(req.rid)
            if gap is not None and last is not None and now - last > gap:
                self.gap_violations += 1
                self.behind[tenant] = now
            tokens = len(getattr(req, "origin_input_ids", ()) or ()) + len(
                getattr(req, "output_ids", ()) or ()
            )
            hold = (
                self.params.kv_weight
                * tokens
                * duration_s
                / max(self.params.kv_base, 1)
            )
            if self.fairness is not None and not self._shared_fairness:
                self.fairness.note_resource(tenant, "kv_hold_s", hold, now)
            self.ledger.charge(tenant, share + hold, now)
            self.last_token[req.rid] = now
            if getattr(req, "finished", lambda: False)():
                self.on_abort(req)

    def snapshot(self) -> dict:
        now = self.now()
        report = {
            "enabled": True,
            "max_per_tenant": self.params.max_per_tenant,
            "window_ms": self.params.window_ms,
            "max_deferrals": self.params.max_deferrals,
            "ttft_ms": self.params.ttft_ms,
            "gap_ms": self.params.gap_ms,
            "admitted": self.admitted,
            "queued_over_lanes": self.queued,
            "yielded": self.yielded,
            "forced": self.forced,
            "boosted": self.boosted,
            "ttft_violations": self.ttft_violations,
            "gap_violations": self.gap_violations,
            "behind": sorted(
                # is_behind prunes expired entries, so iterate a copy: mutating
                # the dict under iteration raises at snapshot time.
                tenant for tenant in list(self.behind) if self.is_behind(tenant, now)
            ),
            "deferrals": {
                tenant: count for tenant, count in self.deferrals.items() if count
            },
            "ledger_s": self.ledger.snapshot(),
        }
        if self.fairness is not None:
            self.fairness.refresh_if_due(now)
            report["fairness"] = self.fairness.snapshot()
            report["fairness_actions"] = {
                "admitted": self.fairness_admitted,
                "yielded": self.fairness_yielded,
                "forced": self.fairness_forced,
            }
        return report
