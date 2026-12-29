"""Fair-SLO cohort selector.

Choose the smallest-slack legal action. It protects first-token heads before
already-broken streams, while accounting for a live stream's next gap.
"""
from dataclasses import dataclass
from math import isfinite

class CohortGuard254:
    dataclass = dataclass
    isfinite = isfinite

    @dataclass(frozen=True)
    class Head:
        tenant: str
        ready_ms: float
        first_deadline_ms: float
        cost_ms: float
        kind: str = 'query'


    @dataclass(frozen=True)
    class Stream:
        tenant: str
        last_ms: float
        gap_ms: float
        viable: bool = True


    @dataclass(frozen=True)
    class Selection:
        kind: str
        tenant: str
        reason: str
        slack_ms: float


    @staticmethod
    def select(now, heads, streams, *, decode_ms, commit_ms, ttft_ms=500.,
               gap_ms=350., max_candidates=1, tenant_floor=None):
        """Return one query/decode/commit decision from confirmed ready heads.
        Costs are current receipts or a conservative prior, never future EOS.
        """
        values=[now,decode_ms,commit_ms,ttft_ms,gap_ms]
        if any(type(x) not in (int,float) or not CohortGuard254.isfinite(x) for x in values) or now<0 or min(decode_ms,commit_ms,ttft_ms,gap_ms)<=0:
            return CohortGuard254.Selection('native','unknown','invalid-clock-or-cost',float('inf'))
        if not heads and not streams:
            return CohortGuard254.Selection('native','none','empty',float('inf'))
        live=[s for s in streams if s.viable and type(s.last_ms) in (int,float)
              and CohortGuard254.isfinite(s.last_ms)]
        if any(s.last_ms>now for s in live):
            return CohortGuard254.Selection('native','unknown','future-live-clock',float('inf'))
        qs=[h for h in heads if h.kind=='query']
        cs=[h for h in heads if h.kind=='commit']
        # First-token slack uses the actual request start/ready deadline.
        at_risk=[h for h in qs if h.first_deadline_ms-now<=max(decode_ms,commit_ms)]
        if at_risk:
            h=min(at_risk,key=lambda x:(x.first_deadline_ms-now,x.ready_ms,x.tenant))
            return CohortGuard254.Selection('query',h.tenant,'first-token-slack',h.first_deadline_ms-now)
        # A live stream wins when a single query/commit before its next Decode
        # would cross the frozen fair gap.
        next_cost=min([h.cost_ms for h in heads]+[commit_ms]); stream_risk=[s for s in live if s.last_ms+gap_ms-now<decode_ms+next_cost]
        if stream_risk:
            s=min(stream_risk,key=lambda x:(x.last_ms+gap_ms-now,x.tenant))
            return CohortGuard254.Selection('decode',s.tenant,'stream-gap-slack',s.last_ms+gap_ms-now)
        if qs:
            h=min(qs,key=lambda x:(x.first_deadline_ms-now,x.ready_ms,x.tenant))
            return CohortGuard254.Selection('query',h.tenant,'query-cohort',h.first_deadline_ms-now)
        if cs:
            h=min(cs,key=lambda x:(x.ready_ms,x.tenant))
            return CohortGuard254.Selection('commit',h.tenant,'commit-progress',float('inf'))
        return CohortGuard254.Selection('native','none','no-legal-head',float('inf'))

