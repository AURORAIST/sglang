"""Receipt-driven decision before native admission. Time units: milliseconds."""
from dataclasses import dataclass
from math import isfinite

class Action253:
    dataclass = dataclass
    isfinite = isfinite

    @dataclass(frozen=True)
    class Running:
        last: float
        clean: bool
        remaining: int


    @dataclass(frozen=True)
    class Head:
        ready: float
        due: float | None  # no TTFT for a write
        steps: int = 1     # remaining legal slices in the current write


    @dataclass(frozen=True)
    class Plan:
        action: str = 'native'
        reason: str = 'pass'
        exposure: int = 0
        finish: int = 0
        lost: int = 0


    @staticmethod
    def decide(t,streams,heads,*,d,p,c,overhead=0.,gap=55.,budget=480.,
               slots=2,continuation=False,safe=True,protect_tail=True,
               split=True,reserve=True,all_due=True):
        """Only choose among legal native pack, strict subset, or one Decode.
        Never split an execution, create a second chunk slot or assume future EOS.
        heads contains (proposed candidate, remaining ready queue), in that order.
        """
        pack,rest=heads
        native=Action253.Plan()
        if not pack or not safe or continuation:
            return native
        inputs=(t,d,p,c,overhead,gap,budget)
        if (any(type(x) not in (float,int) or not Action253.isfinite(x) for x in inputs)
            or min(d,p,c,gap)<=0 or min(budget,overhead)<0 or type(slots)!=int or slots<=0):
            return Action253.Plan(reason='unknown')
        all_heads=pack+rest
        if any(type(h.ready) not in (int,float) or not Action253.isfinite(h.ready) or h.ready>t or type(h.steps)!=int or h.steps<=0
               or (h.due is not None and (type(h.due) not in (int,float) or not Action253.isfinite(h.due))) for h in all_heads):
            return Action253.Plan(reason='unknown')
        if any(type(s.last) not in (int,float) or not Action253.isfinite(s.last) or s.last>t or type(s.remaining)!=int or s.remaining<=0
               for s in streams):
            return Action253.Plan(reason='unknown')
        writes=[h for h in all_heads if h.due is None]
        qs=[h for h in pack if h.due is not None]
        mixed=len(qs)<len(pack)
        e=max(c if mixed else 0,p if qs else 0)+overhead*(len(pack)-1)
        solo=p+overhead*max(len(qs)-1,0)
        # Advance a genuinely rescuable first token only if the omitted write can
        # still progress, is not a continuation and cannot be starved by this branch.
        reserve_time=min([budget]+[h.ready+budget-t for h in all_heads])
        saturated=len(writes)>=slots
        if reserve and writes:
            # Count demand in ms. Reserve up to K forward opportunities per write.
            reserve_time=min(reserve_time,budget-sum(min(h.steps,slots)*c for h in writes))
        if split and mixed and qs and not saturated and solo<=reserve_time and any(
                t+solo<=q.due<t+e for q in qs):
            return Action253.Plan('query','separate')
        if not streams or saturated or d>reserve_time:
            return Action253.Plan(reason='bound')
        # Completion-level horizon. Never classify a broken stream as a new loss.
        exposed=[s for s in streams if s.clean and t+d<=s.last+gap<t+e+d]
        # No hidden future: non-selected queries have a conservative earliest solo
        # service estimate; their future membership is not assumed.
        horizon=sorted(s.remaining*d for s in exposed if s.remaining*d<=reserve_time and d<=gap)
        best=0
        plan=Action253.Plan(reason='infeasible' if exposed else 'fit',exposure=len(exposed))
        for count,h in enumerate(horizon,1):
            lost=sum(t+e<=q.due<t+e+h for q in qs)
            if all_due:
                lost+=sum(r.due is not None and t+p<=r.due<t+p+h for r in rest)
            if count-lost>best:
                plan=Action253.Plan('decode','complete',len(exposed),count,lost)
                best=count-lost
        if best:
            return plan
        # A gap already beyond the deadline cannot be repaired. Prevent a second
        # consecutive long forward only when this does not spend a viable first.
        if protect_tail and any(t+d>s.last+gap for s in streams):
            if not any(t+e<=q.due<t+e+d for q in qs) and not any(
                    r.due is not None and t+p<=r.due<t+p+d for r in rest):
                return Action253.Plan('decode','interrupt',len(exposed))
        return plan

