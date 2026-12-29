"""Two legal orders of one native forward and one decode, all times in ms."""
from dataclasses import dataclass
from math import isfinite

class Feasibility254:
    dataclass = dataclass
    isfinite = isfinite

    @dataclass(frozen=True)
    class Action:
        name:str
        ms:float
        legal:bool=True
        is_decode:bool=False


    @dataclass(frozen=True)
    class Live:
        last_ms:float
        viable:bool=True
        deadline_ms:float|None=None


    @dataclass(frozen=True)
    class Decision:
        action:str
        status:str
        reason:str
        exposed:int=0
        first_risk:int=0
        rescued:int=0
        blocked:int=0


    @staticmethod
    def finite(x):
        return type(x) in (int,float) and Feasibility254.isfinite(x)


    @staticmethod
    def assess(now,live,e,d,waiting_first=(),gap_ms=55.,can_yield=True):
        """e is the actual proposed packed forward. A second gap must also fit.
        'unavoidable' is local to these two orders assuming the stream continues.
        A cost estimate does not certify physical infeasibility.
        """
        if not can_yield:
            return Feasibility254.Decision('native','native','mandatory')
        if (not Feasibility254.finite(now) or any(not Feasibility254.finite(v) or v<=0 for v in (e,d,gap_ms))
            or any(not Feasibility254.finite(x) for x in waiting_first)
            or any(not Feasibility254.finite(s.last_ms) or s.last_ms>now or
                   (s.deadline_ms is not None and not Feasibility254.finite(s.deadline_ms)) for s in live)):
            return Feasibility254.Decision('native','unknown','bad-clock-or-cost')
        exposed=rescued=0
        for s in live:
            if not s.viable:continue
            deadline=s.last_ms+gap_ms if s.deadline_ms is None else s.deadline_ms
            if now+e+d>deadline:
                exposed+=1
                rescued+=int(now+d<=deadline and e+d<=gap_ms)
        cost=sum(now+e<=x<now+d+e for x in waiting_first)
        blocked=exposed-rescued
        if rescued>cost:
            return Feasibility254.Decision('decode','rescue','both-gaps-fit',exposed,cost,rescued,blocked)
        if cost:
            return Feasibility254.Decision('native','first-risk','keep-first',exposed,cost,rescued,blocked)
        if blocked:
            return Feasibility254.Decision('native','unavoidable','neither-order-fits',exposed,0,0,blocked)
        return Feasibility254.Decision('native','safe','fits')


    @staticmethod
    def decide(now,live,query,commit,decode,*,gap_ms=55.,first_budget_ms=120.,
               waiting_first=(),can_yield=True):
        # Optional alternatives, never price a mixed batch by its cheapest member.
        options=[a for a in (query,commit) if isinstance(a,Feasibility254.Action) and a.legal]
        if (not options or not isinstance(decode,Feasibility254.Action) or not decode.legal or not decode.is_decode
            or not Feasibility254.finite(first_budget_ms) or first_budget_ms<=0 or
            any(not Feasibility254.finite(a.ms) or a.ms<=0 or a.is_decode for a in options)):
            return Feasibility254.Decision('native','unknown','no-valid-alternative')
        candidate=query if waiting_first and query in options else min(options,key=lambda a:a.ms)
        return Feasibility254.assess(now,live,candidate.ms,decode.ms,waiting_first,gap_ms,can_yield)

