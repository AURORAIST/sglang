"""Preserve existing FairGuard order, admission, chunk continuation and native decode."""
from dataclasses import dataclass
from feasibility254 import Feasibility254
Live = Feasibility254.Live
assess = Feasibility254.assess
class Guard255:
    Feasibility254 = Feasibility254
    Live = Live
    assess = assess
    dataclass = dataclass

    @dataclass(frozen=True)
    class Plan:
        action:str='native'
        reason:str='pass'


    @staticmethod
    def plan(t,live,batch,pending,chunk,p,c,d,tile,*,quote,mode):
        if chunk is not None or not batch:return Guard255.Plan()
        queries=[j for j in batch if j.query]
        writes=[j for j in batch if not j.query]
        e=max(p if j.query else quote(c,min(j.unwritten,tile)) for j in batch)
        due=[j.start+500 for j in queries]
        saturated=sum(not j.query for j in pending)>=2
        # Current proposed batch only; no future input or length. Do not let an
        # unserved write be bypassed repeatedly. No hand-crafted identifier order.
        can_split=queries and writes and not saturated and t-min(j.ready for j in writes)<p
        first=can_split and any(t+p<=f<t+e for f in due)
        if mode=='first':
            return Guard255.Plan('query','split') if first else Guard255.Plan()
        # One-step rescue needs two consecutive gaps to fit. Mandatory
        # continuation and the native yield have been handled by the executor.
        alive=[Guard255.Live(j.last,j.first-j.start<=500 and j.worst<=350) for j in live]
        if first:e=p
        z=Guard255.assess(t,alive,e,d,due,350)
        if z.action=='decode' and not saturated and t+d-min(j.ready for j in batch)<=p:
            return Guard255.Plan('decode','rescue')
        if first:return Guard255.Plan('query','split')
        return Guard255.Plan(reason=z.status)

