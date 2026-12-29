"""Decide a legal request-level Commit tile once, before its first forward."""
from math import isfinite
from dataclasses import dataclass

class Tile253:
    dataclass = dataclass
    isfinite = isfinite

    @dataclass(frozen=True)
    class SlicePlan:
        limit:int
        first_loss:int
        gap_loss:int
        work_ms:float
        worst_ms:float
        slices:int


    @staticmethod
    def pick(t,n,legal,cost,d,live,waiting,*,fallback=128,gap=55.):
        # Caller supplies only executable limits. A missing clock/estimate or no
        # valid default means no override. Never rewrite a continuation.
        if (not legal or fallback not in legal or type(n)!=int or n<=0 or
            not all(type(x) in (int,float) and Tile253.isfinite(x) for x in (t,d,gap))
            or d<=0 or gap<=0 or any(type(k)!=int or k<=0 for k in legal)):
            return None
        prices=[]
        for k in sorted(set(legal)):
            full,tail=divmod(n,k)
            parts=full+bool(tail)
            big=cost(min(k,n))
            small=cost(tail) if tail else 0
            if any(type(x) not in (int,float) or not Tile253.isfinite(x) or x<=0 for x in ([big,small] if tail else [big])):
                return None
            # Compare to an immediately runnable first token or next Decode.
            first=sum(t+q<=due<t+max(q,big) for q,due in waiting)
            threatened=sum(s.clean and t+d<=s.last+gap<t+big+d for s in live)
            service=full*big+small
            prices.append(Tile253.SlicePlan(k,first,threatened,service,max(big,small)+d,parts))
        # Dual count first. Within ties charge total compute, including every
        # additional launch, then prefer shorter blocking and fewer boundaries.
        return min(prices,key=lambda r:(r.first_loss+r.gap_loss,r.work_ms,r.worst_ms,r.slices,r.limit))

