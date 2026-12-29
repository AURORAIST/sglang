"""Threshold-excess accounting on the client time axis; no physical attribution."""
from collections import Counter,defaultdict
from itertools import accumulate
from math import isclose,ceil
from statistics import median
import json
from pathlib import Path

class Excess257:
    Counter = Counter
    Path = Path
    accumulate = accumulate
    ceil = ceil
    defaultdict = defaultdict
    isclose = isclose
    json = json
    median = median

    @staticmethod
    def split(intervals):
        # Half-open intervals [previous token + budget, next token).
        changes=Excess257.defaultdict(list)
        for key,(a,b,owner) in enumerate(intervals):
            if not a<b:raise ValueError('nonpositive interval')
            changes[a].append((1,key,owner))
            changes[b].append((-1,key,owner))
        active={}
        shared=[0.]*len(intervals)
        alone=[0.]*len(intervals)
        wall=multi=0.
        prev=None
        for t in sorted(changes):
            if active:
                dt=t-prev
                wall+=dt
                multiple=len(set(active.values()))>=2
                if multiple:multi+=dt
                for i in active:(shared if multiple else alone)[i]+=dt
            for sign,i,owner in changes[t]:
                if sign>0:active[i]=owner
                else:del active[i]
            prev=t
        assert not active
        for i,(a,b,_) in enumerate(intervals):
            assert Excess257.isclose(b-a,shared[i]+alone[i],abs_tol=1e-6)
        return wall,multi,shared,alone


    @staticmethod
    def audit(rows,label,threshold):
        q=[r for r in rows if r['op']=='query']
        v=[];tail=[];weights=Excess257.Counter()
        for j,r in enumerate(q):
            assert r['ok'] and not r['coalesced'] and len(r['gaps_ms'])==r['output_tokens']-1
            t=r['first_token_ms']
            weights[r['tenant']]+=len(r['gaps_ms'])
            for k,g in enumerate(r['gaps_ms']):
                if g>threshold:
                    v.append((t+threshold,t+g,r['tenant']))
                    tail.append(k+1==len(r['gaps_ms']))
                t+=g
        wall,multi,common,solo=Excess257.split(v)
        exp=Excess257.Counter()
        for i,(_,_,u) in enumerate(v):exp[u]+=solo[i]+common[i]
        budgets=[exp[u]/n for u,n in weights.items() if n]
        return dict(source=label,cut_ms=threshold,n=len(v),end_n=sum(tail),
            wall_ms=round(wall,3),multi_wall_ms=round(multi,3),
            total_ms=round(sum(common)+sum(solo),3),multi_flow_ms=round(sum(common),3),
            solo_flow_ms=round(sum(solo),3),solo_end_ms=round(sum(s for s,t in zip(solo,tail) if t),3),
            worst_ms_per_gap=round(max(budgets),4),median_ms_per_gap=round(Excess257.median(budgets),4))


    @staticmethod
    def metrics(rows,label):
        q=[r for r in rows if r['op']=='query']
        c=[r for r in rows if r['op']=='commit']
        assert all(r['ok'] for r in rows)
        chains=Excess257.defaultdict(list)
        for x in sorted(c,key=lambda x:x['start_ms']):chains[x['session_key']].append(x['published_version'])
        assert all(a==list(range(1,len(a)+1)) for a in chains.values())
        tt=[r['first_token_ms']-r['start_ms'] for r in q]
        gg=[max(r['gaps_ms'],default=0) for r in q]
        def p99(z):return round(sorted(z)[Excess257.ceil(.99*len(z))-1],3)
        return dict(source=label,queries=len(q),commit=len(c),ttft_p50=round(Excess257.median(tt),3),ttft_p99=p99(tt),
            gapmax=round(max(gg),3),gap_p99=p99(gg),commit_p99=p99([x['duration_ms'] for x in c]),
            joint120=sum(x<=120 and g<=55 for x,g in zip(tt,gg)),
            joint500=sum(x<=500 and g<=350 for x,g in zip(tt,gg)))


    @staticmethod
    def all_runs():
        # A fixed replay plan still permits generated history to diverge.
        # The joined audit reports content changes and independently checks commits.
        from joined257 import Joined257
        verified_main = Joined257.main
        verified_main()


if __name__=='__main__':Excess257.all_runs()
