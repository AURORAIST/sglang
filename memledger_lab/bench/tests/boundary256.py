"""Stratify archived pauses by concurrent streams and final output position."""
from itertools import accumulate
from bisect import bisect_left, bisect_right
from statistics import median
from audit_pause256 import clusters
from evidence252 import ROOT, load, save

def classify(rows,cutoff=350):
    q=[r for r in rows if r['op']=='query']
    ts=[list(accumulate(r['gaps_ms'],initial=r['first_token_ms'])) for r in q]
    gaps=[(ts[j][k],ts[j][k+1],j,k) for j,r in enumerate(q)
          for k,g in enumerate(r['gaps_ms']) if g>cutoff]
    out=[]
    for group in clusters(gaps):
        u,v=max(x[0] for x in group),min(x[1] for x in group)
        spanning={j for j,t in enumerate(ts) if t[0]<=u and t[-1]>=v}
        affected={j for a,b,j,k in group}
        assert affected<=spanning
        other=[bisect_left(ts[j],v)-bisect_right(ts[j],u) for j in spanning-affected]
        kind='single' if len(spanning)==1 else 'all' if not other else 'partial'
        tail=[j for a,b,j,k in group if k+2==len(ts[j])]
        out.append(dict(start_s=round(min(e[0] for e in group)/1000,5),kind=kind,
            crossing=len(spanning),affected=len(affected),long_gaps=len(group),
            terminal=len(tail),other_progress=sum(n>0 for n in other),other_tokens=sum(other),
            end_after_last_ms=round(median(q[j]['end_ms']-ts[j][-1] for j in tail),3) if tail else ''))
    return out

if __name__=='__main__':
    rows,_=load()
    d=ROOT/'memledger_lab/results/pause256'
    d.mkdir(exist_ok=True)
    summary=[]
    for cutoff in [250,300,350,375,400,410,425,450,500]:
        out=classify(rows,cutoff)
        if cutoff==350:
            save(d/'coverage.csv',out)
            for e in out:
                if e['kind']=='partial':print(e)
        for kind in ['all','single','partial']:
            part=[e for e in out if e['kind']==kind]
            summary.append(dict(threshold_ms=cutoff,kind=kind,episodes=len(part),
                intervals=sum(e['long_gaps'] for e in part),
                terminal=sum(e['terminal'] for e in part)))
    save(d/'sensitivity.csv',summary)
