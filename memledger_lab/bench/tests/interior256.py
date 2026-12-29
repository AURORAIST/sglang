"""For each partial incident, remove edge jitter before locating peer emissions."""
from itertools import accumulate
from statistics import median
from bisect import bisect_left as left, bisect_right as right

class Interior256:
    accumulate = accumulate
    left = left
    median = median
    right = right

    @staticmethod
    def interior(rows):
        q=[r for r in rows if r['op']=='query']
        ts=[list(Interior256.accumulate(r['gaps_ms'],initial=r['first_token_ms'])) for r in q]
        out=[]
        for j,t in enumerate(ts):
            for k,(a,b) in enumerate(zip(t,t[1:])):
                if b-a<=350: continue
                peers=[s for i,s in enumerate(ts) if i!=j and s[0]<=a and s[-1]>=b]
                if not peers: continue
                # A peer spanning the window must have no long gap intersecting it.
                if any(y-x>350 and x<b and y>a for s in peers for x,y in zip(s,s[1:])):
                    continue
                for trim in [1,2,5,10]:
                    ticks=[[u-a for u in s[Interior256.right(s,a+trim):Interior256.left(s,b-trim)]] for s in peers]
                    loc=[u[0] for u in ticks if len(u)==1]
                    mid=Interior256.median(loc) if loc else None
                    out.append(dict(start_s=round(a/1000,5),trim_ms=trim,terminal=int(k==len(t)-2),
                        interval_ms=round(b-a,3),peers=len(peers),one_tick=len(loc),
                        min_ticks=min(map(len,ticks)),max_ticks=max(map(len,ticks)),
                        before_ms=round(mid,3) if loc else '',after_ms=round(b-a-mid,3) if loc else ''))
        return out


if __name__=='__main__':
    from evidence252 import Evidence252
    ROOT = Evidence252.ROOT
    load = Evidence252.load
    save = Evidence252.save
    from boundary256 import Boundary256
    classify = Boundary256.classify
    rows,_=load()
    result=Interior256.interior(rows)
    assert {e['start_s'] for e in result}=={e['start_s'] for e in classify(rows) if e['kind']=='partial'}
    path=ROOT/'memledger_lab/results/pause256'
    path.mkdir(exist_ok=True)
    save(path/'interior.csv',result)
    for e in result:
        if e['trim_ms']>=2:
            assert e['one_tick']==e['peers']
    print('trim validated',len(result))
