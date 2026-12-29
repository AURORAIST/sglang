"""Offline audit of archived client receipts. No server or GPU calls."""
from bisect import bisect_left, bisect_right
from statistics import median
from collections import Counter
from itertools import chain

class AuditPause256:
    Counter = Counter
    bisect_left = bisect_left
    bisect_right = bisect_right
    chain = chain
    median = median

    @staticmethod
    def clusters(intervals, common=True):
        groups = []
        for event in sorted(intervals):
            a, b = event[:2]
            assert a < b
            if not groups or a >= edge:
                groups.append([])
                edge = b
            else:
                edge = (min if common else max)(edge, b)
            groups[-1].append(event)
        return groups


    @staticmethod
    def intersects(a, b, s, t):
        return a < t and s < b


    @staticmethod
    def audit(rows):
        q = [r for r in rows if r['op'] == 'query']
        commits = [(r['start_ms'],r['end_ms']) for r in rows if r['op']=='commit']
        waits = [(r['start_ms'],r['first_token_ms']) for r in q]
        slow = [(a,b) for a,b in waits if b-a>500]
        starts = sorted(r['start_ms'] for r in rows)
        live, gaps, quiet, bad = [], [], set(), set()
        def clean(a,b):
            return (AuditPause256.bisect_left(starts,b)==AuditPause256.bisect_right(starts,a) and
                    not any(s<=a<t for s,t in AuditPause256.chain(waits,commits)))
        for j,r in enumerate(q):
            t = r['first_token_ms']
            gs = r['gaps_ms']
            assert not r['coalesced'] and len(gs) == r['output_tokens']-1
            for k,g in enumerate(gs):
                assert g >= 0
                if g > 350:
                    event = (t,t+g,j,k)
                    gaps.append(event)
                    if j not in bad and waits[j][1]-waits[j][0]<=500 and clean(t,t+g):
                        quiet.add(event)
                    bad.add(j)
                t += g
            assert t <= r['end_ms']+.02
            live.append((r['first_token_ms'],t))
        groups = AuditPause256.clusters(gaps)
        out, following, preceding, affected = [], [], [], AuditPause256.Counter()
        for g in groups:
            a,b = min(x[0] for x in g),max(x[1] for x in g)
            u,v = max(x[0] for x in g),min(x[1] for x in g)
            assert u<v
            streams = {j for _,_,j,_ in g}
            crosses = {j for j,(s,t) in enumerate(live) if s<=u and t>=v}
            assert streams <= crosses
            full = clean(a,b)
            nquiet = len(quiet.intersection(g))
            if full and nquiet == len(g):
                for _,_,j,k in g:
                    r=q[j]
                    affected[r['tenant']] += 1
                    gs=r['gaps_ms']
                    if k+1<len(gs): following.append(gs[k+1])
                    if k: preceding.append(gs[k-1])
            out.append(dict(start_s=round(a/1000,5),envelope_ms=round(b-a,3),
                shared_ms=round(v-u,3),start_skew_ms=round(u-a,3),end_skew_ms=round(b-v,3),
                gaps=len(g),tenants=len({q[j]['tenant'] for j in streams}),
                streams=len(streams),crossing=len(crosses),clean=int(full),quiet_first=nquiet,
                slow_overlap=sum(AuditPause256.intersects(a,b,s,t) for s,t in slow),
                prefill_wait_overlap=sum(AuditPause256.intersects(a,b,s,t) for s,t in waits),
                commit_overlap=sum(AuditPause256.intersects(a,b,s,t) for s,t in commits)))
        print('queries,commits,long_gaps,requests,common,union,quiet_first',len(q),len(commits),
              len(gaps),len(bad),len(groups),len(AuditPause256.clusters(gaps,False)),len(quiet))
        print('ttft,intersect_long,both_metrics',len(slow),
              sum(any(AuditPause256.intersects(s,t,a,b) for a,b,_,_ in gaps) for s,t in slow),
              sum(waits[j][1]-waits[j][0]>500 for j in bad))
        print('quiet affected tenants,exposures',len(affected),sorted(AuditPause256.Counter(affected.values()).items()))
        for key,data in [('prev',preceding),('next',following)]:
            if data: print(key,'n,min,median,max',len(data),*[round(f(data),3) for f in (min,AuditPause256.median,max)])
        print('clean episodes,clean first,full coverage',sum(r['clean'] for r in out),
              sum(r['quiet_first'] for r in out if r['clean']),sum(r['streams']==r['crossing'] for r in out))
        print('quiet max interval median',round(AuditPause256.median(y-x for x,y,_,_ in quiet),3) if quiet else None)
        for r in out:
            if r['quiet_first']:print(*r.values())
        return out


if __name__ == '__main__':
    from evidence252 import Evidence252
    ROOT = Evidence252.ROOT
    load = Evidence252.load
    save = Evidence252.save
    rows,_ = load()
    result = AuditPause256.audit(rows)
    path = ROOT/'memledger_lab/results/pause256'
    path.mkdir(exist_ok=True)
    save(path/'episodes.csv',result)
