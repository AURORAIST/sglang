"""Before/after evidence at client-visible token boundaries; no causal labels."""
from pathlib import Path
from collections import defaultdict,Counter
import json,re,math
from bisect import bisect_right
from statistics import median
from evidence252 import Evidence252
ROOT = Evidence252.ROOT
save = Evidence252.save
percentile = Evidence252.percentile
OUT=ROOT/'memledger_lab/results/guard254'

class Observe254:
    Evidence252 = Evidence252
    Counter = Counter
    OUT = OUT
    Path = Path
    ROOT = ROOT
    bisect_right = bisect_right
    defaultdict = defaultdict
    json = json
    math = math
    median = median
    percentile = percentile
    re = re
    save = save

    @staticmethod
    def index(intervals):
        a,b=(sorted(x[k] for x in intervals) for k in (0,1))
        return lambda t:bisect_right(a,t)-bisect_right(b,t)


    @staticmethod
    def stats(run,path):
        rows=[Observe254.json.loads(x) for x in (path/'events.jsonl').read_text().splitlines()]
        args=Observe254.json.loads((path/'run.json').read_text())
        assert args['complete'] and all(x['ok'] for x in rows)
        q=[x for x in rows if x['op']=='query']
        c=[x for x in rows if x['op']=='commit']
        p=Observe254.index([(x['start_ms'],x['first_token_ms']) for x in q])
        m=Observe254.index([(x['start_ms'],x['end_ms']) for x in c])
        d=Observe254.defaultdict(list)
        for r in q:
            t=r['first_token_ms']
            for g in r['gaps_ms']:
                k=('P' if p(t) else '')+('C' if m(t) else '') or 'clear'
                d[k].append(g)
                t+=g
        result=[]
        for k,v in sorted(d.items()):
            late=[g for g in v if g>55]
            result.append(dict(run=run,at_start=k,n=len(v),late=len(late),pct=round(100*len(late)/len(v),2),
                               late_median=Observe254.percentile(late,.5),p99=Observe254.percentile(v),over165=sum(g>165 for g in v)))
        print('RUN',run,args['plan']['sha256'][:10],len(q),len(c),sum(x['first_token_ms']-x['start_ms']<=120 and max(x['gaps_ms'],default=0)<=55 for x in q))
        for z in result:print('gap',*z.values())
        return result


    @staticmethod
    def main():
        Observe254.OUT.mkdir(exist_ok=True,parents=True)
        r=Observe254.ROOT.parent/'experiment-runs'
        p=r/'prefill-graph-tile-matrix'
        data=[]
        for n in ['g0-t512','g1-t512','g1-t512-rep1','g1-t512-rep2','g1-t512-q512-diag']:
            data+=Observe254.stats(n,p/n/'arrival')
        for s in ('arm0','arm1'):
            data+=Observe254.stats(s,r/'commit-graph-ab'/s)
        Observe254.save(Observe254.OUT/'gaps.csv',data)
        reports=Observe254.defaultdict(list)
        for l in (p/'g1-t512-q512-diag/logs/server.log').open():
            if '"component": "memt_graph_stats"' not in l:continue
            z=Observe254.json.loads(l[l.index('{'):])
            g=Observe254.Counter()
            for k,v in z['buckets'].items():
                g.update(admitted=v['admitted'],fallback=v['fallback'])
                g.update(v['reasons'])
            reports[z['rank'],z['phase']].append(g)
        for k,v in sorted(reports.items()):
            print('counters',k,len(v),max(v,key=lambda x:x['admitted']+x['fallback']))

if __name__=='__main__':Observe254.main()
