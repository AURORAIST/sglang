"""Aggregate published arrival runs only. No row-level export or GPU access."""
from pathlib import Path
from collections import Counter
from statistics import median
import math,json,hashlib
from bisect import bisect_right
from evidence252 import Evidence252
save = Evidence252.save
ROOT = Evidence252.ROOT
percentile = Evidence252.percentile

class Matrix253:
    Evidence252 = Evidence252
    Counter = Counter
    Path = Path
    ROOT = ROOT
    bisect_right = bisect_right
    hashlib = hashlib
    json = json
    math = math
    median = median
    percentile = percentile
    save = save

    @staticmethod
    def inspect_runs():
        root=Matrix253.ROOT.parent/'experiment-runs/prefill-graph-tile-matrix'
        out=Matrix253.ROOT/'memledger_lab/results/window253'
        out.mkdir(exist_ok=True,parents=True)
        names=['g0-t128','g0-t256','g0-t512','g1-t128','g1-t256','g1-t512','g1-t512-rep1','g1-t512-rep2','g1-t512-q512','g1-t512-q512-r2','g1-t512-q512-r3']
        table=[]
        for name in names:
            folder=root/name/'arrival'
            run=Matrix253.json.loads((folder/'run.json').read_text())
            assert run['complete'] and run['parameters']['slo_gap_ms']==55 and run['parameters']['slo_ttft_ms']==120
            assert Matrix253.hashlib.sha256((folder/'plan.jsonl').read_bytes()).hexdigest()==run['plan']['sha256']
            data=[Matrix253.json.loads(x) for x in (folder/'events.jsonl').read_text().splitlines()]
            q=[r for r in data if r['op']=='query']
            c=[r for r in data if r['op']=='commit']
            assert all(r['ok'] for r in data)
            ids={(r['session_key'],r['turn'],r['op']):(r['input_tokens'],r.get('output_tokens'),r.get('output_sha256'),r.get('payload_sha256')) for r in data}
            if not table:
                plan=run['plan']['sha256']
                ref=ids
                print('reference',plan,len(q),len(c),run['parameters']['output_tokens'],sum(bool(r.get('output_sha256')) for r in q))
            assert run['plan']['sha256']==plan and set(ref)==set(ids) and len(ids)==len(data)
            tt=[r['first_token_ms']-r['start_ms'] for r in q]
            gap=[max(r['gaps_ms'],default=0) for r in q]
            commits=[r['end_ms']-r['start_ms'] for r in c]
            def counter(l):
                s,e=sorted(a for a,b in l),sorted(b for a,b in l)
                return lambda t:bisect_right(s,t)-bisect_right(e,t)
            p=counter([(r['start_ms'],r['first_token_ms']) for r in q])
            m=counter([(r['start_ms'],r['end_ms']) for r in c])
            n=Matrix253.Counter()
            for r in q:
                t=r['first_token_ms']
                for g in r['gaps_ms']:
                    k=('P' if p(t)>0 else '')+('C' if m(t)>0 else '') or 'none'
                    n[k]+=1
                    n[k+'!']+=int(g>55)
                    t+=g
            stats=dict(run=name,changed=sum(ids[k]!=v for k,v in ref.items()),first=sum(x<=120 for x in tt),dual=sum(t<=120 and g<=55 for t,g in zip(tt,gap)),tt99=Matrix253.percentile(tt),gap99=Matrix253.percentile(gap),commit50=Matrix253.percentile(commits,.5),commit99=Matrix253.percentile(commits),bad=sum(v for k,v in n.items() if k.endswith('!')),**{k+col:n[k+suffix] for k in ['none','P','C','PC'] for col,suffix in [('_risk',''),('_bad','!')]})
            table.append(stats)
            print(*stats.values())
        Matrix253.save(out/'matrix.csv',table)

if __name__=='__main__':Matrix253.inspect_runs()
