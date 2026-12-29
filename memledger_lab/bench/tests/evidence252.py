"""Day 251 evidence. All timestamps in milliseconds, no service calls."""
from bisect import bisect_left as left, bisect_right as right
from collections import Counter, defaultdict
import math, csv, json, hashlib
from pathlib import Path
from statistics import median

ROOT=Path(__file__).resolve().parents[3]
DAY=ROOT/'memledger_lab/results/real251/keep251/day'
CUT=8*72000
TTFT,GAP=120.,55.

class Evidence252:
    CUT = CUT
    Counter = Counter
    DAY = DAY
    GAP = GAP
    Path = Path
    ROOT = ROOT
    TTFT = TTFT
    csv = csv
    defaultdict = defaultdict
    hashlib = hashlib
    json = json
    left = left
    math = math
    median = median
    right = right

    @staticmethod
    def load():
        assert __debug__
        for fn,h in [('events.jsonl','fc5081913fbf555782c383cd2208d7c9a74e4622642712305d1a1ebb09c06db7'),
                     ('plan.jsonl','256047168b357434f9afea5ea853b59206d1642db4f4327ac84fe8a06f7b5221')]:
            assert Evidence252.hashlib.sha256((Evidence252.DAY/fn).read_bytes()).hexdigest()==h
        rows=[Evidence252.json.loads(s) for s in (Evidence252.DAY/'events.jsonl').read_text().splitlines()]
        plan=[Evidence252.json.loads(s) for s in (Evidence252.DAY/'plan.jsonl').read_text().splitlines()]
        assert len(rows)==5000 and all(r['ok'] for r in rows)
        by={(r['session_key'],r['turn'],r['op']):r for r in rows}
        assert len(by)==len(rows)
        chains=Evidence252.defaultdict(list)
        for session in sorted(plan,key=lambda r:r['arrival_ms']):
            for e in session['events']:
                r=by.pop((session['session_key'],e['turn'],e['op']))
                assert r['at_ms']==e['at_ms'] and r['tenant']==session['tenant']
                a=chains[r['tenant']]
                assert not a or a[-1]['end_ms']<=r['start_ms']
                a.append(r)
        assert not by
        return rows,chains


    @staticmethod
    def save(path,rows):
        with path.open('w',newline='',encoding='utf-8-sig') as f:
            w=Evidence252.csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


    @staticmethod
    def percentile(a,p=.99):
        return round(sorted(a)[Evidence252.math.ceil(len(a)*p)-1],3) if a else None


    @staticmethod
    def evidence(rows,out):
        q=[r for r in rows if r['op']=='query']
        c=[r for r in rows if r['op']=='commit']
        ps=sorted(r['start_ms'] for r in q)
        pe=sorted(r['first_token_ms'] for r in q)
        cs=sorted(r['start_ms'] for r in c)
        ce=sorted(r['end_ms'] for r in c)
        all_s=sorted(ps+cs)
        all_e=sorted(r['end_ms'] for r in rows)
        costs=Evidence252.defaultdict(list)
        bands=Evidence252.defaultdict(Evidence252.Counter)
        first=Evidence252.Counter()
        repeated=Evidence252.Counter()
        for r in rows:
            a=r['start_ms']
            z=r['first_token_ms'] if r['op']=='query' else r['end_ms']
            if z<Evidence252.CUT and Evidence252.left(all_s,z)-Evidence252.right(all_e,a)==1:
                costs[r['op']].append((z-a,r['input_tokens']))
        for r in q:
            t=r['first_token_ms']
            assert len(r['gaps_ms'])==r['output_tokens']-1
            ok=t-r['start_ms']<=Evidence252.TTFT
            n=0
            for i,g in enumerate(r['gaps_ms']):
                p=Evidence252.right(ps,t)-Evidence252.right(pe,t)
                m=Evidence252.right(cs,t)-Evidence252.right(ce,t)
                tag=('P' if p else '')+('C' if m else '') or 'none'
                bad=g>Evidence252.GAP
                if t+g<Evidence252.CUT and not m+p and not Evidence252.left(all_s,t+g)>Evidence252.right(all_s,t):
                    costs['decode'].append((g,1))
                if ok and n==0:
                    if t>=Evidence252.CUT or t+g<Evidence252.CUT:
                        k=('early' if t<Evidence252.CUT else 'late',tag)
                        bands[k].update(total=1,bad=int(bad))
                    if bad:
                        within=Evidence252.left(all_s,t+g)>Evidence252.right(all_s,t)
                        cause=tag if m+p else 'new' if within else 'clear'
                        first[cause]+=1
                        repeated['early10' if i<10 else 'other']+=1
                n+=bad
                t+=g
        assert sum(first.values())==1050
        Evidence252.save(out/'first_loss.csv',[dict(state=k,count=v) for k,v in sorted(first.items())])
        Evidence252.save(out/'at_risk.csv',[dict(split=k[0],state=k[1],intervals=x['total'],first_loss=x['bad'],
                              rate=round(x['bad']/x['total'],6)) for k,x in sorted(bands.items())])
        print('first',first,repeated,'exposure',dict(bands))
        print('iso',[(k,len(v),Evidence252.median(x for x,_ in v)) for k,v in costs.items()],costs['commit'])
        return costs

