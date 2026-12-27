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

def load():
    assert __debug__
    for fn,h in [('events.jsonl','fc5081913fbf555782c383cd2208d7c9a74e4622642712305d1a1ebb09c06db7'),
                 ('plan.jsonl','256047168b357434f9afea5ea853b59206d1642db4f4327ac84fe8a06f7b5221')]:
        assert hashlib.sha256((DAY/fn).read_bytes()).hexdigest()==h
    rows=[json.loads(s) for s in (DAY/'events.jsonl').read_text().splitlines()]
    plan=[json.loads(s) for s in (DAY/'plan.jsonl').read_text().splitlines()]
    assert len(rows)==5000 and all(r['ok'] for r in rows)
    by={(r['session_key'],r['turn'],r['op']):r for r in rows}
    assert len(by)==len(rows)
    chains=defaultdict(list)
    for session in sorted(plan,key=lambda r:r['arrival_ms']):
        for e in session['events']:
            r=by.pop((session['session_key'],e['turn'],e['op']))
            assert r['at_ms']==e['at_ms'] and r['tenant']==session['tenant']
            a=chains[r['tenant']]
            assert not a or a[-1]['end_ms']<=r['start_ms']
            a.append(r)
    assert not by
    return rows,chains

def save(path,rows):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def percentile(a,p=.99):
    return round(sorted(a)[math.ceil(len(a)*p)-1],3) if a else None

def evidence(rows,out):
    q=[r for r in rows if r['op']=='query']
    c=[r for r in rows if r['op']=='commit']
    ps=sorted(r['start_ms'] for r in q)
    pe=sorted(r['first_token_ms'] for r in q)
    cs=sorted(r['start_ms'] for r in c)
    ce=sorted(r['end_ms'] for r in c)
    all_s=sorted(ps+cs)
    all_e=sorted(r['end_ms'] for r in rows)
    costs=defaultdict(list)
    bands=defaultdict(Counter)
    first=Counter()
    repeated=Counter()
    for r in rows:
        a=r['start_ms']
        z=r['first_token_ms'] if r['op']=='query' else r['end_ms']
        if z<CUT and left(all_s,z)-right(all_e,a)==1:
            costs[r['op']].append((z-a,r['input_tokens']))
    for r in q:
        t=r['first_token_ms']
        assert len(r['gaps_ms'])==r['output_tokens']-1
        ok=t-r['start_ms']<=TTFT
        n=0
        for i,g in enumerate(r['gaps_ms']):
            p=right(ps,t)-right(pe,t)
            m=right(cs,t)-right(ce,t)
            tag=('P' if p else '')+('C' if m else '') or 'none'
            bad=g>GAP
            if t+g<CUT and not m+p and not left(all_s,t+g)>right(all_s,t):
                costs['decode'].append((g,1))
            if ok and n==0:
                if t>=CUT or t+g<CUT:
                    k=('early' if t<CUT else 'late',tag)
                    bands[k].update(total=1,bad=int(bad))
                if bad:
                    within=left(all_s,t+g)>right(all_s,t)
                    cause=tag if m+p else 'new' if within else 'clear'
                    first[cause]+=1
                    repeated['early10' if i<10 else 'other']+=1
            n+=bad
            t+=g
    assert sum(first.values())==1050
    save(out/'first_loss.csv',[dict(state=k,count=v) for k,v in sorted(first.items())])
    save(out/'at_risk.csv',[dict(split=k[0],state=k[1],intervals=x['total'],first_loss=x['bad'],
                          rate=round(x['bad']/x['total'],6)) for k,x in sorted(bands.items())])
    print('first',first,repeated,'exposure',dict(bands))
    print('iso',[(k,len(v),median(x for x,_ in v)) for k,v in costs.items()],costs['commit'])
    return costs
