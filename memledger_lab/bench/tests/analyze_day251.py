"""Section 251: offline analysis of full day only. No service or schedule changes."""
import csv, json, math, hashlib, sys, bisect, itertools
from pathlib import Path
from statistics import median, mean
from collections import Counter, defaultdict
BASE=Path(__file__).resolve().parents[2]/'results/real251'
src=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(exist_ok=False,parents=True)
src=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(exist_ok=False,parents=True)
e=[json.loads(x) for x in src.read_text().splitlines()]
q=[r for r in e if r['op']=='query']; c=[r for r in e if r['op']=='commit']
q=[r for r in e if r['op']=='query']; c=[r for r in e if r['op']=='commit']
cp=sorted(c,key=lambda x:x['start_ms']);ca=[x['start_ms'] for x in cp]
cp=sorted(c,key=lambda x:x['start_ms']);ca=[x['start_ms'] for x in cp]
by=defaultdict(list);dep=Counter()
by=defaultdict(list);dep=Counter()
Q=[];C=[];G=[]
Q=[];C=[];G=[]
Q=[];C=[];G=[]
hours=[]
S=[]
cl=[]
M=defaultdict(list);G.sort();ts=[r[0] for r in G]
M=defaultdict(list);G.sort();ts=[r[0] for r in G]
tab=[]
T=sorted(Q,key=lambda x:x['plan_ttft_ms'],reverse=True)[:36]
src=Path(sys.argv[1]);out=Path(sys.argv[2])
src=Path(sys.argv[1]);out=Path(sys.argv[2])
ev=[json.loads(x) for x in src.read_text().splitlines()]
by=defaultdict(list);parts=[];norm=[];episodes=[]
by=defaultdict(list);parts=[];norm=[];episodes=[]
by=defaultdict(list);parts=[];norm=[];episodes=[]
by=defaultdict(list);parts=[];norm=[];episodes=[]
slices=defaultdict(list);tol=1
slices=defaultdict(list);tol=1
K_EXAMPLE=max((x for x in Q),key=lambda x:x['plan_ttft_ms'])['session']
K=sorted(parts,key=lambda x:-x['plan_to_first_ms'])
rows=[]
ctx=[(0,0),(0,1),(1,0),(1,1)];ws=sorted(set(b for b,z in slices))
ctx=[(0,0),(0,1),(1,0),(1,1)];ws=sorted(set(b for b,z in slices))
supported={b:sum(len(slices[b,c]) for c in ctx) for b in ws if all(slices[b,c] for c in ctx)}
n=sum(supported.values());print(supported,n)
qrows=list(csv.DictReader((out/'queries_day.csv').open(encoding='utf-8-sig')))
src=Path(sys.argv[1]);out=Path(sys.argv[2]);ev=[json.loads(x) for x in src.read_text().splitlines()]
src=Path(sys.argv[1]);out=Path(sys.argv[2]);ev=[json.loads(x) for x in src.read_text().splitlines()]
src=Path(sys.argv[1]);out=Path(sys.argv[2]);ev=[json.loads(x) for x in src.read_text().splitlines()]
groups=defaultdict(list)
steps=[];scenarios=[]
steps=[];scenarios=[]
class AnalyzeDay251:
    M = M
    n = n
    out = out
    src = src
    ts = ts
    BASE = BASE
    C = C
    Counter = Counter
    G = G
    K = K
    K_EXAMPLE = K_EXAMPLE
    Path = Path
    Q = Q
    S = S
    T = T
    bisect = bisect
    by = by
    c = c
    ca = ca
    cl = cl
    cp = cp
    csv = csv
    ctx = ctx
    defaultdict = defaultdict
    dep = dep
    e = e
    episodes = episodes
    ev = ev
    groups = groups
    hashlib = hashlib
    hours = hours
    itertools = itertools
    json = json
    math = math
    mean = mean
    median = median
    norm = norm
    parts = parts
    q = q
    qrows = qrows
    rows = rows
    scenarios = scenarios
    slices = slices
    steps = steps
    supported = supported
    sys = sys
    tab = tab
    tol = tol
    ws = ws

    @staticmethod
    def pct(v,q=.99):
        return round(sorted(v)[AnalyzeDay251.math.ceil(len(v)*q)-1],4) if v else None

    @staticmethod
    def fmt(v):return round(v,5)

    @staticmethod
    def rate(n,d):return round(n*100/d,5) if d else None

    @staticmethod
    def save(n,rows):
        with (AnalyzeDay251.out/(n+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
            w=AnalyzeDay251.csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

    @staticmethod
    def ix(pairs):
        a=sorted(x for x,y in pairs);b=sorted(y for x,y in pairs)
        return lambda t:bisect.bisect_right(a,t)-bisect.bisect_right(b,t)

    @staticmethod
    def inp_band(n):return '1-128' if n<=128 else '129-512' if n<=512 else '513-1024' if n<=1024 else '1025-2048' if n<=2048 else '2049+'

    @staticmethod
    def hour(t):return int(t//72000)+1

    @staticmethod
    def count_runs(seq):
        sizes=[len(list(g)) for k,g in AnalyzeDay251.itertools.groupby(seq) if k]
        return max(sizes,default=0)

    @staticmethod
    def summary(name,items):
        n=len(items);ok=sum(x['good'] for x in items)
        return dict(group=name,n=n,good=ok,pct=AnalyzeDay251.rate(ok,n),first_ok=sum(x['ttft_ok'] for x in items),gap_ok=sum(x['gap_ok'] for x in items),
            avg_bad_gaps=AnalyzeDay251.fmt(AnalyzeDay251.mean(x['bad_gaps'] for x in items)),median_bad_gaps=AnalyzeDay251.median(x['bad_gaps'] for x in items),
            p99_ttft_ms=AnalyzeDay251.pct([x['ttft_ms'] for x in items]),p99_maxgap_ms=AnalyzeDay251.pct([x['maxgap_ms'] for x in items]),
            p99_plan_ms=AnalyzeDay251.pct([x['plan_ttft_ms'] for x in items]),wait_for_prev=sum(x['dependency_ms']>0 for x in items),
            above1s=sum(x['plan_ttft_ms']>1000 for x in items),total_prev_ms=AnalyzeDay251.fmt(sum(x['dependency_ms'] for x in items)))

    @staticmethod
    def group_table(field,group):
        val=AnalyzeDay251.defaultdict(list)
        for x in AnalyzeDay251.Q:val[group(x)].append(x)
        return [dict(dimension=field,**AnalyzeDay251.summary(n,ys)) for n,ys in sorted(val.items())]


    @staticmethod
    def ix(seq):
        from bisect import bisect_right
        a,b=zip(*seq);a=sorted(a);b=sorted(b);return lambda t:bisect_right(a,t)-bisect_right(b,t)

    @staticmethod
    def save(name,rows):
        with (AnalyzeDay251.out/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
            w=AnalyzeDay251.csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


    @staticmethod
    def save(name,rows):
        with (AnalyzeDay251.out/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
            w=AnalyzeDay251.csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

assert __debug__ and Path(sys.argv[1]).resolve()==BASE/'keep251/day/events.jsonl' and Path(sys.argv[2]).resolve().parent==BASE
assert hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest()=='fc5081913fbf555782c383cd2208d7c9a74e4622642712305d1a1ebb09c06db7'
src=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(exist_ok=False,parents=True)
assert len(e)==5000 and all(r['ok'] and r['at_ms']==r['eligible_ms'] for r in e)
assert len(q)==3584 and len(c)==1416 and len({r['session_key'] for r in e})==896
for r in q:
    r['last']=r['first_token_ms']+sum(r['gaps_ms'])
    assert r['last']<r['end_ms']+.02 and len(r['gaps_ms'])==r['output_tokens']-1 and not r['coalesced']
cd=AnalyzeDay251.ix([(r['start_ms'],r['end_ms']) for r in c])
pw=AnalyzeDay251.ix([(r['start_ms'],r['first_token_ms']) for r in q])
dec=AnalyzeDay251.ix([(r['first_token_ms'],r['last']) for r in q])
live=AnalyzeDay251.ix([(r['start_ms'],r['end_ms']) for r in e])
for r in e:by[r['tenant']].append(r)
for tenant,rs in sorted(by.items()):
    prev=None;priorq=None;firsthour=None
    for r in sorted(rs,key=lambda x:x['start_ms']):
        s=r['start_ms'];a=r['at_ms'];z=r['end_ms'];k=r['session_key']
        p=prev['end_ms'] if prev is not None else 0
        assert s>=p-.05 and s>=a-.05
        if not prev or prev['session_key']!=k:
            assert r['op']=='query' and r['turn']==0
            firsthour=AnalyzeDay251.hour(a)
        if r['op']=='commit':
            C.append(dict(session=k,tenant=tenant,turn=r['turn'],start_ms=AnalyzeDay251.fmt(s),hour=firsthour,input_tokens=r['input_tokens'],prefills=r['prefills'],duration_ms=AnalyzeDay251.fmt(z-s),
                    start_delay_ms=AnalyzeDay251.fmt(s-a),decode_at_start=dec(s),other_commits=cd(s)-1,waiting_first=pw(s),published_version=r['published_version']))
        else:
            f=r['first_token_ms']; y=f-s;h=max(p,a);wait=max(0,p-a);launch=s-h
            assert abs(f-a-(wait+launch+y))<1e-5
            kind='ready'
            if wait>0:
                assert prev['session_key']==k and priorq['session_key']==k
                if priorq['start_ms']>a:kind='previous_not_started'
                elif priorq['first_token_ms']>a:kind='previous_first'
                elif priorq['last']>a:kind='previous_streaming'
                elif priorq['end_ms']>a:kind='previous_tail'
                elif prev['op']=='commit':kind='commit_pending'
                else:raise AssertionError
            gaps=r['gaps_ms'];bad=[g>55 for g in gaps];tt=int(y<=120);gg=int(not any(bad))
            t=f
            for j,dt in enumerate(gaps):
                m=cd(t);w=pw(t);b=dec(t)
                assert b>=1 and m>=0 and w>=0
                av=0
                if m==1 and not w:
                    aidx=bisect.bisect_right(ca,t)
                    for n in range(aidx-1,-1,-1):
                        if cp[n]['end_ms']>t:
                            av=cp[n]['input_tokens'];break
                G.append((t,t+dt,dt,tenant,b,m,w,av,live(t),firsthour))
                t+=dt
            Q.append(dict(session=k,tenant=tenant,turn=r['turn'],source=r['dataset_source'],cohort_hour=firsthour,start_hour=AnalyzeDay251.hour(s),
                     plan_ms=AnalyzeDay251.fmt(a),start_ms=AnalyzeDay251.fmt(s),input_tokens=r['input_tokens'],output_tokens=r['output_tokens'],prev_op=prev['op'] if prev and prev['session_key']==k else 'none',
                     plan_state=kind,dependency_ms=AnalyzeDay251.fmt(wait),launch_ms=AnalyzeDay251.fmt(launch),ttft_ms=AnalyzeDay251.fmt(y),release_ttft_ms=AnalyzeDay251.fmt(f-h),
                     plan_ttft_ms=AnalyzeDay251.fmt(f-a),ttft_ok=tt,gap_ok=gg,good=tt*gg,plan_good=int(f-a<=120)*gg,
                     maxgap_ms=AnalyzeDay251.fmt(max(gaps,default=0)),bad_gaps=sum(bad),bad_runs=sum(v and (i==0 or not bad[i-1]) for i,v in enumerate(bad)),
                     longest_bad_run=AnalyzeDay251.count_runs(bad),excess_ms=AnalyzeDay251.fmt(sum(max(0,g-55) for g in gaps)),first_bad_index=bad.index(True)+1 if any(bad) else '',
                     commits_at_start=cd(s),other_waiting_first=pw(s)-1,decode_at_start=dec(s),ops_at_start=live(s)))
            priorq=r
        prev=r
assert sum(x['good'] for x in Q)==121 and len(G)==207624
AnalyzeDay251.save('queries_day',Q);AnalyzeDay251.save('commits_day',C)
AnalyzeDay251.save('queries_day',Q);AnalyzeDay251.save('commits_day',C)
for i in range(1,25):
    part=[r for r in Q if r['cohort_hour']==i]
    cs=[r for r in C if r['hour']==i]
    hours.append(dict(hour=i,sessions=len(set(r['session'] for r in part)),commits=len(cs),commit_p95_ms=AnalyzeDay251.pct([r['duration_ms'] for r in cs],.95),**AnalyzeDay251.summary(i,part)))
assert sum(x['n'] for x in hours)==3584 and sum(x['sessions'] for x in hours)==896
AnalyzeDay251.save('hours',hours)
for tag,fn in [('all',lambda x:'day'),('plan_state',lambda x:x['plan_state']),('query_tokens',lambda x:inp_band(x['input_tokens'])),('output',lambda x:'64' if x['output_tokens']==64 else '<64'),('tenant_group',lambda x:x['tenant'].split('-')[0]),('concurrent_commit',lambda x:min(x['commits_at_start'],3)),('phase',lambda x:'first' if x['turn']==0 else 'followup'),('start_pressure',lambda x:min(8,x['ops_at_start'])),('first_ok',lambda x:x['ttft_ok'])]:S+=AnalyzeDay251.group_table(tag,fn)
AnalyzeDay251.save('query_groups',S)
for n in ('1-128','129-512','513-1024','1025-2048','2049+'):
    cs=[r for r in C if AnalyzeDay251.inp_band(r['input_tokens'])==n]
    gg=[r[2] for r in G if r[7]>0 and AnalyzeDay251.inp_band(r[7])==n]
    cl.append(dict(tokens=n,commits=len(cs),p50_ms=AnalyzeDay251.pct([x['duration_ms'] for x in cs],.5),p95_ms=AnalyzeDay251.pct([x['duration_ms'] for x in cs],.95),p99_ms=AnalyzeDay251.pct([x['duration_ms'] for x in cs]),exposed_intervals=len(gg),gap_over55_pct=AnalyzeDay251.rate(sum(g>55 for g in gg),len(gg)),p99_gap_ms=AnalyzeDay251.pct(gg)))
AnalyzeDay251.save('commit_length',cl)
M=defaultdict(list);G.sort();ts=[r[0] for r in G]
for i,(a,b,g,tenant,width,m,w,av,ops,hour1) in enumerate(G):
    aligned=any(x[3]!=tenant and abs(x[1]-b)<=1 and (x[2]>55)==(g>55) for x in G[bisect.bisect_left(ts,a-1):bisect.bisect_right(ts,a+1)])
    for key in [('sync',min(width,6),int(g>55)),('both',min(width,6),f'{int(m>0)}C{int(w>0)}P'),('mix',min(width,6),f'{min(m,3)}C{min(w,3)}P'),('count',min(width,6),min(m+w,4)),('all',0,int(g>55))]:
        M[key].append((g,aligned))
for (a,b,c1),xs in sorted(M.items()):
    g=[x[0] for x in xs];n=len(xs)
    tab.append(dict(group=a,width=b,context=c1,n=n,over55=sum(y>55 for y in g),over55_pct=AnalyzeDay251.rate(sum(y>55 for y in g),n),median=AnalyzeDay251.pct(g,.5),p99=AnalyzeDay251.pct(g),aligned=sum(z[1] for z in xs),aligned_pct=AnalyzeDay251.rate(sum(z[1] for z in xs),n)))
AnalyzeDay251.save('gap_strata',tab)
AnalyzeDay251.save('slowest_plan',T)
print('HOURS',[(r['hour'],r['good'],round(r['pct'],1),r['n']) for r in hours])
print('LENGTH',cl)
print('TOTAL',sum(x['dependency_ms'] for x in Q),sum(x['plan_ttft_ms'] for x in Q),sum(x['dependency_ms'] for x in T),sum(x['plan_ttft_ms'] for x in T))
print('clock',[(k,AnalyzeDay251.pct([x[k] for x in Q],.5),AnalyzeDay251.pct([x[k] for x in Q],.95),AnalyzeDay251.pct([x[k] for x in Q]),sum(x[k]>1000 for x in Q)) for k in ['ttft_ms','plan_ttft_ms','release_ttft_ms']])
for name,z in [('gap_only',[x for x in Q if x['gap_ok']==0 and x['ttft_ok']]),('miss',[x for x in Q if not x['gap_ok']])]:
    print(name,len(z),[(k,median(x[k] for x in z),AnalyzeDay251.pct([x[k] for x in z],.95)) for k in ['bad_gaps','longest_bad_run','first_bad_index','excess_ms','bad_runs']],[(v,sum(x['bad_gaps']<=v for x in z)) for v in [1,2,5,10]])
print('strata',[(r['width'],r['context'],r['n'],r['over55_pct']) for r in tab if r['group']=='mix' and r['context'] in ['0C0P','1C0P','0C1P','1C1P','2C0P','0C2P'] and r['width'] in (2,3,4)])
print('SYNC',[(r['width'],r['context'],r['aligned_pct']) for r in tab if r['group'] in ('sync','all')])
import json,csv,math
from collections import defaultdict,Counter
from statistics import median,mean
from pathlib import Path
import sys
for r in ev:by[r['session_key']].append(r)
cdf=AnalyzeDay251.ix([(r['start_ms'],r['end_ms']) for r in ev if r['op']=='commit'])
pwf=AnalyzeDay251.ix([(r['start_ms'],r['first_token_ms']) for r in ev if r['op']=='query'])
df=AnalyzeDay251.ix([(r['first_token_ms'],r['first_token_ms']+sum(r['gaps_ms'])) for r in ev if r['op']=='query'])
for sid,rs in by.items():
    timeline=[];prev=None
    for x in sorted(rs,key=lambda x:x['start_ms']):
        a=x['at_ms'];s=x['start_ms'];end=x['end_ms']
        if sid==K_EXAMPLE:
            episodes.append(dict(session=sid,op=x['op'],turn=x['turn'],input_tokens=x['input_tokens'],at_ms=round(a,4),start_ms=round(s,4),end_ms=round(end,4),duration_ms=round(end-s,4),lag_ms=round(s-a,4)))
        if x['op']=='commit':
            timeline.append((s,end,'commit_ms'));prev=end;continue
        f=x['first_token_ms'];p=max(a,prev or 0)
        piece={k:0. for k in ['commit_ms','prior_first_ms','stream_ms','tail_ms']}
        for l,h,tag in timeline:piece[tag]+=max(0,min(p,h)-max(a,l))
        residual=p-a-sum(piece.values());assert residual>-.001
        row=dict(session=sid,turn=x['turn'],plan_to_first_ms=f-a,dependency_ms=p-a,**piece,between_ops_ms=residual,launch_ms=s-p,self_first_ms=f-s)
        assert abs(sum(list(row.values())[4:])-(f-a))<.001
        parts.append(row)
        timeline.append((s,f,'prior_first_ms'));t=f
        for gap in x['gaps_ms']:
            m,w,b=cdf(t),pwf(t),df(t)
            slices[b,(int(m>0),int(w>0))].append(int(gap>55))
            t+=gap
        timeline.append((f,t,'stream_ms'));timeline.append((t,end,'tail_ms'));prev=end
AnalyzeDay251.save('example',episodes)
AnalyzeDay251.save('dependency', [{k:round(v,5) if isinstance(v,float) else v for k,v in r.items()} for r in parts])
for group,sel in [('all',K),('top1pct',K[:36]),('over1s',[x for x in K if x['plan_to_first_ms']>1000]),('over10s',[x for x in K if x['plan_to_first_ms']>10000])]:
    total=sum(x['plan_to_first_ms'] for x in sel)
    d=dict(group=group,queries=len(sel),sum_plan_ms=round(total,4))
    for k in list(K[0])[3:]:
        value=sum(r[k] for r in sel);d[k]=round(value,5);d[k[:-3]+'_pct']=round(value/total*100,4)
    rows.append(d)
AnalyzeDay251.save('delay_breakdown',rows);print('DECOMP',rows[:2])
AnalyzeDay251.save('delay_breakdown',rows);print('DECOMP',rows[:2])
n=sum(supported.values());print(supported,n)
for c in ctx:
    rate=sum(mean(slices[b,c])*k for b,k in supported.items())/n
    norm.append(dict(commit_present=c[0],other_waiting_first=c[1],min_width=min(supported),max_width=max(supported),support=n,over55_pct=round(100*rate,5)))
AnalyzeDay251.save('adjusted.csv'.split('.')[0],norm);print('CONTROL',norm)
AnalyzeDay251.save('adjusted.csv'.split('.')[0],norm);print('CONTROL',norm)
for r in qrows:
    for k in 'turn input_tokens output_tokens ttft_ok gap_ok good commits_at_start other_waiting_first decode_at_start ops_at_start'.split():r[k]=int(r[k])
for cls in [('decode_at_start',),('decode_at_start','other_waiting_first'),('decode_at_start','other_waiting_first','input_tokens'),('decode_at_start','other_waiting_first','input_tokens','turn')]:
    d=defaultdict(lambda:[[],[]])
    for r in qrows:
        k=tuple(min(r[f],6) if f=='decode_at_start' else min(r[f],2) if f=='other_waiting_first' else (r[f]>64)+(r[f]>512)+(r[f]>2048) if f=='input_tokens' else int(r[f]>0) for f in cls)
        d[k][int(r['commits_at_start']>0)].append(r)
    sel=[z for z in d.values() if all(len(i)>=5 for i in z)]
    n=sum(sum(map(len,z)) for z in sel)
    print(cls,n,[[round(100*sum(mean(t[v] for t in z[i])*sum(map(len,z)) for z in sel)/n,3) for v in ('ttft_ok','gap_ok','good')] for i in (0,1)])
print('peak',K[0])
print('remaining',[(i,sum(1 for x in qrows if x['ttft_ok'] and int(x['bad_gaps'])<=i)) for i in (0,1,2,5,10,20,63)])
import sys,json,csv,math
from pathlib import Path
from collections import defaultdict,Counter
from statistics import median,mean
for e in ev:groups[e['session_key']].append(e)
for k,rs in groups.items():
 qs=sorted((x for x in rs if x['op']=='query'),key=lambda x:x['turn'])
 co={x['turn']:x for x in rs if x['op']=='commit'}
 for i,(a,b) in enumerate(zip(qs,qs[1:])):
    cc=co.get(i);arrival=b['at_ms']-a['at_ms'];assert arrival==3000 and i==a['turn']
    lag=max(0,a['start_ms']-a['at_ms']);duration=a['end_ms']-a['start_ms']
    cost=cc['end_ms']-a['end_ms'] if cc else 0
    end=(cc or a)['end_ms'];dep=max(0,end-b['at_ms'])
    assert abs(dep-max(0,lag+duration+cost-arrival))<.0001
    excess=sum(max(t-55,0) for t in a['gaps_ms'])
    base=duration+cost
    bucket='own_query' if duration>arrival else ('commit_push' if base>arrival else ('inherited' if dep>0 else 'no_delay'))
    steps.append(dict(session=k,turn=i,with_commit=int(cc is not None),start_lag_ms=lag,query_ms=duration,commit_stage_ms=cost,interval_ms=arrival,
                query_plus_commit_ms=base,next_dependency_ms=dep,category=bucket,excess_over55_ms=excess,query_out=a['output_tokens'],
                would_fit_if_gaps_capped=int(base-excess<=arrival),was_good=int(a['first_token_ms']-a['start_ms']<=120 and max(a['gaps_ms'],default=0)<=55)))
assert len(steps)==2688 and sum(x['next_dependency_ms']>0 for x in steps)==1092
AnalyzeDay251.save('turns',[{k:round(v,5) if isinstance(v,float) else v for k,v in r.items()} for r in steps])
for mode in ('all','no_commit','with_commit'):
 xs=[r for r in steps if mode=='all' or r['with_commit']==int(mode=='with_commit')]
 print(mode,len(xs),Counter(r['category'] for r in xs),'med',median(r['query_plus_commit_ms'] for r in xs),'above3s',sum(r['query_plus_commit_ms']>3000 for r in xs),'64',sum(r['query_out']==64 for r in xs),'gapcap',sum(not r['would_fit_if_gaps_capped'] for r in xs))
for k in ['own_query','commit_push','inherited','no_delay']:
 xs=[r for r in steps if r['category']==k];print(k,len(xs),round(sum(x['next_dependency_ms'] for x in xs),2),sum(x['was_good'] for x in xs))
print('slow prior',sum(r['was_good'] and r['next_dependency_ms']>0 for r in steps))
print('overlap',Counter((x['with_commit'],x['category']) for x in steps))
print('prior contribution',sum(r['query_plus_commit_ms']>3000 and r['would_fit_if_gaps_capped'] for r in steps))
print('prior good counts',sum(x['was_good'] for x in steps))

AnalyzeDay251.cd = cd
AnalyzeDay251.pw = pw
AnalyzeDay251.dec = dec
AnalyzeDay251.live = live
AnalyzeDay251.cdf = cdf
AnalyzeDay251.pwf = pwf
AnalyzeDay251.df = df
