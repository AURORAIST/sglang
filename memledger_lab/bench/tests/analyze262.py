"""No counterfactual timing. Pair by fixed planned request, validate admission and actual dispatch."""
from collections import defaultdict,Counter
from statistics import mean,median
from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO
import json,csv
from evidence252 import ROOT
from joined257 import fetch,compare
from analyze260 import save,stages,cohort,by,q,rd,rate,joint
from analyze261 import main as examine, role,EXT,timelines,one
from between261 import scan
from analyze258 import query_metrics
from route257 import key
d=ROOT/'memledger_lab/results/cadence262/trial'
dest=ROOT/'docs/research/262-decode-boundary'
names=('guard1_target','guard2_target')
def table(p):
    with p.open() as f:return list(csv.DictReader(f))
def main():
    dest.mkdir(parents=True,exist_ok=True)
    arms={};clocks={};results=[];bounds=[];counts=[];size=[];groups=[]
    for arm,sub in zip(names,['reference','interleave']):
        if not (d/(arm+'.warnings')).exists():continue
        f=dest/sub
        with redirect_stdout(StringIO()):
            examine(d,arm,f);scan(d,arm,f)
        rows=arms[arm]=fetch(d/arm)
        clocks[arm]=stages(d,arm,rows,True)
        z=rd(d/(arm+'.batch.json'))
        axis,br=timelines(z)
        choices=z['choices']
        pairs=defaultdict(list)
        for idx,why,n,w,chunk,selected in choices:
            if selected:
                assert arm==names[1] and not chunk and why=='opportunity' and n and w
                assert br[idx]['op']=='decode'
                assert idx>0 and br[idx-1]['op'] in EXT
            if idx<len(br):pairs[idx].append((why,n,w,chunk,selected))
        count=Counter();over=Counter()
        for i,x in enumerate(br):
            if not i or x['op'] not in EXT or br[i-1]['op'] not in EXT:continue
            why=pairs[i][0][0] if i in pairs else 'no_active_at_previous'
            count[why]+=1
        longpairs=table(f/'double.csv') if (f/'double.csv').exists() else []
        for r in longpairs:
            i=int(r['second'])
            first=pairs.get(i,[('no_active_at_previous',0,0,False,False)])[0]
            why,n,w,chunk,selected=first
            over[why]+=int(r['exposures'])
            bounds.append(dict(arm=sub,idx=i,previous=r['left'],current=r['right'],decode_between=int(r['decode']),
                               waiting=w,survivors=n,continuation=chunk,choice=why,streams=int(r['exposures']),
                               prior_tokens=br[int(r['first'])]['tokens'],now_tokens=br[i]['tokens']))
        for reason in set(count)|set(over)|set(z['counters']):
            counts.append(dict(arm=sub,reason=reason,events=z['counters'].get(reason,0),consecutive_ext=count[reason],exposed_gaps=over[reason]))
        for op in ('commit','query','mixed'):
            for l,h in [(1,32),(33,64),(65,128),(129,256),(257,512),(513,10**8)]:
                v=[x['total_ms'] for x in br if x['op']==op and x['tokens'] and l<=x['tokens']<=h]
                if v:size.append(dict(arm=sub,op=op,lo=l,hi=h,n=len(v),min_ms=min(v),p50_ms=median(v),p95_ms=q(v,.95),over55=sum(t>55 for t in v)))
        qr=by(rows);cq=[x for x in rows if x['op']=='commit'];mid=[t for x in qr.values() for t in x['gaps_ms'][:-1]]
        stats=query_metrics(rows,sub)
        wall=max(x['end_ms'] for x in rows)/1000
        results.append(dict(**stats,wall_s=wall,goodput120=stats['joint120']/wall,goodput500=stats['joint500']/wall,
                 commit_p99=q([x['duration_ms'] for x in cq]),planned_first_p99=q([x['planned_ttft_ms'] for x in qr.values()]),
                 release_p99=q([x['release'] for x in clocks[arm]]),opportunities=z['counters'].get('opportunity',0),
                 yielded=z['counters'].get('yield',0),yielded_decode=z['counters'].get('after_yield_DECODE',0),
                 consecutive=sum(count.values()),two_ext_long=sum(over.values()),n_mid=len(mid),mid55=sum(t>55 for t in mid),
                 mid120=sum(t>120 for t in mid),mid200=sum(t>200 for t in mid),mid_p99=q(mid),
                 mid120_queries=sum(max(x['gaps_ms'][:-1],default=0)>120 for x in qr.values()),
                 miss_lengths=sum(x['op'] in EXT and not x['tokens'] for x in br),out_tok=sum(x['output_tokens'] for x in qr.values())))
        print(sub,results[-1],count,over)
    assert results
    for k,v in [('metrics',results),('boundaries',bounds),('decisions',sorted(counts,key=lambda x:(x['arm'],x['reason']))),('sizes',size)]:
        if v:save(dest/(k+'.csv'),v)
    if len(arms)<2:return
    a,b=names
    save(dest/'content.csv',[compare(arms[a],arms[b],'reference/interleave')])
    co,tr=cohort(arms,names,clocks)
    save(dest/'paired.csv',co);save(dest/'transitions.csv',tr)
    x=by(arms[a]);y=by(arms[b])
    for scope,cols in [('all',[]),('same_input_length',['prompt_sha256','output_tokens']),('exact',['prompt_sha256','output_sha256'])]:
        ids=[k for k in x if all(x[k][col]==y[k][col] for col in cols)]
        pair=lambda r:max(r['gaps_ms'][:-1],default=0)
        rr=[(pair(x[k]),pair(y[k])) for k in ids]
        bytenant=defaultdict(list)
        for k in ids:bytenant[x[k]['tenant']].append(y[k]['duration_ms']/x[k]['duration_ms'])
        ratios=[mean(v) for v in bytenant.values()]
        groups.append(dict(scope=scope,n=len(ids),mid120_before=sum(u>120 for u,v in rr),mid120_after=sum(v>120 for u,v in rr),
              recovered=sum(u>120>=v for u,v in rr),new=sum(u<=120<v for u,v in rr),
              mid_p99_a=q([u for u,v in rr]),mid_p99_b=q([v for u,v in rr]),represented=len(ratios),
              faster=sum(v<1 for v in ratios),slower=sum(v>1 for v in ratios),worst=max(ratios),
              duration_delta_ms=sum(y[k]['duration_ms']-x[k]['duration_ms'] for k in ids)))
    save(dest/'matched.csv',groups)
    for k in ('content','paired','matched','transitions','decisions'):
        print((dest/(k+'.csv')).read_text().strip())
if __name__=='__main__':main()
