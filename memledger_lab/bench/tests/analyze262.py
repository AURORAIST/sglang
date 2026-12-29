"""No counterfactual timing. Pair by fixed planned request, validate admission and actual dispatch."""
from collections import defaultdict,Counter
from statistics import mean,median
from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO
import json,csv
from evidence252 import Evidence252
ROOT = Evidence252.ROOT
from joined257 import Joined257
fetch = Joined257.fetch
compare = Joined257.compare
from analyze260 import Analyze260
save = Analyze260.save
stages = Analyze260.stages
cohort = Analyze260.cohort
by = Analyze260.by
q = Analyze260.q
rd = Analyze260.rd
rate = Analyze260.rate
joint = Analyze260.joint
from analyze261 import Analyze261
examine = Analyze261.main
role = Analyze261.role
EXT = Analyze261.EXT
timelines = Analyze261.timelines
one = Analyze261.one
from between261 import Between261
scan = Between261.scan
from analyze258 import Analyze258
query_metrics = Analyze258.query_metrics
from route257 import Route257
key = Route257.key
d=ROOT/'memledger_lab/results/cadence262/trial'
dest=ROOT/'docs/research/262-decode-boundary'
names=('guard1_target','guard2_target')
class Analyze262:
    Analyze258 = Analyze258
    Analyze260 = Analyze260
    Analyze261 = Analyze261
    Between261 = Between261
    Evidence252 = Evidence252
    Joined257 = Joined257
    Route257 = Route257
    Counter = Counter
    EXT = EXT
    Path = Path
    ROOT = ROOT
    StringIO = StringIO
    by = by
    cohort = cohort
    compare = compare
    csv = csv
    d = d
    defaultdict = defaultdict
    dest = dest
    examine = examine
    fetch = fetch
    joint = joint
    json = json
    key = key
    mean = mean
    median = median
    names = names
    one = one
    q = q
    query_metrics = query_metrics
    rate = rate
    rd = rd
    redirect_stdout = redirect_stdout
    role = role
    save = save
    scan = scan
    stages = stages
    timelines = timelines

    @staticmethod
    def table(p):
        with p.open() as f:return list(Analyze262.csv.DictReader(f))

    @staticmethod
    def main():
        Analyze262.dest.mkdir(parents=True,exist_ok=True)
        arms={};clocks={};results=[];bounds=[];counts=[];size=[];groups=[]
        for arm,sub in zip(Analyze262.names,['reference','interleave']):
            if not (Analyze262.d/(arm+'.warnings')).exists():continue
            f=Analyze262.dest/sub
            with Analyze262.redirect_stdout(Analyze262.StringIO()):
                Analyze262.examine(Analyze262.d,arm,f);Analyze262.scan(Analyze262.d,arm,f)
            rows=arms[arm]=Analyze262.fetch(Analyze262.d/arm)
            clocks[arm]=Analyze262.stages(Analyze262.d,arm,rows,True)
            z=Analyze262.rd(Analyze262.d/(arm+'.batch.json'))
            axis,br=Analyze262.timelines(z)
            choices=z['choices']
            pairs=Analyze262.defaultdict(list)
            for idx,why,n,w,chunk,selected in choices:
                if selected:
                    assert arm==Analyze262.names[1] and not chunk and why=='opportunity' and n and w
                    assert br[idx]['op']=='decode'
                    assert idx>0 and br[idx-1]['op'] in Analyze262.EXT
                if idx<len(br):pairs[idx].append((why,n,w,chunk,selected))
            count=Analyze262.Counter();over=Analyze262.Counter()
            for i,x in enumerate(br):
                if not i or x['op'] not in Analyze262.EXT or br[i-1]['op'] not in Analyze262.EXT:continue
                why=pairs[i][0][0] if i in pairs else 'no_active_at_previous'
                count[why]+=1
            longpairs=Analyze262.table(f/'double.csv') if (f/'double.csv').exists() else []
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
                    if v:size.append(dict(arm=sub,op=op,lo=l,hi=h,n=len(v),min_ms=min(v),p50_ms=Analyze262.median(v),p95_ms=Analyze262.q(v,.95),over55=sum(t>55 for t in v)))
            qr=Analyze262.by(rows);cq=[x for x in rows if x['op']=='commit'];mid=[t for x in qr.values() for t in x['gaps_ms'][:-1]]
            stats=Analyze262.query_metrics(rows,sub)
            wall=max(x['end_ms'] for x in rows)/1000
            results.append(dict(**stats,wall_s=wall,goodput120=stats['joint120']/wall,goodput500=stats['joint500']/wall,
                     commit_p99=Analyze262.q([x['duration_ms'] for x in cq]),planned_first_p99=Analyze262.q([x['planned_ttft_ms'] for x in qr.values()]),
                     release_p99=Analyze262.q([x['release'] for x in clocks[arm]]),opportunities=z['counters'].get('opportunity',0),
                     yielded=z['counters'].get('yield',0),yielded_decode=z['counters'].get('after_yield_DECODE',0),
                     consecutive=sum(count.values()),two_ext_long=sum(over.values()),n_mid=len(mid),mid55=sum(t>55 for t in mid),
                     mid120=sum(t>120 for t in mid),mid200=sum(t>200 for t in mid),mid_p99=Analyze262.q(mid),
                     mid120_queries=sum(max(x['gaps_ms'][:-1],default=0)>120 for x in qr.values()),
                     miss_lengths=sum(x['op'] in Analyze262.EXT and not x['tokens'] for x in br),out_tok=sum(x['output_tokens'] for x in qr.values())))
            print(sub,results[-1],count,over)
        assert results
        for k,v in [('metrics',results),('boundaries',bounds),('decisions',sorted(counts,key=lambda x:(x['arm'],x['reason']))),('sizes',size)]:
            if v:Analyze262.save(Analyze262.dest/(k+'.csv'),v)
        if len(arms)<2:return
        a,b=Analyze262.names
        Analyze262.save(Analyze262.dest/'content.csv',[Analyze262.compare(arms[a],arms[b],'reference/interleave')])
        co,tr=Analyze262.cohort(arms,Analyze262.names,clocks)
        Analyze262.save(Analyze262.dest/'paired.csv',co);Analyze262.save(Analyze262.dest/'transitions.csv',tr)
        x=Analyze262.by(arms[a]);y=Analyze262.by(arms[b])
        for scope,cols in [('all',[]),('same_input_length',['prompt_sha256','output_tokens']),('exact',['prompt_sha256','output_sha256'])]:
            ids=[k for k in x if all(x[k][col]==y[k][col] for col in cols)]
            pair=lambda r:max(r['gaps_ms'][:-1],default=0)
            rr=[(pair(x[k]),pair(y[k])) for k in ids]
            bytenant=Analyze262.defaultdict(list)
            for k in ids:bytenant[x[k]['tenant']].append(y[k]['duration_ms']/x[k]['duration_ms'])
            ratios=[Analyze262.mean(v) for v in bytenant.values()]
            groups.append(dict(scope=scope,n=len(ids),mid120_before=sum(u>120 for u,v in rr),mid120_after=sum(v>120 for u,v in rr),
                  recovered=sum(u>120>=v for u,v in rr),new=sum(u<=120<v for u,v in rr),
                  mid_p99_a=Analyze262.q([u for u,v in rr]),mid_p99_b=Analyze262.q([v for u,v in rr]),represented=len(ratios),
                  faster=sum(v<1 for v in ratios),slower=sum(v>1 for v in ratios),worst=max(ratios),
                  duration_delta_ms=sum(y[k]['duration_ms']-x[k]['duration_ms'] for k in ids)))
        Analyze262.save(Analyze262.dest/'matched.csv',groups)
        for k in ('content','paired','matched','transitions','decisions'):
            print((Analyze262.dest/(k+'.csv')).read_text().strip())

if __name__=='__main__':Analyze262.main()
