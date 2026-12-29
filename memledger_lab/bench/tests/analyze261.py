"""Intersect full client token intervals with non-overlapping scheduler spans (TP1 only)."""
import json,collections,math,sys
from statistics import median
from bisect import bisect_right
from evidence252 import Evidence252
ROOT = Evidence252.ROOT
from analyze260 import Analyze260
rd = Analyze260.rd
save = Analyze260.save
q = Analyze260.q
stages = Analyze260.stages
from joined257 import Joined257
fetch = Joined257.fetch
from analyze258 import Analyze258
query_metrics = Analyze258.query_metrics
from route257 import Route257
key = Route257.key
p=ROOT/'memledger_lab/results/stream261/trial'
out=ROOT/'docs/research/261-stream-batches'
label='guard1_target'
EXT={'query','commit','mixed','other_ext'}
class Analyze261:
    Analyze258 = Analyze258
    Analyze260 = Analyze260
    Evidence252 = Evidence252
    Joined257 = Joined257
    Route257 = Route257
    EXT = EXT
    ROOT = ROOT
    bisect_right = bisect_right
    collections = collections
    fetch = fetch
    json = json
    key = key
    label = label
    math = math
    median = median
    out = out
    p = p
    q = q
    query_metrics = query_metrics
    rd = rd
    save = save
    stages = stages
    sys = sys

    @staticmethod
    def role(mode,labels):
        if 'EXTEND' in mode or 'MIXED' in mode:
            k=set(labels)
            return {frozenset('Q'):'query',frozenset('C'):'commit',frozenset('QC'):'mixed'}.get(frozenset(k),'other_ext')
        if mode=='DECODE':return 'decode'
        return 'other'

    class Axis:
        def __init__(self,spans):
            self.spans=sorted(spans)
            self.ends=[b for a,b,k,i in self.spans]
            assert all(a<=b for a,b,k,i in self.spans)
            assert all(x[1]<=y[0] for x,y in zip(self.spans,self.spans[1:]))
        def cut(self,a,b):
            z=Analyze261.bisect_right(self.ends,a)
            while z<len(self.spans):
                u,v,k,i=self.spans[z]
                if u>=b:break
                x,y=max(a,u),min(b,v)
                if y>x:yield x,y,k,i
                z+=1

    @staticmethod
    def timelines(d):
        assert not d['overflow']
        spans=[];batches=[]
        for i,(sa,sb,a,b,c,e,m,n,l,t) in enumerate(d['batches']):
            assert sa<=sb<=a<=b<=c<=e
            k=Analyze261.role(m,l)
            spans.extend([(sa,sb,'select',i),(a,e,k,i)])
            batches.append(dict(idx=i,op=k,mode=m,n=n,query=l.count('Q'),commit=l.count('C'),other=len(l)-l.count('Q')-l.count('C'),
                tokens=t if t else None,select_ms=(sb-sa)/1e6,run_ms=(b-a)/1e6,result_ms=(e-c)/1e6,total_ms=(e-a)/1e6,
                crossings=0,first_loss=0,viable_loss=0))
        for a,b,n in d['controls']:spans.append((a,b,'input',-1))
        return Analyze261.Axis(spans),batches

    @staticmethod
    def one(axis,a,b):
        assert a<b
        v=Analyze261.collections.Counter();ext=Analyze261.collections.Counter()
        cross='outside';cid=-1
        for u,w,k,i in axis.cut(a,b):
            v[k]+=w-u
            if k in Analyze261.EXT:ext[i]+=w-u
            if u<=a+55_000_000<w:cross=k;cid=i
        v['outside']+=b-a-sum(v.values())
        assert v['outside']>=0 and sum(v.values())==b-a
        return v,ext,cross,cid

    @staticmethod
    def main(p=p,label=label,out=out):
        file=p/(label+'.batch.json')
        rows=Analyze261.fetch(p/label);z=Analyze261.rd(file if file.exists() else p/'batch.json');client=Analyze261.rd(p/(label+'.client.json'))
        assert int((p/(label+'.warnings')).read_text())==0
        assert len(Analyze261.stages(p,label,rows,True))==164
        axis,batches=Analyze261.timelines(z)
        out.mkdir(parents=True,exist_ok=True)
        lanes=Analyze261.collections.defaultdict(list)
        for r in rows:
            if r['op']=='query':lanes[Analyze261.key(r['session'])].append(r)
        assert set(lanes)==set(client['lanes'])
        segments=[];evidence=[];errors=[];candidate=Analyze261.collections.Counter()
        for sess,rs in lanes.items():
            for rid,r in zip(client['lanes'][sess],sorted(rs,key=lambda x:x['start_ms']),strict=True):
                steps=client['times'][rid]
                assert len(steps)==r['output_tokens']==len(r['gaps_ms'])+1
                assert steps[-2:]==client['records'][rid][:2]
                firstok=r['first_token_ms']-r['start_ms']<=120
                failed=False
                for i,(a,b,g) in enumerate(zip(steps[:-1],steps[1:],r['gaps_ms'],strict=True)):
                    err=abs(g-(b-a)/1e6)
                    errors.append(err)
                    if (g>55)!=((b-a)>55_000_000):candidate['cut_mismatch']+=1
                    v,ext,k,j=Analyze261.one(axis,a,b)
                    terminal=i==len(steps)-2
                    bad=g>55
                    first=bad and not failed
                    if first:failed=True
                    hard=sum(o>55_000_000 for o in ext.values())
                    if bad and j>=0 and k!='select':
                        batches[j]['crossings']+=1
                        batches[j]['first_loss']+=int(first)
                        batches[j]['viable_loss']+=int(first and firstok)
                    tags=sorted(set(batches[h]['op'] for h in ext if ext[h]>=1_000_000))
                    overlap=sum(ext.values())
                    part=dict(lane=Analyze261.key(r['session_key']+'#'+str(r['turn']))[:12],idx=i+1,terminal=int(terminal),firstok=int(firstok),
                        first=int(first),bad=int(bad),gap_ms=g,timing_delta=err,cross=k,op='+'.join(tags) or 'none',
                        ext_count=sum(value>=1_000_000 for value in ext.values()),over55=hard,ext_ms=overlap/1e6,
                        max_ext_ms=max(ext.values(),default=0)/1e6,dominant=batches[max(ext,key=ext.get)]['op'] if ext else 'none',
                        **{h+'_ms':v[h]/1e6 for h in ('query','commit','mixed','other_ext','decode','select','input','outside','other')})
                    segments.append(part)
                    if bad:evidence.append(part)
        assert len(segments)==sum(r['output_tokens']-1 for r in rows if r['op']=='query')
        assert max(errors)<2
        assert len([x for x in segments if x['first']])==sum(max(x['gaps_ms'])>55 for x in rows if x['op']=='query')
        sums=[];detail=[];dist=[]
        for name,part in [('all',segments),('gt55',evidence),('mid55',[x for x in evidence if not x['terminal']]),
                ('last55',[x for x in evidence if x['terminal']]),('first_loss',[x for x in evidence if x['first']]),
                ('first_loss_ttft_ok',[x for x in evidence if x['first'] and x['firstok']]),
                ('mid120',[x for x in evidence if x['gap_ms']>120 and not x['terminal']]),
                ('mid200',[x for x in evidence if x['gap_ms']>200 and not x['terminal']])]:
            if not part:continue
            a=dict(scope=name,n=len(part),queries=len({x['lane'] for x in part}),
                at_least_one=sum(x['ext_count']>=1 for x in part),at_least_two=sum(x['ext_count']>=2 for x in part),
                one_ext_over55=sum(x['over55']>=1 for x in part),two_ext_over55=sum(x['over55']>=2 for x in part),
                cross_ext=sum(x['cross'] in Analyze261.EXT for x in part),p50_gap=Analyze261.median(x['gap_ms'] for x in part),max_gap=max(x['gap_ms'] for x in part))
            for k in ('gap','ext','query','commit','mixed','other_ext','decode','select','input','outside','other'):
                a[k+'_sum_ms']=sum(x[k+'_ms'] for x in part)
            sums.append(a)
            for field in ('op','cross','dominant'):
                for token,cnt in Analyze261.collections.Counter(x[field] for x in part).most_common():
                    detail.append(dict(scope=name,basis=field,kind=token,n=cnt))
        for op in sorted({v['op'] for v in batches}):
            xs=[x for x in batches if x['op']==op]
            v=[x['total_ms'] for x in xs]
            dist.append(dict(op=op,n=len(v),over55=sum(t>55 for t in v),med=Analyze261.median(v),p95=Analyze261.q(v,.95),p99=Analyze261.q(v),max=max(v),
              run_med=Analyze261.median(x['run_ms'] for x in xs),result_med=Analyze261.median(x['result_ms'] for x in xs),ms=sum(v),
              with_viable_loss=sum(x['viable_loss']>0 for x in xs),viable_count=sum(x['viable_loss'] for x in xs),
              max_viable_at_once=max(x['viable_loss'] for x in xs)))
        checks=dict(**Analyze261.query_metrics(rows,label),batches=len(batches),controls=len(z['controls']),gaps=len(segments),
                    max_error_ms=max(errors),mismatch55=candidate['cut_mismatch'],overflow=z['overflow'],warnings=0)
        for nm,table in [('stats',sums),('modes',detail),('batches',dist),('metrics',[checks]),('long_gaps',evidence),
                ('extends',[v for v in batches if v['op'] in Analyze261.EXT])]:
            if table:Analyze261.save(out/(nm+'.csv'),table)
        print(checks)
        for x in dist:print(x)
        for x in sums[2:6]:print(x)

if __name__=='__main__':Analyze261.main()
