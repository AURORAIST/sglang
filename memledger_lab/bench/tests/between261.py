"""Distinct host execution boundaries crossed by the same client interval."""
from analyze261 import Analyze261
Axis = Analyze261.Axis
EXT = Analyze261.EXT
ROOT = Analyze261.ROOT
bisect_right = Analyze261.bisect_right
collections = Analyze261.collections
fetch = Analyze261.fetch
json = Analyze261.json
key = Analyze261.key
label = Analyze261.label
main = Analyze261.main
math = Analyze261.math
median = Analyze261.median
one = Analyze261.one
out = Analyze261.out
p = Analyze261.p
q = Analyze261.q
query_metrics = Analyze261.query_metrics
rd = Analyze261.rd
role = Analyze261.role
save = Analyze261.save
stages = Analyze261.stages
sys = Analyze261.sys
timelines = Analyze261.timelines
from collections import Counter,defaultdict
class Between261:
    Analyze261 = Analyze261
    Axis = Axis
    EXT = EXT
    ROOT = ROOT
    bisect_right = bisect_right
    collections = collections
    fetch = fetch
    json = json
    key = key
    label = label
    main = main
    math = math
    median = median
    one = one
    out = out
    p = p
    q = q
    query_metrics = query_metrics
    rd = rd
    role = role
    save = save
    stages = stages
    sys = sys
    timelines = timelines
    Counter = Counter
    defaultdict = defaultdict

    @staticmethod
    def scan(base,label,dest):
        file=base/(label+'.batch.json')
        rows=Between261.fetch(base/label); data=Between261.rd(file if file.exists() else base/'batch.json'); c=Between261.rd(base/(label+'.client.json'))
        axis,batches=Between261.timelines(data)
        groups=Between261.Counter();exposed=Between261.defaultdict(Between261.Counter);rq=Between261.defaultdict(set);firsts={}
        for r,t in c['times'].items():
            for i,(a,b) in enumerate(zip(t,t[1:])):
                ms=(b-a)/1e6
                if ms<=55:continue
                _,ext,k,j=Between261.one(axis,a,b)
                rr=sorted(idx for idx,sz in ext.items() if sz>55e6)
                if not rr:continue
                rq[r].add(k)
                firsts.setdefault(r,k)
                if i+2==len(t) or ms<=120:continue
                if len(rr)==1:
                    groups[(batches[rr[0]]['op'],'single',0)]+=1
                    continue
                for x,y in zip(rr,rr[1:]):
                    between=batches[x+1:y]
                    n=sum(z['op']=='decode' for z in between)
                    groups[(batches[x]['op'],batches[y]['op'],n)]+=1
                    exposed[x,y]['gaps']+=1
                    exposed[x,y]['ms']+=ms
                    exposed[x,y]['decode']=n
        detail=[]
        for (x,y),v in exposed.items():
            detail.append(dict(first=x,second=y,left=batches[x]['op'],right=batches[y]['op'],decode=v['decode'],exposures=v['gaps'],sum_ms=v['ms']))
        if detail:Between261.save(dest/'double.csv',detail)
        if groups:Between261.save(dest/'paths.csv',[dict(left=k[0],right=k[1],decode=k[2],n=v) for k,v in groups.items()])
        combos=Between261.Counter('+'.join(sorted(k)) for k in rq.values())
        Between261.save(dest/'repeated.csv',[dict(categories=k,queries=v) for k,v in combos.items()])
        print('paths',groups,'pairs',len(detail),'exposed',sum(z['exposures'] for z in detail),'max',max((z['exposures'] for z in detail),default=0))
        print('sets',combos)
        print('single-source counts',Between261.Counter(k for k in firsts.values()))

if __name__=='__main__':Between261.scan(p,label,out)
