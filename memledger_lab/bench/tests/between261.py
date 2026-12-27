"""Distinct host execution boundaries crossed by the same client interval."""
from analyze261 import *
from collections import Counter,defaultdict
def scan(base,label,dest):
    file=base/(label+'.batch.json')
    rows=fetch(base/label); data=rd(file if file.exists() else base/'batch.json'); c=rd(base/(label+'.client.json'))
    axis,batches=timelines(data)
    groups=Counter();exposed=defaultdict(Counter);rq=defaultdict(set);firsts={}
    for r,t in c['times'].items():
        for i,(a,b) in enumerate(zip(t,t[1:])):
            ms=(b-a)/1e6
            if ms<=55:continue
            _,ext,k,j=one(axis,a,b)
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
    if detail:save(dest/'double.csv',detail)
    if groups:save(dest/'paths.csv',[dict(left=k[0],right=k[1],decode=k[2],n=v) for k,v in groups.items()])
    combos=Counter('+'.join(sorted(k)) for k in rq.values())
    save(dest/'repeated.csv',[dict(categories=k,queries=v) for k,v in combos.items()])
    print('paths',groups,'pairs',len(detail),'exposed',sum(z['exposures'] for z in detail),'max',max((z['exposures'] for z in detail),default=0))
    print('sets',combos)
    print('single-source counts',Counter(k for k in firsts.values()))
if __name__=='__main__':scan(p,label,out)
