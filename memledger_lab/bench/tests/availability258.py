"""Availability bounds from fixed messages. No modeled GPU outcome."""
from analyze258 import d,read,save
from collections import defaultdict
p=d/'trial'
f=read(p/'poll.fences.json'); c=read(p/'poll.client.json')['records']
batches=defaultdict(list)
for k,x in f.items():
    enq,at,done,extra,spans,out=x['trace']
    _,_,_,w0,w1=out
    a,b,n=c[k]
    batches[(w0,w1)].append(((enq-w0)/1e6,b-a>120000000))
def describe(name,limit):
    eligible=tail=0;wait=0
    for (s,t),members in batches.items():
        elapsed=(t-s)/1e6 if limit is None else max(0,min(limit,max(x for x,_ in members)))
        wait+=elapsed
        for x,late in members:
            eligible+=int(x<=elapsed)
            tail+=int(x<=elapsed and late)
    return dict(policy=name,windows=len(batches),n=len(f),stamped_in_time=eligible,late7_stamped_in_time=tail,
         summed_window_ms=round(wait,3))
rows=[describe('observed_poll',None)]+[describe('target_'+str(z),z) for z in (0.5,1,1.5,2)]
print('counts',len(f),len(batches),max(map(len,batches.values())))
save(p/'availability.csv',rows)
