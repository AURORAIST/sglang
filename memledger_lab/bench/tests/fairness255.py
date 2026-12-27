"""CPU-only, no raw identifiers leave the server. All times in ms."""
from collections import Counter,defaultdict
from math import isfinite,ceil
from statistics import mean,median
from dataclasses import dataclass
def p95(x):
    return sorted(x)[ceil(.95*len(x))-1]
def distribution(values):
    x=sorted(values)
    if not x or any(not isfinite(v) or v<0 for v in x):raise ValueError('bad input')
    n=len(x);total=sum(x)
    if not total:return (None,None)
    return total**2/(n*sum(v*v for v in x)),sum((2*i-n-1)*v for i,v in enumerate(x,1))/(n*total)
def summarize(jobs,p,c,d,quote):
    """Isolated-work proxies for the SAME replay, not measured isolated GPU runs.
    Session-chain delay and post-issue delay have different origins.
    """
    delays=defaultdict(list);chain=defaultdict(list)
    demand=Counter();service=Counter(); commits=[]
    for j in jobs.values():
        if j.query:
            work=p+(len(j.output_ids)-1)*d
            delays[j.tenant].append((j.end-j.start)/work)
            chain[j.tenant].append((j.end-j.at)/work)
        else:
            work=sum(quote(c,min(j.unit,j.size-i)) for i in range(0,j.size,j.unit))
            commits.append((j.end-j.start)/work)
        demand[j.tenant]+=work
        service[j.tenant]+=j.served_ms
    assert set(demand)==set(service)==set(delays)
    tenant_mean={k:mean(v) for k,v in delays.items()}
    x=list(tenant_mean.values())
    inv=[1/v for v in x]
    jain,gini=distribution(inv)
    total=sum(service.values()); need=sum(demand.values())
    residual=.5*sum(abs(service[k]/total-demand[k]/need) for k in demand)
    return dict(mean_slow=mean(x),p95_tenant=p95(x),worst=max(x),
       worst_tail=max(p95(v) for v in delays.values()),plan_worst=max(mean(v) for v in chain.values()),
       jain=jain,gini=gini,share_tv=residual,commit_slow95=p95(commits)),tenant_mean
