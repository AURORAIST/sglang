"""CPU-only, no raw identifiers leave the server. All times in ms."""
from collections import Counter,defaultdict
from math import isfinite,ceil
from statistics import mean,median
from dataclasses import dataclass
class Fairness255:
    Counter = Counter
    ceil = ceil
    dataclass = dataclass
    defaultdict = defaultdict
    isfinite = isfinite
    mean = mean
    median = median

    @staticmethod
    def p95(x):
        return sorted(x)[Fairness255.ceil(.95*len(x))-1]

    @staticmethod
    def distribution(values):
        x=sorted(values)
        if not x or any(not Fairness255.isfinite(v) or v<0 for v in x):raise ValueError('bad input')
        n=len(x);total=sum(x)
        if not total:return (None,None)
        return total**2/(n*sum(v*v for v in x)),sum((2*i-n-1)*v for i,v in enumerate(x,1))/(n*total)

    @staticmethod
    def summarize(jobs,p,c,d,quote):
        """Isolated-work proxies for the SAME replay, not measured isolated GPU runs.
        Session-chain delay and post-issue delay have different origins.
        """
        delays=Fairness255.defaultdict(list);chain=Fairness255.defaultdict(list)
        demand=Fairness255.Counter();service=Fairness255.Counter(); commits=[]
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
        tenant_mean={k:Fairness255.mean(v) for k,v in delays.items()}
        x=list(tenant_mean.values())
        inv=[1/v for v in x]
        jain,gini=Fairness255.distribution(inv)
        total=sum(service.values()); need=sum(demand.values())
        residual=.5*sum(abs(service[k]/total-demand[k]/need) for k in demand)
        return dict(mean_slow=Fairness255.mean(x),p95_tenant=Fairness255.p95(x),worst=max(x),
           worst_tail=max(Fairness255.p95(v) for v in delays.values()),plan_worst=max(Fairness255.mean(v) for v in chain.values()),
           jain=jain,gini=gini,share_tv=residual,commit_slow95=Fairness255.p95(commits)),tenant_mean

