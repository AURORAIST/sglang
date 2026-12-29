"""Paired transitions and concurrent batch exposure without recording token bodies."""
from analyze258 import Analyze258
fetch = Analyze258.fetch
save = Analyze258.save
d = Analyze258.d
modes = Analyze258.modes
read = Analyze258.read
quant = Analyze258.quant
query_metrics = Analyze258.query_metrics
from collections import Counter,defaultdict
from statistics import mean,median
import sys
path=d/(sys.argv[1] if len(sys.argv)>1 else 'trial')
rows={k:fetch(path/k) for k in modes if (path/(k+'.warnings')).is_file()}
common=set.intersection(*(set(z) for z in q.values()))
exact=[i for i in common if len({(z[i]['prompt_sha256'],z[i]['output_sha256']) for z in q.values()})==1]
fixed=[i for i in common if len({(z[i]['prompt_sha256'],z[i]['output_tokens']) for z in q.values()})==1]
out=[]
class Transitions258:
    Analyze258 = Analyze258
    Counter = Counter
    common = common
    d = d
    defaultdict = defaultdict
    exact = exact
    fetch = fetch
    fixed = fixed
    mean = mean
    median = median
    modes = modes
    out = out
    path = path
    quant = quant
    query_metrics = query_metrics
    read = read
    rows = rows
    save = save
    sys = sys

    @staticmethod
    def keyed(z):
        return {(r['session_key'],r['turn']):r for r in z if r['op']=='query'}

    @staticmethod
    def good(x,metric):
        first=x['first_token_ms']-x['start_ms']
        worst=max(x['gaps_ms'])
        if metric=='last120':return x['gaps_ms'][-1]<=120
        if metric=='first120':return first<=120
        if metric=='gap55':return worst<=55
        if metric=='both120':return first<=120 and worst<=55
        if metric=='both500':return first<=500 and worst<=350
        raise AssertionError

    @staticmethod
    def fairness(z,arm):
        sums=Transitions258.defaultdict(float);den=Transitions258.Counter();ttl=Transitions258.Counter()
        for r in z.values():
            u=r['tenant']
            sums[u]+=sum(max(0,g-55) for g in r['gaps_ms'])
            den[u]+=len(r['gaps_ms']);ttl[u]+=1
        normalized=[v/den[u] for u,v in sums.items() if den[u]]
        return dict(arm=arm,tenants=len(den),worst=round(max(normalized),4),median=round(Transitions258.median(normalized),4),
                 mean=round(Transitions258.mean(normalized),4),p90=Transitions258.quant(normalized,.90))

    @staticmethod
    def exposure(label):
        raw=Transitions258.read(Transitions258.path/(label+'.fences.json'))
        obs=[]
        for r in raw.values():
            enq,t,done,finish,spans,out=r['trace']
            if not out:continue
            prev,sent,n,wa,wb=out
            ext=[(s,e) for s,e,kind,bs in spans if 'EXTEND' in kind or 'MIXED' in kind]
            obs.append(dict(q=(t-enq)/1e6,flag=any(s<=enq<e for s,e in ext),
              takes=any(enq<s<t for s,e in ext),fenced_before_recv=enq<=wb,
              arrival=(enq-sent)/1e6,work=(done-t)/1e6,status=(finish-done)/1e6,
              waits=max(0,wb-wa)/1e6))
        return dict(arm=label,n=len(obs),already_computing_extend=sum(x['flag'] for x in obs),
                    later_extend=sum(x['takes'] for x in obs),controlled_arrived_by_poll_end=sum(x['fenced_before_recv'] for x in obs),
                    wait_budget_over_2_5=sum(x['waits']>2.5 for x in obs),
                    msg_behind_extend_gt80=sum(x['flag'] and x['q']>80 for x in obs),
                    arrival_from_prev_sender_p50=Transitions258.quant([x['arrival'] for x in obs],.50),
                    arrival_from_prev_sender_p99=Transitions258.quant([x['arrival'] for x in obs]),
                    local_service_p99=Transitions258.quant([x['work']+x['status'] for x in obs]))

q={k:Transitions258.keyed(z) for k,z in rows.items()}
save(path/'exposure.csv',[Transitions258.exposure(k) for k in q])
save(path/'tenants.csv',[Transitions258.fairness(v,k) for k,v in q.items()])
if len(q)<2:sys.exit()
for a,b in [('base','joined'),('base','poll'),('joined','poll')]:
    if b not in q:continue
    for tag,index in [('all',common),('same_input_and_length',fixed),('same_content',exact)]:
        for name in ('last120','first120','gap55','both120','both500'):
            cnt=Counter((Transitions258.good(q[a][i],name),Transitions258.good(q[b][i],name)) for i in index)
            out.append(dict(pair=a+'-'+b,scope=tag,metric=name,n=len(index),rescued=cnt[False,True],regressed=cnt[True,False],
                        kept_good=cnt[True,True],kept_bad=cnt[False,False]))
save(path/'transitions.csv',out)
Transitions258.q = q
