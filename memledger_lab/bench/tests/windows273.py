"""Recover serial TP1 producers, validate official outcomes and test a frozen CPU risk model.
No future client/graph/active-set information is an input to prediction.
"""
from collections import Counter, defaultdict
import csv, gzip, io, json, os, tempfile, sys
from real273 import Real273
OUT = Real273.OUT
LAB = Real273.LAB
rd = Real273.rd
save = Real273.save
policy = Real273.policy
require = Real273.require
check_contract = Real273.check_contract
sha = Real273.sha
halves = Real273.halves
ttft = Real273.ttft
quant = Real273.quant
index = Real273.index
records = Real273.records
checked_events = Real273.checked_events
from ledger265 import Ledger265
loc = Ledger265.loc
key = Ledger265.key
ident = Ledger265.ident
group = Ledger265.group
timelines = Ledger265.timelines
one = Ledger265.one
fetch = Ledger265.fetch
MODES = Ledger265.MODES
by = Ledger265.by
from fair265 import Fair265
ARMS = Fair265.ARMS
tab = Fair265.tab
from constraints268 import Constraints268
quadrant = Constraints268.quadrant
bucket = Constraints268.bucket

PLAN='cf341e61b242d0db3d21309594b926db3fa1c80378bb9b3a813434c737651f05'
CORPUS='7a71a20541c237a28ced42c1b738e7be45bfa8f95a77f28c3e149602a009412f'
CACHE=LAB/'results/window273'
M=1_000_000
G=55*M

class Windows273:
    Constraints268 = Constraints268
    Fair265 = Fair265
    Ledger265 = Ledger265
    Real273 = Real273
    ARMS = ARMS
    CACHE = CACHE
    CORPUS = CORPUS
    Counter = Counter
    G = G
    LAB = LAB
    M = M
    MODES = MODES
    OUT = OUT
    PLAN = PLAN
    bucket = bucket
    by = by
    check_contract = check_contract
    checked_events = checked_events
    csv = csv
    defaultdict = defaultdict
    fetch = fetch
    group = group
    gzip = gzip
    halves = halves
    ident = ident
    index = index
    io = io
    json = json
    key = key
    loc = loc
    one = one
    os = os
    policy = policy
    quadrant = quadrant
    quant = quant
    rd = rd
    records = records
    require = require
    save = save
    sha = sha
    sys = sys
    tab = tab
    tempfile = tempfile
    timelines = timelines
    ttft = ttft

    @staticmethod
    def shape(b):
        # Available at dispatch. No post-hoc graph gear, realized batch duration or future output.
        tok=b[9]
        return ''.join(sorted(b[8]))+':'+next((str(x) for x in (8,16,32,64,96,127,128,192,256,512) if tok<=x),'long')


    @staticmethod
    def collect(batches,delivery,lookup=shape):
        obs=Windows273.defaultdict(list)
        for i,b in enumerate(batches):
            if b[6]=='EXTEND':
                obs['extend',lookup(b)].append(b[5]-b[2])
                if i+1<len(batches):
                    obs['dispatch',0].append(batches[i+1][2]-b[5])
            else:obs['decode',b[7]].append(b[4]-b[2])
        obs['delivery',0].extend(delivery)
        Windows273.require(all(min(v)>=0 for v in obs.values()),'clock reversed')
        return obs



    @staticmethod
    def fit(batches,delivery):
        return {k:(len(v),Windows273.quant(v,.95)) for k,v in Windows273.collect(batches,delivery).items()}


    @staticmethod
    def predict(model,age,kind,width,min_samples=5):
        # Width is live before this chosen EXTEND + newly starting Q, not next observed decode.
        # Each prediction is for one proposed EXTEND immediately followed by one DECODE.
        keys=[('extend',kind),('dispatch',0),('decode',width),('delivery',0)]
        samples=[model.get(k,(0,None)) for k in keys]
        if min(x[0] for x in samples)<min_samples:return None,None
        costs=[x[1] for x in samples]
        return costs[0],age+sum(costs)


    @staticmethod
    def stats(rows):
        z={}
        for name in ('extend_only','window','rolling'):
            a=Windows273.Counter()
            for r in rows:
                y=r['official_ms']>55
                if r[name] is None:a['unknown']+=1;a['unknown_late']+=y;continue
                a[('t' if (r[name]>Windows273.G)==y else 'f')+('p' if r[name]>Windows273.G else 'n')]+=1
            z[name]={k:a[k] for k in ('tp','tn','fp','fn','unknown','unknown_late')}
            Windows273.require(sum(z[name].values())-a['unknown_late']==len(rows),'confusion totals')
        return dict(n=len(rows),late=sum(r['official_ms']>55 for r in rows),**z)


    @staticmethod
    def reconstruct(m,arm,model,writer,section='268',lookup=shape,calibration=None):
        d,o=Windows273.loc(section)
        z,c,f,ret=[Windows273.rd(d/(m+'.'+n+'.json')) for n in ('batch','client','fences','retire')]
        Windows273.check_contract(Windows273.rd(d/m/'run.json'),Windows273.PLAN,Windows273.CORPUS)
        route=Windows273.policy(d/m,1)
        original=Windows273.fetch(d/m)
        Windows273.require(original==Windows273.checked_events(d/m,Windows273.index(Windows273.records(d/m/'plan.jsonl'))) and len({u['tenant'] for u in original})==40,'plan event match')
        q=Windows273.by(original);p={v['i']:v for v in z['profile']};batches=z['batches']
        axis,br=Windows273.timelines(z)
        Windows273.require(len(p)==len(z['profile'])==sum(x[6]=='EXTEND' for x in batches),'profile coverage')
        lanes={k:iter(v) for k,v in c['lanes'].items()};tim={};active={};seen=set();delivery=[]
        for l,rs in Windows273.group(q.values(),lambda r:key(r['session'])).items():
            for r,h in zip(sorted(rs,key=lambda r:r['start_ms']),c['lanes'][l],strict=True):tim[h]=r
        Windows273.require(len(tim)==len(q)==164 and set(tim)==set(c['times'])==set(f)==set(ret),'query identities')
        events=Windows273.Counter();rows=[];counts=Windows273.defaultdict(Windows273.Counter);first_bad=set();reasons=Windows273.defaultdict(set)
        corr=[];prior_width={};alarms=Windows273.defaultdict(list);batch_decisions=[]
        for j,b in enumerate(batches):
            if b[6]=='EXTEND':
                Windows273.require(p[j]['roles']==b[8] and b[7]==len(b[8]) and b[9]>0,'dispatch shape')
                prior_width[j]=len(active)+b[8].count('Q')
                risks=[]
                for h,(n,i) in active.items():
                    if model is not None:
                        v=Windows273.predict(model,b[2]-batches[i][4],lookup(b),prior_width[j])[1]
                        risks.append(v)
                        alarms[h].append(v)
                    s=c['times'][h][n-1]
                    events['extend_streams']+=1
                    events['unseen_select']+=int(s>b[0]);events['unseen_dispatch']+=int(s>b[2])
                if risks:
                    batch_decisions.append(dict(arm=arm,idx=j,shape=lookup(b),streams=len(active),
                                        risk=sum(x is not None and x>Windows273.G for x in risks),unknown=risks.count(None)))
                for r,l in zip(p[j]['roles'],p[j]['lanes'],strict=True):
                    Windows273.require(r in ('Q','C'),'role')
                    if r=='Q':
                        h=next(lanes[l]);ts=c['times'][h];u=tim[h]
                        Windows273.require(h not in seen and len(ts)==u['output_tokens']==len(u['gaps_ms'])+1 and not u['coalesced']
                                and ts[-2:]==c['records'][h][:2] and ts[0]>=b[4] and len(ts)>1,'token start or cardinality')
                        seen.add(h);active[h]=(1,j);delivery.append(ts[0]-b[4])
                continue
            Windows273.require(b[6]=='DECODE' and len(active)==b[7]>0,'non-serial decode width')
            events['decode_batches']+=1
            for h,(n,i) in list(active.items()):
                ts=c['times'][h];s,t=ts[n-1:n+1];u=tim[h];g=u['gaps_ms'][n-1];a=batches[i];uid=Windows273.ident(u)
                middle=batches[i+1:j];last=n+1==len(ts)
                Windows273.require(s>=a[4] and t>=b[4] and t>s and all(x[6]=='EXTEND' for x in middle),'producer chain')
                run=sum(x[3]-x[2] for x in middle);result=sum(x[5]-x[3] for x in middle)
                sched=b[2]-a[5]-run-result;prev=a[5]-a[4];decode=b[4]-b[2]
                plus=t-b[4];minus=s-a[4];delivery.append(plus)
                Windows273.require(sched>=0 and prev+run+result+sched+decode+plus-minus==t-s,'service partition')
                diff=g-(t-s)/Windows273.M;corr.append(abs(diff));events['clock_cut_diff']+=int((g>55)!=(t-s>Windows273.G))
                v,ext,_,_=Windows273.one(axis,s,t);ids=[k for k,w in ext.items() if w>=Windows273.M]
                Windows273.require(min(v.values())>=0 and sum(v.values())==t-s,'client partition')
                if len(ids)==1:
                    k=ids[0];role=br[k]['op']+('_graph' if p[k]['gear'] else '_eager')
                    cause=Windows273.bucket(role,dict(p[k],tokens=batches[k][9]))
                else:role=cause='several' if ids else 'no_extend'
                agg=counts[role,int(last)];agg['n']+=1;agg['over55']+=g>55;agg['over120']+=g>120
                if g>55:
                    reasons[uid].add(cause)
                    if h not in first_bad:
                        agg['lost']+=Windows273.ttft(u)<=120;first_bad.add(h)
                kind=None;age=None;width=None;ex=None;pred=None
                if middle:
                    x=middle[0];kind=lookup(x);age=x[2]-a[4]
                    # The prior batch's active streams are determined at the first action, not from b.
                    width=prior_width[i+1]
                    Windows273.require(age>=0 and width>0,'decision anchor')
                    if model is not None:ex,pred=Windows273.predict(model,age,kind,width)
                scores=alarms.pop(h,[])
                if model is not None:Windows273.require(len(scores)==len(middle) and (not scores or scores[0]==pred),'sequential assessment')
                peak=max((x for x in scores if x is not None),default=None)
                # Report any alarm, otherwise do not impute missing estimates as safe.
                rolling=None if None in scores and (peak is None or peak<=Windows273.G) else peak
                row=dict(arm=arm,id=uid,token=n+1,producer_prev=i,producer_next=j,last=int(last),role=role,
                         ext_count=len(middle),prev_result_ns=prev,ext_run_ns=run,ext_return_ns=result,
                         other_dispatch_ns=sched,decode_ns=decode,deliver_next_ns=plus,deliver_prev_ns=minus,
                         client_ns=t-s,clock_delta_ms=diff,official_ms=g,shape=kind,age_ns=age,width=width,
                         extend_only=ex,window=pred,rolling=rolling)
                if writer is not None:
                    if writer.fieldnames is None:writer.fieldnames=list(row);writer.writeheader()
                    writer.writerow(row)
                rows.append(row)
                if last:
                    rec=f[h]['trace'][-1]
                    Windows273.require(a[4]<=rec[0]<=a[5] and b[4]<=rec[1]<=b[5] and rec[2]==len(ts) and ret[h][3],'fence or retirement')
                    del active[h];events['fence_pairs']+=1
                else:active[h]=(n+1,j)
        Windows273.require(not active and set(tim)==seen and all(next(it,None) is None for it in lanes.values()),'residual work')
        raw={(r['role'],int(r['last'])):r for r in Windows273.tab(o,'gap_denominators') if r['arm']==arm}
        Windows273.require(counts.keys()==raw.keys(),'gap categories')
        for k,v in counts.items():
            Windows273.require(all(v[a]==int(raw[k][a]) for a in ('n','over55','over120','lost')),f'denominator {arm} {k} {v}')
        oq={r['id']:r for r in Windows273.tab(o,'constraints_queries') if r['arm']==arm} if section=='268' else None
        actual={};checks=Windows273.Counter()
        for u in tim.values():
            uid=Windows273.ident(u);kind=Windows273.quadrant(Windows273.ttft(u),max(u['gaps_ms']))
            Windows273.require(all(Windows273.halves(u))==(kind=='pass'),'official outcome mismatch')
            if oq is not None:
                base=oq[uid]
                Windows273.require(base['quadrant']==kind and int(base['out'])==u['output_tokens']
                        and base['patterns']=='|'.join(sorted(reasons[uid])),'query mismatch')
            checks[kind]+=1
            actual[uid]=(kind,reasons[uid])
        Windows273.require(len(actual)==164 and (oq is None or len(oq)==164) and len(delivery)==len(rows)+164,'query denominators')
        commit=[r for r in rows if r['role']=='commit_graph']
        summary=dict(arm=arm,**route,**events,queries=len(tim),tokens=len(delivery),gaps=len(rows),quadrants=dict(checks),
                     denominator_groups=len(counts),max_clock_error_ms=max(corr),commit_graph=len(commit),
                     active_ext_batches=len(batch_decisions) if model is not None else None,
                     alarm_batches=sum(t['risk']>0 for t in batch_decisions) if model is not None else None,
                     unknown_batches=sum(t['unknown']>0 for t in batch_decisions) if model is not None else None,
                     commit_graph_over55=sum(r['official_ms']>55 for r in commit),
                     has_intervening=sum(bool(r['ext_count']) for r in rows),multi_ext=sum(r['ext_count']>1 for r in rows))
        if calibration is not None:calibration(batches,delivery)
        return summary,actual,rows,Windows273.fit(batches,delivery) if model is None else model


    @staticmethod
    def run():
        Windows273.require(__debug__,'do not disable native archive assertions')
        Windows273.CACHE.mkdir(parents=True,exist_ok=True);Windows273.OUT.mkdir(parents=True,exist_ok=True)
        arms=[];outcomes=Windows273.defaultdict(list);holdout=[];model=None
        with Windows273.tempfile.NamedTemporaryFile(dir=Windows273.CACHE,delete=False) as stream:
            with Windows273.gzip.GzipFile(filename='',fileobj=stream,mode='wb',compresslevel=3,mtime=0) as gz:
                with Windows273.io.TextIOWrapper(gz,encoding='utf8',newline='') as fp:
                    w=Windows273.csv.DictWriter(fp,fieldnames=None)
                    for m,arm in zip(Windows273.MODES,Windows273.ARMS,strict=True):
                        a,actual,rows,model=Windows273.reconstruct(m,arm,model,w)
                        arms.append(a)
                        if arm!='A1':holdout.extend(r for r in rows if r['ext_count'])
                        for uid,pair in actual.items():outcomes[uid].append(pair)
        Windows273.require(len(outcomes)==164 and all(len(a)==4 for a in outcomes.values()),'paired queries')
        stable=Windows273.Counter()
        for r in outcomes.values():
            kinds=[x[0] for x in r]
            if all(k=='pass' for k in kinds):stable['pass']+=1
            elif all(k=='both' for k in kinds):stable['both']+=1
            elif all(k in ('first_only','both') for k in kinds):stable['other_first']+=1
            elif all(k=='gap_only' and why=={'query_single_long'} for k,why in r):stable['gap_only_long_Q']+=1
            elif all(k in ('gap_only','both') for k in kinds):stable['other_gap']+=1
            else:stable['variable']+=1
        data=dict(arms=arms,stable=dict(stable),all_first_only=sum(all(k=='first_only' for k,_ in r) for r in outcomes.values()),
                  totals={k:sum(a[k] for a in arms) for k in ('queries','tokens','gaps','decode_batches','extend_streams',
                      'unseen_select','unseen_dispatch','denominator_groups','fence_pairs','clock_cut_diff','commit_graph','commit_graph_over55')},
                  risk=dict(calibration='A1',test=['B1','B2','A2'],independent_workload=False,
                            first_extend=Windows273.stats(holdout),common_support=Windows273.stats([r for r in holdout if r['window'] is not None and r['rolling'] is not None]),one_extend=Windows273.stats([r for r in holdout if r['ext_count']==1]),
                            compound=Windows273.stats([r for r in holdout if r['ext_count']>1]),
                            by_arm={a:Windows273.stats([r for r in holdout if r['arm']==a]) for a in Windows273.ARMS[1:]}),
                  hard_bound=False,policy_change=False,raw_table_sha256=Windows273.sha(type(Windows273.CACHE)(stream.name)))
        Windows273.os.replace(stream.name,Windows273.CACHE/'intervals.csv.gz')
        Windows273.save(Windows273.OUT/'window_model.json',data)
        Windows273.save(Windows273.OUT/'window_calibration.csv',[dict(cost=k[0],shape=k[1],n=v[0],p95_ns=v[1]) for k,v in sorted(model.items())])
        return data


if __name__=='__main__':
    r=Windows273.run()
    print(json.dumps({k:v for k,v in r.items() if k!='arms'},indent=2))
