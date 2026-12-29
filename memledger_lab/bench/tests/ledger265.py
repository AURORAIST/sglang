"""Joint latency ledger. Every duration is a clipped interval on the monotonic host clock."""
from collections import Counter,defaultdict
from statistics import median,mean
from pathlib import Path
import json,sys
from analyze260 import Analyze260
stages = Analyze260.stages
save = Analyze260.save
q = Analyze260.q
rd = Analyze260.rd
rate = Analyze260.rate
joint = Analyze260.joint
by = Analyze260.by
from excess257 import Excess257
metrics = Excess257.metrics
from joined257 import Joined257
fetch = Joined257.fetch
compare = Joined257.compare
from analyze258 import Analyze258
query_metrics = Analyze258.query_metrics
from analyze261 import Analyze261
timelines = Analyze261.timelines
EXT = Analyze261.EXT
one = Analyze261.one
from route257 import Route257
key = Route257.key
from evidence252 import Evidence252
ROOT = Evidence252.ROOT
from gates263 import Gates263
gates = Gates263.gates
transitions = Gates263.transitions
from trace263 import Trace263
MODES = Trace263.MODES
sets={'263':('scope263','263-prefill-audit'),'264':('exact264/checked','264-exact-replay'),'265':('repeat265','265-fairness-repeat'),'266':('cover266','266-query-coverage'),'267':('intent267','267-intent-gate'),'268':('wakeup268','268-release-notify')}
class Ledger265:
    Analyze258 = Analyze258
    Analyze260 = Analyze260
    Analyze261 = Analyze261
    Evidence252 = Evidence252
    Excess257 = Excess257
    Gates263 = Gates263
    Joined257 = Joined257
    Route257 = Route257
    Trace263 = Trace263
    Counter = Counter
    EXT = EXT
    MODES = MODES
    Path = Path
    ROOT = ROOT
    by = by
    compare = compare
    defaultdict = defaultdict
    fetch = fetch
    gates = gates
    joint = joint
    json = json
    key = key
    mean = mean
    median = median
    metrics = metrics
    one = one
    q = q
    query_metrics = query_metrics
    rate = rate
    rd = rd
    save = save
    sets = sets
    stages = stages
    sys = sys
    timelines = timelines
    transitions = transitions

    @staticmethod
    def loc(tag):
        a,b=Ledger265.sets[tag]
        return Ledger265.ROOT/'memledger_lab/results'/a/'trial',Ledger265.ROOT/'docs/research'/b

    @staticmethod
    def ident(r):return Ledger265.key(r['session_key']+'#'+str(r['turn']))[:12]

    @staticmethod
    def tt(r):return r['first_token_ms']-r['start_ms']

    @staticmethod
    def behind(r):return r['end_ms']-r['at_ms']

    @staticmethod
    def qlong(r):return max(r['gaps_ms'][:-1],default=0)>120

    @staticmethod
    def group(rows,func):
        g=Ledger265.defaultdict(list)
        for r in rows:g[func(r)].append(r)
        return g

    @staticmethod
    def profile(z,arm,raw,summary):
        axis,b=Ledger265.timelines(z); prof={p['i']:p for p in z['profile']}
        assert len(prof)==sum(r['op'] in Ledger265.EXT for r in b)==len(z['profile'])
        tx=Ledger265.defaultdict(list);lanes=Ledger265.defaultdict(list);data=[]
        for i,p in prof.items():
            r=b[i];u=z['batches'][i];mode=r['op']
            assert r['tokens'] and p['fwd_ns']>0 and p['stream_ms'] is not None
            assert p['admit']==bool(p['gear']) and (not p['gear'] or p['gear']>=r['tokens'])
            assert len(p['roles'])==len(p['lanes'])==len(p['owners'])
            for k,l,t in zip(p['roles'],p['lanes'],p['owners']):
                if k=='C':
                    assert t and z['tx'][t]['lane']==l
                    tx[t].append(i)
                elif k=='Q':
                    assert t is None
                    lanes[l].append(i)
                else:raise AssertionError(k)
            x=dict(arm=arm,idx=i,kind=mode,n=r['n'],tokens=r['tokens'],gear=p['gear'],
                   path='graph' if p['gear'] else 'eager',select=r['select_ms'],wall=r['total_ms'],run=r['run_ms'],
                   forward=p['fwd_ns']/1e6,cpu=p['cpu_ns']/1e6,stream=p['stream_ms'],mem=p['mem_ns']/1e6,layers=p['layers'],
                   outside_mem=(p['fwd_ns']-p['mem_ns'])/1e6,result=r['result_ms'],graph_body=p['graph_ns']/1e6)
            data.append(x);raw.append(x)
        for (k,typ),rr in sorted(Ledger265.group(data,lambda x:(x['kind'],x['path'])).items()):
            for filt,sub in [('all',rr),('1-32',[r for r in rr if r['tokens']<=32]),('single128',[r for r in rr if r['tokens']==128 and r['n']==1])]:
                if not sub:continue
                v=[x['wall'] for x in sub]
                summary.append(dict(arm=arm,kind=k,method=typ,bucket=filt,n=len(sub),padded=sum(r['gear']>r['tokens'] for r in sub),
                     over55=sum(t>55 for t in v),p95=Ledger265.q(v,.95),p99=Ledger265.q(v),total_ms=sum(v),**{m:Ledger265.median(r[m] for r in sub)
                     for m in ['wall','run','forward','cpu','stream','mem','outside_mem','result','layers']}))
        assert tx.keys()==z['tx'].keys()
        return axis,b,tx,lanes

    @staticmethod
    def intersect(a,b,u,v):return max(0,min(b,v)-max(a,u))

    @staticmethod
    def splitrun(z,indices):
        rows=z['batches'];u=rows[indices[0]][2];v=rows[indices[-1]][3]
        work=sum(rows[j][3]-rows[j][2] for j in indices)
        assert u+work<=v and len(set(indices))==len(indices) and indices==sorted(indices)
        return u,v,work

    @staticmethod
    def occupancy(z):
        changes=[]
        for r in z['tx'].values():
            changes.extend([(r['begin'][1],1),(r['publish'][1],-1)])
        prev=0;k=0;duals=[]
        for t,d in sorted(changes):
            if k==2:duals.append((prev,t))
            k+=d;prev=t
            assert 0<=k<=2
        assert k==0
        return duals

    @staticmethod
    def stages_by_owner(d,name,arm,rows,z,c,tx,lanes,axis,b,queries,commits):
        qs=Ledger265.group(Ledger265.by(rows).values(),lambda r:key(r['session']))
        cs=Ledger265.group((r for r in rows if r['op']=='commit'),lambda r:key(r['session']))
        times=c['times'];offsets=[];pairs=[]
        assert qs.keys()==lanes.keys()==c['lanes'].keys()
        for lane,rs in qs.items():
            for rid,r,i in zip(c['lanes'][lane],sorted(rs,key=lambda r:r['start_ms']),lanes[lane],strict=True):
                offsets.append(times[rid][0]/1e6-r['first_token_ms'])
                pairs.append((r,rid,i))
        ref=Ledger265.median(offsets)
        err=max(abs(o-ref) for o in offsets)
        assert err<2,err
        def ns(t):return round((t+ref)*1e6)
        for r,rid,i in pairs:
            u,v=ns(r['start_ms']),times[rid][0];oc=ns(r['query_call_ms']);a,e=z['batches'][i][2:4]
            assert u<=oc<=a<=e<=v and abs((v-u)/1e6-Ledger265.tt(r))<2
            before=Ledger265.Counter()
            for x,y,k,j in axis.cut(oc,a):before[k]+=(y-x)/1e6
            bad=[j for j,t in enumerate(r['gaps_ms']) if t>55]
            cross='none';crossp='none';count=0
            if bad:
                j=bad[0];steps=times[rid]
                _,ex,cross,where=Ledger265.one(axis,steps[j],steps[j+1])
                count=sum(t>=1000000 for t in ex.values())
                if cross in Ledger265.EXT:crossp='graph' if any(p['gear'] and p['i']==where for p in z['profile']) else 'eager'
                if j==len(steps)-2:crossp+=':last'
            queries.append(dict(arm=arm,id=Ledger265.ident(r),tenant=r['tenant'],ttft=Ledger265.tt(r),planned=r['planned_ttft_ms'],finish=r['duration_ms'],
                  maxgap=max(r['gaps_ms']),last=r['gaps_ms'][-1],mid120=Ledger265.qlong(r),strict=Ledger265.rate(r),late55=len(bad),cross=cross,cross_path=crossp,n_ext=count,
                  pre=(oc-u)/1e6,waiting=(a-oc)/1e6,execute=(e-a)/1e6,first_reply=(v-e)/1e6,
                  pre_commit=before['commit']+before['mixed'],pre_query=before['query'],pre_decode=before['decode']))
        server=Ledger265.group(z['tx'].items(),lambda x:x[1]['lane']);assert cs.keys()==server.keys()
        dual=Ledger265.occupancy(z)
        assert z['tx'].keys()==c['tx'].keys()
        for lane,rs in cs.items():
            for r,(t,w) in zip(sorted(rs,key=lambda r:r['start_ms']),sorted(server[lane],key=lambda t:t[1]['begin'][0]),strict=True):
                x=c['tx'][t]; assert x['lane']==lane and w['tokens']==r['input_tokens'] and w['retired']
                u,v=ns(r['start_ms']),ns(r['end_ms'])
                b0,b1=x['begin'];p0,p1=x['publish'];ad,ready=w['begin'];que=w['enqueue'][1]
                aa,bb,work=Ledger265.splitrun(z,tx[t]);st,ret=w['settle'];pub0,pub1=w['publish']
                sequence=[u,b0,ad,ready,b1,p0,que,aa,bb,st,pub0,pub1,ret,p1,v]
                assert sequence==sorted(sequence),[round((x-u)/1e6,3) for x in sequence]
                retry=sum(1 for h,op,_,_,status in c['attempts'] if h==t and op=='begin' and status==429)
                full=sum(Ledger265.intersect(b0,ad,l,h) for l,h in dual)
                assert full<=ad-b0
                others=Ledger265.Counter()
                for l,h,kind,i in axis.cut(que,bb):
                    if i in tx[t]:continue
                    others[kind]+=(h-l)/1e6
                spans=[('to_begin',b0-u),('begin',b1-b0),('segments',p0-b1),('to_queue',que-p0),
                       ('first_wait',aa-que),('own_run',work),('between',bb-aa-work),('after_run',st-bb),
                       ('settle',ret-st),('ack',p1-ret),('post',v-p1)]
                assert sum(value for _,value in spans)==v-u and abs((v-u)/1e6-r['duration_ms'])<.01
                commits.append(dict(arm=arm,id=Ledger265.ident(r),tenant=r['tenant'],tokens=w['tokens'],batches=len(tx[t]),
                   mixed=sum(b[i]['op']=='mixed' for i in tx[t]),duration=r['duration_ms'],planned=Ledger265.behind(r),
                   **{name:value/1e6 for name,value in spans},begin_429=retry,full=full/1e6,alloc=(ready-ad)/1e6,
                   held=(pub1-ready)/1e6,promote=(pub1-pub0)/1e6,foreign_commit=others['commit']+others['mixed'],
                   other_query=others['query'],decode=others['decode']))
        return err

