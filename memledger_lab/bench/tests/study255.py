"""Section 255. Paired CPU study, with aggregate-only output."""
import os,math,hashlib,json
from statistics import mean,median
from functools import partial
from evidence252 import Evidence252
ROOT = Evidence252.ROOT
DAY = Evidence252.DAY
load = Evidence252.load
save = Evidence252.save
evidence = Evidence252.evidence
percentile = Evidence252.percentile
CUT = Evidence252.CUT
from replay_stream252 import ReplayStream252
replay = ReplayStream252.replay
guard_factory = ReplayStream252.guard_factory
from calibrate253 import Calibrate253
calibrate = Calibrate253.calibrate
before = Calibrate253.before
from fairness255 import Fairness255
summarize = Fairness255.summarize
from guard255 import Guard255
plan = Guard255.plan
from bisect import bisect_right
import json
from collections import Counter,defaultdict
from statistics import mean,median
OUT=ROOT/'memledger_lab/results/cohort255'
class Study255:
    Calibrate253 = Calibrate253
    Evidence252 = Evidence252
    Fairness255 = Fairness255
    Guard255 = Guard255
    ReplayStream252 = ReplayStream252
    CUT = CUT
    Counter = Counter
    DAY = DAY
    OUT = OUT
    ROOT = ROOT
    before = before
    bisect_right = bisect_right
    calibrate = calibrate
    defaultdict = defaultdict
    evidence = evidence
    guard_factory = guard_factory
    hashlib = hashlib
    json = json
    load = load
    math = math
    mean = mean
    median = median
    os = os
    partial = partial
    percentile = percentile
    plan = plan
    replay = replay
    save = save
    summarize = summarize

    @staticmethod
    def index(pairs):
        a,b=[sorted(x[i] for x in pairs) for i in (0,1)]
        return lambda t:bisect_right(a,t)-bisect_right(b,t)

    @staticmethod
    def actual(rows):
        q=[r for r in rows if r['op']=='query']
        c=[r for r in rows if r['op']=='commit']
        p=Study255.index([(r['start_ms'],r['first_token_ms']) for r in q])
        m=Study255.index([(r['start_ms'],r['end_ms']) for r in c])
        stream=Study255.index([(r['first_token_ms'],r['end_ms']) for r in q])
        def tag(t,own):
            return ('P' if p(t)>own else '')+('C' if m(t) else '') or 'clear'
        a=Study255.Counter();b=Study255.Counter();h=Study255.Counter();area=Study255.Counter();tails=Study255.Counter(); groups=Study255.defaultdict(list)
        overlap=Study255.Counter()
        starts=sorted(x['start_ms'] for x in rows)
        from bisect import bisect_left
        for r in q:
            t=r['first_token_ms'];u=r['start_ms']
            first=t-u<=500;ok=first and max(r['gaps_ms'],default=0)<=350
            groups[r['tenant']].append((t-u,r['end_ms']-u,max(r['gaps_ms'],default=0)))
            a[(first,max(r['gaps_ms'],default=0)<=350)]+=1
            if not first:b[tag(u,1)]+=1
            h[tag(u,1)]+=1
            if first:
                for g in r['gaps_ms']:
                    z=tag(t,0);area[z]+=1
                    if g>350:
                        overlap[z,'new' if bisect_left(starts,t+g)>Study255.bisect_right(starts,t) else 'no_new']+=1
                        tails[z]+=1
                        break
                    t+=g
        print('overlap',overlap)
        assert sum(a.values())==3584 and a[True,True]==3418 and sum(tails.values())==82
        from bisect import bisect_left
        pauses=[]; quiet=[]; only=Study255.Counter()
        for r in q:
            t=r['first_token_ms']; good=t-r['start_ms']<=500
            if not good and max(r['gaps_ms'],default=0)<=350:only[tag(r['start_ms'],1)]+=1
            for g in r['gaps_ms']:
                if g>350:
                    pauses.append((t,t+g,r['tenant']))
                    if good and tag(t,0)=='clear' and bisect_left(starts,t+g)==Study255.bisect_right(starts,t):
                        quiet.append(pauses[-1])
                    good=False
                t+=g
        sync=sum(any(j!=k and min(u,v)-max(t,w)>.9*(u-t) for w,v,j in pauses) for t,u,k in quiet)
        print('shared',len(quiet),sync,Study255.median(u-t for t,u,k in quiet),'only-TTFT',only)
        print('actual',a,'start',b,h,'gap',tails,area)
        print('tenant averages',*[round(Study255.mean(Study255.mean(x[i] for x in g) for g in groups.values()),3) for i in range(3)])


    @staticmethod
    def metered(factory):
        def create():
            g=factory()
            orig=g.on_batch
            def observe(batch,duration_s):
                for j in batch.reqs:
                    j.served_ms=getattr(j,'served_ms',0)+duration_s*1000/len(batch.reqs)
                return orig(batch,duration_s)
            g.on_batch=observe
            return g
        return create


    @staticmethod
    def compare(jobs,base,t,g):
        def ok(j):return j.first-j.start<=t and j.worst<=g
        qs=[j for j in jobs.values() if j.query]
        by=Study255.defaultdict(list)
        for j in qs:by[j.tenant].append(ok(j))
        rates=[Study255.mean(v) for v in by.values()]
        outcomes=Study255.Counter((ok(base[j.rid]),ok(j)) for j in qs)
        assert len(qs)==3584 and len(rates)==40
        return dict(n=sum(ok(j) for j in qs),won=outcomes[False,True],lost=outcomes[True,False],
                    min_rate=min(rates),spread=max(rates)-min(rates),
                    first=sum(j.first-j.start>t for j in qs),gap=sum(j.worst>g for j in qs),
                    late=sum(ok(j) for j in qs if j.at>=Study255.CUT))


    @staticmethod
    def main():
        assert __debug__ and Study255.os.environ.get('CUDA_VISIBLE_DEVICES')==''
        assert Study255.hashlib.sha256((Study255.ROOT/'memledger_lab/bench/tests/replay_stream252.py').read_bytes()).hexdigest()=='f627dd303586e346d3e15e924b95f3695d71eb6052ec8afe44b6c3f415a61f1c'
        Study255.OUT.mkdir(exist_ok=True,parents=True)
        rows,chains=Study255.load()
        Study255.actual(rows)
        obs=Study255.evidence(rows,Study255.OUT)
        costs=Study255.median(x for x,n in obs['query']),Study255.median(x/Study255.math.ceil(n/128) for x,n in obs['commit']),Study255.median(x for x,n in obs['decode'])
        factory=Study255.metered(Study255.guard_factory())
        # snapshot253: archived no-graph clocks in the Section 253 run log.
        # Keep original 128 anchor and frozen reported prices for larger slices.
        def quote(c,n):
            assert 0<n<=512
            return c if n<=128 else 110.8510 if n<=256 else 115.8853
        print('snapshot253',costs,quote(costs[1],256),quote(costs[1],512))
        res=[]
        for tile in (128,512):
            for mode in ('base','first','joint','previous'):
                f=None if mode=='base' else (Study255.partial(Study255.before,pred=quote,mode='old') if mode=='previous' else Study255.partial(Study255.plan,quote=quote,mode=mode))
                jobs,counts=Study255.replay(chains,factory,costs,0,'base',tile=tile,price253=quote,candidate253=f)
                assert len(jobs)==5000
                stats,by=Study255.summarize(jobs,*costs,quote)
                if mode=='base':
                    base=jobs
                    ref=by
                hist=Study255.compare(jobs,base,120,55)
                diag=Study255.compare(jobs,base,500,350)
                if mode in ('base','previous'):
                    assert hist['n']=={(128,'base'):113,(128,'previous'):155,(512,'base'):324,(512,'previous'):461}[tile,mode]
                q=[j for j in jobs.values() if j.query]
                if mode in ('base','previous'):
                    import csv
                    suffix='base' if mode=='base' else 'old'
                    target=Study255.ROOT/'memledger_lab/results/window253'/f'cost_{tile}{suffix}.csv'
                    if target.exists():
                        with target.open(encoding='utf-8-sig') as f:
                            prev={(x['session'],int(x['turn'])):x for x in csv.DictReader(f)}
                        assert len(prev)==len(q)
                        diff=0; maxdiff=0
                        for j in q:
                            row=prev[j.session,j.rid[1]]
                            diff+=int(j.viable()!=bool(int(row['ok'])))
                            maxdiff=max(maxdiff,abs(float(row['ttft'])-(j.first-j.start)),abs(float(row['gap'])-j.worst))
                        print('prior',tile,mode,'changed labels',diff,'max error ms',round(maxdiff,5))
                r=dict(tile=tile,policy=mode,**{'h_'+k:v for k,v in hist.items()},**{'d_'+k:v for k,v in diag.items()},
                    tt99=Study255.percentile([j.first-j.start for j in q]),gap99=Study255.percentile([j.worst for j in q]),
                    commit99=Study255.percentile([j.end-j.start for j in jobs.values() if not j.query]),
                    plan99=Study255.percentile([j.first-j.at for j in q]),
                    **stats,up=sum(by[k]<ref[k]-1e-8 for k in by),down=sum(by[k]>ref[k]+1e-8 for k in by),
                    split=counts['split'],rescue=counts['rescue'],blocked=counts['unavoidable'])
                r={k:round(v,7) if isinstance(v,float) else v for k,v in r.items()}
                if not res:print('columns',*r)
                print('row',*r.values(),flush=True)
                res.append(r)
        Study255.save(Study255.OUT/'paired.csv',res)
        print('verified',len(res),'rows',sum(1 for r in res if r['policy'] in ('base','previous')),'reference arms')

if __name__=='__main__':Study255.main()
