"""Same arrivals and work; synthetic serial service clock. Never starts a model."""
from collections import Counter, defaultdict, deque
import csv, heapq, importlib.util, itertools, json, math, os, re, sys
from statistics import median
from types import SimpleNamespace
from evidence252 import Evidence252
DAY = Evidence252.DAY
ROOT = Evidence252.ROOT
CUT = Evidence252.CUT
TTFT = Evidence252.TTFT
GAP = Evidence252.GAP
save = Evidence252.save
load = Evidence252.load
evidence = Evidence252.evidence
percentile = Evidence252.percentile
from stream_window252 import StreamWindow252
Offer = StreamWindow252.Offer
choose = StreamWindow252.choose
from finish252 import Finish252
Progress = Finish252.Progress
finish = Finish252.finish
from functools import partial
from pressure252 import Pressure252
pressure = Pressure252.pressure

# Import the repo's pure modules without initializing the inference runtime.
class ReplayStream252:
    Evidence252 = Evidence252
    Finish252 = Finish252
    Pressure252 = Pressure252
    StreamWindow252 = StreamWindow252
    CUT = CUT
    Counter = Counter
    DAY = DAY
    GAP = GAP
    Offer = Offer
    Progress = Progress
    ROOT = ROOT
    SimpleNamespace = SimpleNamespace
    TTFT = TTFT
    choose = choose
    csv = csv
    defaultdict = defaultdict
    deque = deque
    evidence = evidence
    finish = finish
    heapq = heapq
    importlib = importlib
    itertools = itertools
    json = json
    load = load
    math = math
    median = median
    os = os
    partial = partial
    percentile = percentile
    pressure = pressure
    re = re
    save = save
    sys = sys

    @staticmethod
    def load_module(name,rel):
        spec=ReplayStream252.importlib.util.spec_from_file_location(name,ReplayStream252.ROOT/'overlay/python/sglang/srt/memory'/rel)
        m=ReplayStream252.importlib.util.module_from_spec(spec)
        ReplayStream252.sys.modules[name]=m
        spec.loader.exec_module(m)
        return m


    @staticmethod
    def guard_factory():
        assert ReplayStream252.os.environ.get('CUDA_VISIBLE_DEVICES')==''
        ReplayStream252.load_module('sglang.srt.memory.slo','slo.py')
        params=ReplayStream252.load_module('sglang.srt.memory.params','params.py').Params()
        ReplayStream252.load_module('sglang.srt.memory.memkv.ledger','memkv/ledger.py')
        guard=ReplayStream252.load_module('guard252','scheduler/fair_guard.py').FairGuard
        assert ReplayStream252.json.loads((ReplayStream252.DAY/'run.json').read_text())['parameters']['output_tokens']==64
        assert (params.ttft_ms,params.gap_ms,params.window_ms,params.max_per_tenant,params.max_deferrals)==(120,55,50,2,2)
        assert params.slo_profile=='fixed' and not params.tenant_weights
        return lambda:guard(params,lambda r:r.session,lambda s:s.split('#')[0])


    class Job:
        def __init__(self,r,t):
            self.session=r['session_key']
            self.tenant=r['tenant']
            self.query=r['op']=='query'
            self.rid=(self.session,r['turn'],r['op'])
            self.at=r['at_ms']
            self.start=self.ready=t
            self.size=r['input_tokens']
            self.origin_input_ids=range(self.size)
            self.output_ids=[]
            self.rem=1 if self.query else ReplayStream252.math.ceil(self.size/128)
            self.first=self.last=self.end=None
            self.worst=0.
            self.bad=0

        def finished(self):
            return self.end is not None

        def viable(self):
            return self.first-self.start<=ReplayStream252.TTFT and not self.bad

        def emit(self,t):
            if self.last is None:
                self.first=t
            else:
                self.worst=max(self.worst,t-self.last)
                self.bad+=int(t-self.last>ReplayStream252.GAP)
            self.last=t
            self.output_ids.append(1)


    @staticmethod
    def replay(chains,make_guard,costs,limit,mode,scale=1.,width=4,extra=0.,alternate=True,handoff=0.,dscale=1.,*,candidate253=None,tile=128,price253=None,slice_picker=None):
        g=make_guard()
        assert tile in (128,256,512)
        members=sum(1 if r['op']=='query' else ReplayStream252.math.ceil(r['input_tokens']/tile) for v in chains.values() for r in v)
        it={k:iter(v) for k,v in chains.items()}
        events=[]
        pending=[]
        live=[]
        chunk=None
        done={}
        lengths={}
        counter=ReplayStream252.Counter()
        def schedule(tenant,t):
            r=next(it[tenant],None)
            if r:
                req=ReplayStream252.Job(r,max(t,r['at_ms']))
                if not req.query:
                    req.rem=ReplayStream252.math.ceil(req.size/tile)
                    req.unwritten=req.size
                    req.unit=tile
                ReplayStream252.heapq.heappush(events,(req.start,tenant,req))
                if req.query:
                    lengths[req.rid]=r['output_tokens'] # executor private, not a gate argument
        for k in it:
            schedule(k,0)
        t=0.
        prev_c=False
        p,c,d=costs
        while events or live or pending or chunk:
            if not (live or pending or chunk):
                t=max(t,events[0][0])
            while events and events[0][0]<=t:
                stamp,_,job=ReplayStream252.heapq.heappop(events)
                g.set_clock(stamp*.001)
                g.on_queued(job)
                pending.append(job)
            g.set_clock(t*.001)
            g.order(pending)
            batch=[chunk] if chunk else []
            used=min(chunk.unwritten,chunk.unit) if chunk else 0
            for job in pending:
                if len(batch)>=width or len(batch)+len(live)>=40:
                    break
                if not job.query and any(not j.query for j in batch):
                    continue # one native partial chunk slot
                if slice_picker and not job.query:
                    assert job.unwritten==job.size and chunk is None
                    # Propose on the visible frontier only. Dispatch latches the
                    # limit. A skipped request may be quoted again, never a continuation.
                    selected=slice_picker(t,job,live,pending,p,c,d)
                    if selected is not None:
                        assert selected in (128,256,512)
                        job.unit=selected
                        job.rem=ReplayStream252.math.ceil(job.size/selected)
                tokens=job.size if job.query else min(job.unwritten,job.unit)
                if used+tokens>8192:
                    break
                used+=tokens
                batch.append(job)
            must_d=alternate and live and prev_c
            if candidate253 is not None and batch and not must_d:
                actual_tile=next((j.unit for j in batch if not j.query),tile)
                plan=candidate253(t,live,batch,pending,chunk,p,c,d,actual_tile)
                counter[plan.reason]+=1
                if plan.action=='query':
                    assert chunk is None and any(j.query for j in batch)
                    batch=[j for j in batch if j.query]
                elif plan.action=='decode':
                    assert live and chunk is None
                    must_d=True
                else:
                    assert plan.action=='native'
            elif batch and live and limit and not must_d:
                pred=max(p if j.query else c for j in batch)
                gate=ReplayStream252.finish if mode=='finish' else ReplayStream252.choose
                if mode=='pressure':
                    gate=ReplayStream252.partial(ReplayStream252.pressure,open_commits=sum(not j.query for j in pending)+int(chunk is not None),candidate_slots=2)
                choice=gate(t,[ReplayStream252.Progress(j.last,j.viable(),64-len(j.output_ids)) for j in live],
                              [ReplayStream252.Offer(j.ready,j.start+ReplayStream252.TTFT if j.query else None) for j in batch],
                              pred,d,limit,can_yield=(chunk is None or mode=='tiles'),
                              spread=(mode!='protect'))
                counter[choice.reason]+=1
                must_d=choice.decode
            if must_d:
                batch=[]
            else:
                # An admission veto cannot charge a service or consume fair deferrals.
                queue=list(pending)
                admitted=[]
                for j in batch:
                    if j is chunk or g.admit(j,live+admitted,queue):
                        admitted.append(j)
                        if j is not chunk:
                            pending.remove(j)
                batch=admitted
            if not batch and not live:
                assert pending and not chunk
                counter['retry']+=1
                assert counter['retry']<50000
                continue
            extending=bool(batch)
            if extending:
                dur=(max(p if j.query else (price253(c,min(j.unwritten,j.unit)) if price253 else c) for j in batch)+extra*(len(batch)-1))*scale+handoff
                counter['extend']+=1
                counter['members']+=len(batch)
                prev_c=any(not j.query for j in batch)
            else:
                dur=d*dscale
                prev_c=False
                batch=list(live)
                counter['decode']+=1
            t+=dur
            for j in batch:
                if j.query:
                    j.emit(t)
                    if extending:
                        live.append(j)
                    if len(j.output_ids)==lengths[j.rid]:
                        live.remove(j)
                        j.end=t
                else:
                    assert extending and (chunk is None or j is chunk)
                    if j.unwritten==j.size:
                        counter['limit'+str(j.unit)]+=1
                        j.locked=j.unit
                    assert j.locked==j.unit
                    j.unwritten-=min(j.unwritten,j.unit)
                    j.rem-=1
                    assert j.rem==ReplayStream252.math.ceil(j.unwritten/j.unit)
                    chunk=j if j.rem else None
                    j.ready=t
                    if not j.rem:
                        j.end=t
                if j.finished():
                    assert j.rid not in done
                    done[j.rid]=j
                    schedule(j.tenant,t)
            g.set_clock(t*.001)
            g.on_batch(ReplayStream252.SimpleNamespace(reqs=batch),dur*.001)
            assert len(live)<=40 and len({j.tenant for j in live})==len(live)
        if slice_picker:
            members=sum(1 if j.query else ReplayStream252.math.ceil(j.size/j.locked) for j in done.values())
        assert len(done)==5000 and counter['members']==members and (slice_picker or tile!=128 or members==12538)
        assert sum(counter['limit'+str(u)] for u in (128,256,512))==1416
        assert sum(len(j.output_ids) for j in done.values())==211208
        return done,counter


    @staticmethod
    def report(name,mode,budget,jobs,counts,ref,split):
        eligible=lambda j: split=='all' or (j.at<CUT)==(split=='early')
        q=[j for j in jobs.values() if j.query and eligible(j)]
        c=[j for j in jobs.values() if not j.query and eligible(j)]
        by=ReplayStream252.defaultdict(list)
        for j in q:
            by[j.tenant].append(j.viable())
        ok=sum(j.viable() for j in q)
        won=sum(j.viable() and not ref[j.rid].viable() for j in q)
        lost=sum(not j.viable() and ref[j.rid].viable() for j in q)
        assert ok==sum(ref[j.rid].viable() for j in q)+won-lost
        return dict(scenario=name,mode=mode,budget=budget,split=split,n=len(q),ok=ok,won=won,lost=lost,
                    goodput=round(1000*ok/max(j.end for j in jobs.values()),6) if split=='all' else '',
                    first_ok=sum(j.first-j.start<=ReplayStream252.TTFT for j in q),
                    ttft99=ReplayStream252.percentile([j.first-j.start for j in q]),
                    gap99=ReplayStream252.percentile([j.worst for j in q]),
                    plan99=ReplayStream252.percentile([j.first-j.at for j in q]),
                    plan_1s=sum(j.first-j.at>1000 for j in q),
                    commit99=ReplayStream252.percentile([j.end-j.start for j in c]),
                    worst=round(min(sum(x)/len(x) for x in by.values()),6),
                    zero=sum(not any(x) for x in by.values()),bad_gaps=sum(j.bad for j in q),
                    extend=counts['extend'] if split=='all' else '',protect=counts['protect'] if split=='all' else '',
                    drain=counts['drain'] if split=='all' else '')


    @staticmethod
    def pair(j):
        return dict(ok=int(j.viable()),ttft=round(j.first-j.start,3),gap=round(j.worst,3),
                    plan=round(j.first-j.at,3),bad=j.bad)


    @staticmethod
    def main():
        out=ReplayStream252.ROOT/'memledger_lab/results/stream252'
        out.mkdir(exist_ok=True,parents=True)
        rows,chains=ReplayStream252.load()
        obs=ReplayStream252.evidence(rows,out)
        costs=(ReplayStream252.median(x for x,n in obs['query']),ReplayStream252.median(x/ReplayStream252.math.ceil(n/128) for x,n in obs['commit']),
               ReplayStream252.median(x for x,n in obs['decode']))
        g=ReplayStream252.guard_factory()
        print('clock',costs,flush=True)
        widths=ReplayStream252.Counter(int(ReplayStream252.re.search(r'#new-seq: (\d+)',l)[1]) for l in (ReplayStream252.DAY.parent/'server.log').open()
                       if 'TP0] Prefill batch' in l)
        assert sum(k*v for k,v in widths.items())==12540
        print('widths',widths,flush=True)
        summary=[]
        for name,opts in [('central',{}),('fast',dict(scale=.85)),('slow',dict(scale=1.15)),
                          ('packed_cost',dict(extra=12.)),('width2',dict(width=2))]:
            cases=[('base',0),('joint',240),('finish',120),('finish',240),('finish',480)]
            if name=='central':
                cases.extend([('joint',120),('joint',480),('joint',55),('joint',720),('protect',240),('tiles',240)])
            for mode,budget in cases:
                jobs,counts=ReplayStream252.replay(chains,g,costs,budget,mode,**opts)
                if not budget:
                    ref=jobs
                for split in ('early','late','all'):
                    s=ReplayStream252.report(name,mode,budget,jobs,counts,ref,split)
                    summary.append(s)
                if name=='central':
                    pairs=[dict(session=j.session,turn=j.rid[1],tenant=j.tenant,at=j.at,
                                **{'base_'+k:v for k,v in ReplayStream252.pair(ref[j.rid]).items()},**ReplayStream252.pair(j))
                           for j in jobs.values() if j.query]
                    ReplayStream252.save(out/f'pair_{mode}_{budget}.csv',pairs)
                print(name,mode,budget,*[s[k] for k in ('ok','won','lost','ttft99','gap99','plan99','commit99','zero','extend')],flush=True)
        ReplayStream252.save(out/'summary.csv',summary)


if __name__=='__main__':
    ReplayStream252.main()
