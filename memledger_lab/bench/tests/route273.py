"""Real archive and CPU code-path checks. CPU calls do not emulate server service times."""
from collections import Counter
from pathlib import Path
import json, sys
from types import SimpleNamespace as Record
from real273 import Real273
WILD = Real273.WILD
PLAN = Real273.PLAN
ROOT = Real273.ROOT
LAB = Real273.LAB
OUT = Real273.OUT
TARGET = Real273.TARGET
EXPERIMENTS = Real273.EXPERIMENTS
records = Real273.records
index = Real273.index
rd = Real273.rd
save = Real273.save
sha = Real273.sha
require = Real273.require
check_contract = Real273.check_contract
checked_events = Real273.checked_events
policy = Real273.policy
lag_ledger = Real273.lag_ledger
describe = Real273.describe
from ledger265 import Ledger265
loc = Ledger265.loc
MODES = Ledger265.MODES
from fair265 import Fair265
ARMS = Fair265.ARMS
tab = Fair265.tab
from evidence252 import Evidence252
DAY = Evidence252.DAY
load = Evidence252.load
from windows273 import Windows273
MICRO_PLAN = Windows273.PLAN
MIXED = Windows273.CORPUS
from report import PlannerGate
identity = PlannerGate.identity
participation = PlannerGate.participation
DAY_PLAN='256047168b357434f9afea5ea853b59206d1642db4f4327ac84fe8a06f7b5221'


class Route273:
    Evidence252 = Evidence252
    Fair265 = Fair265
    Ledger265 = Ledger265
    Real273 = Real273
    Windows273 = Windows273
    ARMS = ARMS
    Counter = Counter
    DAY = DAY
    DAY_PLAN = DAY_PLAN
    EXPERIMENTS = EXPERIMENTS
    LAB = LAB
    MICRO_PLAN = MICRO_PLAN
    MIXED = MIXED
    MODES = MODES
    OUT = OUT
    PLAN = PLAN
    Path = Path
    PlannerGate = PlannerGate
    ROOT = ROOT
    Record = Record
    TARGET = TARGET
    WILD = WILD
    check_contract = check_contract
    checked_events = checked_events
    describe = describe
    identity = identity
    index = index
    json = json
    lag_ledger = lag_ledger
    load = load
    loc = loc
    participation = participation
    policy = policy
    rd = rd
    records = records
    require = require
    save = save
    sha = sha
    sys = sys
    tab = tab

    @staticmethod
    def check_day():
        rows,chains=Route273.load()
        raw=Route273.rd(Route273.DAY/'run.json')
        Route273.check_contract(raw,Route273.DAY_PLAN,Route273.MIXED)
        Route273.require(rows==Route273.checked_events(Route273.DAY,Route273.index(Route273.records(Route273.DAY/'plan.jsonl'))),'day records')
        qs=Route273.lag_ledger(rows)
        Route273.require(len(qs)==3584 and len(chains)==40 and raw['parameters']['speedup']==50,'day scope')
        result=dict(**Route273.describe('251_multi40',qs,raw['seconds']),**Route273.policy(Route273.DAY,2),plan=Route273.DAY_PLAN,
                    tp=2,speedup=50,events=len(rows),commits=len(rows)-len(qs),effects_estimated=False)
        Route273.save(Route273.OUT/'mixed_day.json',result)
        return result



    @staticmethod
    def snapshots():
        rows=[]
        target=Route273.EXPERIMENTS/('wildchat-merged-'+Route273.TARGET)/'arrival'
        roots=[('251','day',Route273.DAY,2)]
        for section,d in [('268',Route273.loc('268')[0]),('271',Route273.LAB/'results/chunk271e/trial')]:
            cfg=Route273.rd(d/'config.json')
            Route273.require(cfg.get('TP_SIZE')=='1' and cfg.get('MEMT_FAIR_GUARD')=='1','baseline config')
            expected=('128','-1') if section=='268' else ('64','64')
            Route273.require((cfg.get('MEMT_PREFILL_TILE'),cfg.get('CHUNKED_PREFILL_SIZE','-1'))==expected,'commit/global change')
            for a,m in zip(Route273.ARMS,Route273.MODES,strict=True):
                Route273.check_contract(Route273.rd(d/m/'run.json'),Route273.MICRO_PLAN,Route273.MIXED)
                Route273.require(Route273.sha(d/m/'plan.jsonl')==Route273.MICRO_PLAN,'mixed plan')
                roots.append((section,a,d/m,1))
        for d in sorted(Route273.EXPERIMENTS.glob('wildchat-merged-*/arrival')):
            if Route273.rd(d/'run.json')['complete']:roots.append(('wildchat',d.parent.name,d,2))
        for section,arm,d,tp in roots:
            snap=[Route273.rd(d/f) for f in ('before.json','after.json')]
            co=Route273.rd(d/'run.json')['slo_contract']
            state=Route273.policy(d,tp)
            try:
                delta=Route273.participation(*snap, co)
                reason='verified'
            except ValueError as e:reason=str(e)
            if state['route']=='guard_only':
                Route273.require(state['guard_delta']>0 and reason!='verified','guard misclassification')
            rows.append(dict(section=section,arm=arm,tp=tp,**state,verdict=reason,
                             before_sha=Route273.sha(d/'before.json'),after_sha=Route273.sha(d/'after.json')))
        Route273.require(len(rows)>=34,'missing historical snapshots')
        Route273.save(Route273.OUT/'policy_receipts.csv',rows)
        return dict(archives=len(rows),routes=dict(Route273.Counter(r['route'] for r in rows)),
                    verified=sum(r['verdict']=='verified' for r in rows))



    @staticmethod
    def cpu_path():
        """Replay only the interface on exact recoverable payloads, one observed head per call.
        The adder reports an accepted CPU contract call, never a claim of physical execution.
        """
        from runner import Runner
        digest = Runner.digest
        commit_inputs = Runner.commit_inputs
        from sglang.srt.memory.control import _run_audit
        from sglang.srt.memory.params import Params
        from sglang.srt.memory.scheduler import VdqScheduler,FairGuard
        from sglang.srt.memory.scheduler import service_plan,vdq
        import inspect
        digests={}
        for mod in (service_plan,vdq,Params,FairGuard,_run_audit):
            p=Route273.Path(inspect.getfile(mod)).resolve()
            root=Route273.ROOT.parent/'sglang-0.5.16/python'
            rel=p.relative_to(root)
            Route273.require(Route273.sha(p)==Route273.sha(Route273.ROOT/'overlay/python'/rel),'runtime source drift '+str(rel))
            digests[str(rel)]=Route273.sha(p)
        d=Route273.EXPERIMENTS/('wildchat-merged-'+Route273.TARGET)/'arrival'
        raw=Route273.rd(d/'run.json');co=raw['slo_contract']
        plan=Route273.records(Route273.PLAN/'plan.jsonl')
        archived={(r['session_key'],r['turn'],r['op']):r for r in Route273.checked_events(d,Route273.index(plan))}
        corpus={r['id']:r for r in Route273.records(Route273.WILD/'corpus.jsonl')}
        tenants={r['session']:r['tenant'] for r in archived.values()}
        cfg=Params(enabled=True,objective='slack_fit',slo_profile='fixed',ttft_ms=120.,gap_ms=55.,fair_guard=True)
        sid=lambda r:r.sid
        p=VdqScheduler(cfg,sid,tenants.get,None,commit_of=lambda r:r.commit)
        p.attach(FairGuard(cfg,sid,tenants.get))
        scheduler=Route273.Record(vdq=p,fair_guard=p.guard)
        def snap():
            return {'/memt/vdq':_run_audit(scheduler,{'action':'vdq'})}
        from native274 import Native274
        Observer = Native274.Observer
        trace={'batches':[],'overflow':0}
        observer=Observer(scheduler,lambda: trace)
        base=snap()
        Route273.identity(base,co)
        try:Route273.participation(base,base,co)
        except ValueError:pass
        else:raise ValueError('idle counters accepted')
        data=[];skipped=0
        for s in plan:
            clean=True
            row=corpus[s['source']]
            for e in s['events']:
                r=archived[s['session_key'],e['turn'],e['op']]
                if e['op']=='query':
                    if not clean:
                        skipped+=1
                        continue  # generated text was not archived; no reconstruction of missing inputs
                    prompt=row['turns'][e['turn']]['prompt']
                    expected=r['prompt_sha256'];clean=False
                else:
                    Route273.require(e['op']=='commit','unsupported op')
                    prompt=[x for seg in commit_inputs(row,e) for x in seg]
                    expected=r['payload_sha256'];clean=True
                Route273.require(len(prompt)==r['input_tokens'] and digest(prompt)==expected,'payload mismatch')
                data.append((r,prompt))
        for r,ids in sorted(data,key=lambda t:t[0]['start_ms']):
            req=Route273.Record(rid=(r['session'],r['turn'],r['op']),sid=r['session'],origin_input_ids=ids,
                       output_ids=[],commit=r['op']=='commit',priority=None)
            clock=r['start_ms']/1000
            p.set_clock(clock);p.guard.set_clock(clock)
            p.on_queued(req);p.guard.on_queued(req)
            adder=Route273.Record(can_run_list=[])
            for head in p.planner.candidates([req],[],adder):
                Route273.require(head is req and not adder.can_run_list,'single-head contract')
                adder.can_run_list.append(head)
            Route273.require(adder.can_run_list==[req],'planner skipped lone ready head')
            p.planner.dispatch(adder.can_run_list)
            p.on_abort(req);p.guard.on_abort(req)
        end=snap();info=Route273.participation(base,end,co);delta=info['observed_delta']
        Route273.require(delta['admitted']==len(data)==1515-skipped and delta['commit']==428 and not p.arrival,
                'real input CPU coverage')
        try:Route273.participation(end,base,co)
        except ValueError:pass
        else:raise ValueError('reversed counters accepted')
        searches=trace['window274']['search']
        Route273.require(not trace['overflow'] and not trace['window274']['overflow'] and len(searches)==len(data)
                and all(len(x[5])==1 and x[5][0][0]==x[6] for x in searches),'native planner observation')
        return dict(**info,eligible_head_records=len(searches),sha256=digests,omitted_generated_prefix=skipped,
                    scope='CPU single-head interface, no native admission or timing claim',gpu_executed=False)



    @staticmethod
    def owner():
        from controller262 import Controller262
        verify = Controller262.verify
        get = Controller262.get
        home=Route273.LAB/'results/chunk271e/resident'
        cfg=Route273.rd(home/'config.json')
        Route273.require(cfg['CUDA_VISIBLE_DEVICES']=='4' and cfg['TP_SIZE']=='1' and cfg['MEMT_PORT']=='31599','owner pin')
        pid,rank=(int((home/name).read_text()) for name in ('pid','rank0.ready'))
        verify(home,pid,rank)
        v=get(31599,'vdq')
        verify(home,pid,rank)
        from real273 import Real273
        classify = Real273.classify
        return dict(single_gpu=4,rank=rank,pid=pid,route=classify(v),read_only=True,permission_to_run=False)



    @staticmethod
    def audit():
        data=dict(snapshots=Route273.snapshots(),cpu=Route273.cpu_path(),day=Route273.check_day())
        Route273.save(Route273.OUT/'route.json',data)
        return data



if __name__=='__main__':print(json.dumps(Route273.audit(),indent=2))
