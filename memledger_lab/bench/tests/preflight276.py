"""Read-only preflight for an isolated experiment. Never submits a benchmark or changes a service."""
import argparse,asyncio,json
from pathlib import Path
from types import SimpleNamespace
from real273 import Real273
ROOT = Real273.ROOT
LAB = Real273.LAB
rd = Real273.rd
save = Real273.save
sha = Real273.sha
require = Real273.require
policy = Real273.policy
classify = Real273.classify
check_contract = Real273.check_contract
checked_events = Real273.checked_events
records = Real273.records
index = Real273.index
from windows273 import Windows273
PLAN = Windows273.PLAN
CORPUS = Windows273.CORPUS
from report import PlannerGate
identity = PlannerGate.identity
participation = PlannerGate.participation
from ledger265 import Ledger265
loc = Ledger265.loc
MODES = Ledger265.MODES
from route273 import Route273
owner = Route273.owner
from workload import Objective
resolve_contract = Objective.resolve_contract
from native274 import Native274
verify_native = Native274.verify_native
from client import Client
Engine = Client.Engine
OUT=ROOT/'docs/research/276-preflight'


class Preflight276:
    Ledger265 = Ledger265
    Native274 = Native274
    Real273 = Real273
    Route273 = Route273
    Windows273 = Windows273
    CORPUS = CORPUS
    Client = Client
    Engine = Engine
    LAB = LAB
    MODES = MODES
    OUT = OUT
    Objective = Objective
    PLAN = PLAN
    Path = Path
    PlannerGate = PlannerGate
    ROOT = ROOT
    SimpleNamespace = SimpleNamespace
    argparse = argparse
    asyncio = asyncio
    check_contract = check_contract
    checked_events = checked_events
    classify = classify
    identity = identity
    index = index
    json = json
    loc = loc
    owner = owner
    participation = participation
    policy = policy
    rd = rd
    records = records
    require = require
    resolve_contract = resolve_contract
    save = save
    sha = sha
    verify_native = verify_native

    @staticmethod
    def protocol(d):
        """Collect disqualifications instead of continuing to time an invalid comparison."""
        cfg=Preflight276.rd(d/'config.json')
        rules={'TP_SIZE':'1','CUDA_VISIBLE_DEVICES':'4','MEMT_FAIR_GUARD':'1','MEMT_VDQ':'1',
               'MEMT_VDQ_OBJECTIVE':'slack_fit','MEMT_VDQ_SLO_PROFILE':'fixed','MEMT_VDQ_TTFT_MS':'120',
               'MEMT_VDQ_GAP_MS':'55','MEMT_PREFILL_TILE':'128',
               'MEMT_PREFILL_GRAPH':'1','MEMT_EXPERIMENT_COMMIT_PREFILL_GRAPH':'1',
               'MEMT_LAB_RECEIPTS_274':'1','MEMT_MAX_INFLIGHT_COMMITS':'2'}
        if cfg.get('MEMT_VDQ_OBJECTIVE')=='tail':
            rules.update(MEMT_VDQ_OBJECTIVE='tail', MEMT_VDQ_SLO_PROFILE='off',
                         MEMT_VDQ_TTFT_MS=None, MEMT_VDQ_GAP_MS=None,
                         MEMT_EXPERIMENT_TERMINAL_HANDOFF='1', MEMT_LAB_280='terminal',
                         MEMT_TENANT_WEIGHTS=None)
        explicit=[k for k,v in rules.items() if cfg.get(k)!=v]
        if cfg.get('CHUNKED_PREFILL_SIZE','-1')!='-1':explicit.append('CHUNKED_PREFILL_SIZE')
        if cfg.get('MEMT_EXPERIMENT_QUERY_CHUNKS','0')!='0':explicit.append('MEMT_EXPERIMENT_QUERY_CHUNKS')
        hs=set(map(int,cfg.get('MEMT_PREFILL_GRAPH_BS','').split()))
        if hs!=set(range(8,129)):explicit.append('MEMT_PREFILL_GRAPH_BS')
        return sorted(explicit)



    @staticmethod
    def archive(d,m,*,require_query=False):
        base=d/m
        bad=Preflight276.protocol(d)
        v=Preflight276.policy(base,1)
        record=Preflight276.rd(base/'run.json')
        summary=dict(mode=m,config_issues=bad,route=v['route'])
        try:
            summary['planner']=Preflight276.participation(Preflight276.rd(base/'before.json'),Preflight276.rd(base/'after.json'),record['slo_contract'])
        except ValueError as e:
            summary['planner_missing']=str(e)
        try:
            z=Preflight276.rd(d/(m+'.batch.json'))
            result=Preflight276.verify_native(z,require_query=require_query)
            Preflight276.check_contract(record,Preflight276.PLAN,Preflight276.CORPUS)
            Preflight276.require(Preflight276.sha(base/'plan.jsonl')==Preflight276.PLAN,'plan or weight drift')
            rows=Preflight276.checked_events(base,Preflight276.index(Preflight276.records(base/'plan.jsonl')))
            p=record['parameters']
            Preflight276.require((p['speedup'],p['output_tokens'],p['retain'],p['max_lanes'])==(50,64,True,0),'benchmark drift')
            Preflight276.require(p.get('require_joint_planner') is True and record.get('planner_evidence')==summary.get('planner')
                    and 'planner' in summary,'missing runner proof')
            client,fences,ret=[Preflight276.rd(d/(m+'.'+ext+'.json')) for ext in ('client','fences','retire')]
            Preflight276.require(set(client['times'])==set(fences)==set(ret)==set(client['records']) and
                    len(fences)==sum(r['op']=='query' for r in rows)==164,'incomplete query fence coverage')
            outputs=result.pop('query_outputs')
            mapping={v.get('native_id'):k for k,v in fences.items()}
            Preflight276.require(len(mapping)==len(fences) and mapping.keys()==outputs.keys(),'query identity join')
            for h,k in mapping.items():
                Preflight276.require(outputs[h]==len(client['times'][k])==fences[k]['trace'][-1][2] and ret[k][3],
                        'native/client cardinality or retirement drift')
            delta=summary['planner']['observed_delta']
            Preflight276.require(result['first_heads']==delta['admitted'] and delta['prefill']==164 and
                    delta['commit']==len(z['tx'])==64,'planner and executor disagree')
            Preflight276.require(all(t['retired'] and t['publish'][0]>=t['enqueue'][1] for t in z['tx'].values()),'publish missing')
            prof=z['profile'];batch=z['batches']
            graph=[t for t in prof if t['roles']=='C' and t['gear']]
            Preflight276.require(graph and all(t['gear']==batch[t['i']][9]==128 for t in graph),'invalid Commit graph')
            Preflight276.require(not require_query or result['query_steps']>0,'treatment not exercised')
            Preflight276.require(require_query or result['query_steps']==0,'control was chunked')
            summary['native']=dict(**result,commit_graph_batches=len(graph),matched_streams=len(mapping))
        except ValueError as e:
            summary['receipts_missing']=str(e)
        summary['eligible_for_review']=not bad and 'planner' in summary and 'native' in summary
        return summary



    @staticmethod
    async def live():
        # Verify both before and after. HTTP GETs use the same transport as pipeline.py.
        initial=Preflight276.owner()
        async with Preflight276.Engine.connect('http://127.0.0.1:31599',10) as engine:
            snap=await engine.snapshot()
        after=Preflight276.owner()
        Preflight276.require(initial==after and snap['/memt/stats']['tp_size']==1,'owner or TP changed')
        v=snap['/memt/vdq']
        Preflight276.require(Preflight276.classify(v)==initial['route'],'inconsistent identity')
        request=Preflight276.SimpleNamespace(slo_profile='fixed',slo_ttft_ms=120.,slo_gap_ms=55.)
        contract=Preflight276.resolve_contract(request,snap)
        try:
            Preflight276.identity(snap,contract);state='contract_only';why='dispatch requires pre/post counters'
        except ValueError as e:state='rejected';why=str(e)
        return dict(route=initial['route'],active_sessions=len(snap['/memt/stats']['sessions']),
                    benchmark_preflight=state,reason=why,workload_requests_sent=0,launch=False)



    @staticmethod
    def run(check_live=False):
        r=[]
        for s,d in [('268',Preflight276.loc('268')[0]),('271',Preflight276.LAB/'results/chunk271e/trial')]:
            for m in Preflight276.MODES:
                row=Preflight276.archive(d,m);Preflight276.require(not row['eligible_for_review'],'historical mixed run accepted')
                r.append(dict(section=s,**row))
        payload=dict(historical_checks=r,approval=False,workload_requests_sent=0)
        if check_live:payload['resident']=Preflight276.asyncio.run(Preflight276.live())
        Preflight276.save(Preflight276.OUT/('preflight_live.json' if check_live else 'preflight_archive.json'),payload)
        return payload



if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--live-read-only',action='store_true')
    a.add_argument('--trial',type=Path,help='Verify a completed trial; never start one.')
    a.add_argument('--query-treatment',action='store_true')
    args=a.parse_args()
    if args.trial:
        require(not args.live_read_only and args.trial.resolve().is_relative_to((LAB/'results').resolve()),'trial root')
        p=args.trial.resolve()
        checks=[Preflight276.archive(p,m,require_query=args.query_treatment) for m in MODES]
        save(OUT/'trial_review.json',dict(checks=checks,release_approved=False))
        n=sum(v['eligible_for_review'] for v in checks)
        print(json.dumps(dict(eligible_for_review=n,approval=False)))
        raise SystemExit(0 if n==len(MODES) else 2)
    require(not args.query_treatment,'--query-treatment requires --trial')
    x=Preflight276.run(args.live_read_only)
    print(json.dumps(dict(historical_rejections=len(x['historical_checks']),live=x.get('resident')),ensure_ascii=False))
