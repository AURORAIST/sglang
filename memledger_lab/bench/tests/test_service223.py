"""CPU-only tests of the same generator called by SGLang."""
from types import SimpleNamespace as N
from pathlib import Path
import sys
from sglang.srt.memory.scheduler.fair_guard import FairGuard
from sglang.srt.memory.scheduler.vdq import VdqScheduler
from sglang.srt.memory.params import Params


def policy():
    cfg=Params(enabled=True, physical_kv=True, multi_version=True, cost_aware=True, fair_guard=True)
    sid=lambda r:r.sid
    tenant=lambda s:s.split("#")[0]
    p=VdqScheduler(cfg,sid,tenant,lambda b:N(kind="prefill",tokens=10),commit_of=lambda r:r.commit)
    p.set_clock(1.)
    p.attach(FairGuard(cfg,sid,tenant))
    return p

def req(name, n=8, commit=False):
    return N(rid=name,sid=name,origin_input_ids=range(n),output_ids=[],commit=commit)

def run(p, queue, live=(), limit=1, *, reject=(), dispatch=True):
    adder=N(can_run_list=[])
    for r in p.planner.candidates(queue,live,adder):
        if r.rid in reject:
            continue
        adder.can_run_list.append(r)
        if len(adder.can_run_list)>=limit:
            break
    result=adder.can_run_list
    if dispatch:
        p.planner.dispatch(result or live,decode=not result)
    return [x.rid for x in result]

def test_lane_conflict():
    p=policy()
    a,b=req("A#0",200),req("B#0")
    live=[req("B#1"),req("B#2")]
    p.arrival.update({"A#0":.92,"B#0":.99})
    assert run(p,[a,b],live)==["A#0"]
    assert p.planner.counters["lane_blocked"]==1
    assert p.planner.missed=={}

def test_scan_no_charge():
    p=policy()
    q=[req(s) for s in ["A#1","A#2","A#3","B#1"]]
    for r in q:p.on_queued(r)
    p.ledger.charge("A",.2,1.)
    for _ in range(3):run(p,q,dispatch=False)
    assert not p.planner.missed and p.guard.forced==0
    for i in [1,2]:
        assert run(p,q)==["B#1"]
        assert all(p.planner.missed[r.rid]==i for r in q[:3])
    assert run(p,q)==["A#1"]
    assert p.guard.forced==1

def test_natural_rejection_replans():
    p=policy()
    a,b=req("A#0"),req("B#0")
    p.arrival.update({"A#0":.93,"B#0":1.})
    assert run(p,[a,b],reject={"A#0"})==["B#0"]
    assert not p.planner.missed
    assert p.planner.counters["native_reject"]==1

def test_same_victim_and_blocked():
    p=policy()
    q=[req(k) for k in ["A","B","C"]]
    p.quotes={r.rid:dict(victim="D",seconds=.01,blocked=r.rid=="C") for r in q}
    assert len(run(p,q,limit=3))==1
    assert "C" not in p.planner.missed

def test_single_session_commit_fence():
    p=policy()
    a,b=req("A"),req("B",commit=True)
    b.sid=a.sid
    assert run(p,[a,b],limit=2)==["B"]
    assert "A" not in p.planner.missed
    p.on_abort(b)
    assert run(p,[a])==["A"]

def test_decode_avoids_new_stall():
    p=policy()
    a,b=req("A",200),req("B")
    p.last_token["B"]=.970
    p.on_queued(a)
    assert run(p,[a],[b])==[]
    assert p.planner.missed["A"]==1
    p.on_abort(a)
    assert not p.planner.missed

def test_fitted_shape_isolated_and_setup_once():
    p=policy()
    x,y=req("X"),req("Y")
    pair=[x,y]
    p.quotes["X"]=dict(seconds=.01)
    assert abs(p.planner.packed(pair)-.07)<1e-8
    for i in range(3):
        p.planner.observe_extend(N(reqs=pair),.038)
    assert abs(p.planner.packed(pair)-.048)<1e-8
    y.commit=True
    assert abs(p.planner.packed(pair)-.09)<1e-8

def test_prepared_migration():
    p=policy()
    s=N(running_batch=N(reqs=[req("X")]),waiting_queue=[])
    p.last_token["X"]=.960
    v=N(raw=False,_weight=lambda sid:0.)
    m=N(cold={"A":1},replicas={"C":("host",3)})
    choices=[("B","i",3),("C","i",3)]
    def decide():
        x=p.planner.placement(s,m,v,"A","inst",choices)
        return p.planner.apply_placement("A","inst",x)
    assert decide()==(choices[1],True)
    assert decide()==(choices[1],True)
    assert decide()==(choices[1],False)
    s.running_batch.reqs.clear()
    assert decide()==(choices[1],False)

def test_no_partial_progress_or_charge():
    p=policy()
    a,b=req("A"),req("B",commit=True)
    p.on_queued(a)
    for r in (a,b):
        p.planner.observe_output(r,1.)
    assert not p.last_token
    a.output_ids.append(1)
    b.output_ids.append(2)
    p.planner.observe_output(a,1.01)
    p.planner.observe_output(a,1.12)
    p.planner.observe_output(b,1.12)
    assert p.last_token=={"A":1.01}
    p.on_abort(a)
    assert not p.planner.token_counts

def test_no_ghost_service():
    p=policy()
    q=[req("A"),req("B")]
    for r in q:p.on_queued(r)
    run(p,q,dispatch=False)
    p.planner.dispatch([])
    assert p.started==0 and not p.planner.missed
    run(p,q)
    p.planner.dispatch(q)
    assert p.started==1 and sum(p.planner.missed.values())==1

def test_strict_gaps():
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
    from workload import Objective
    good = Objective.good
    r=dict(ok=True,start_ms=1.,first_token_ms=121.,output_tokens=22,gaps_ms=[50]*21)
    assert good(r)
    assert not good(dict(r,gaps_ms=[45]*20+[56]))
    assert not good(dict(r,coalesced=True))
    assert not good(dict(r,output_tokens=23))
    assert not good(dict(r,ok=False))
    assert good(dict(r,output_tokens=1,gaps_ms=[]))


def test_prepared_eviction_atomicity(monkeypatch):
    import pytest
    from sglang.srt.memory.runtime.state import StatePool
    from sglang.srt.memory.runtime.worker_sessions import WorkerSessions
    from sglang.srt.memory.protocol import CapacityError
    from sglang.srt.memory import control
    from dataclasses import replace
    for k,v in dict(MEMT_AUTO_EVICT='1',MEMT_POLICY='vdq',MEMT_SLOT_POLICY='lazy',
                    MEMT_MAX_HOST_STATE_BYTES='128',MEMT_VDQ_RAW='1').items():
        monkeypatch.setenv(k,v)
    pool=StatePool({0:(3,)},max_sessions_per_rank=4,max_inflight_commits_per_rank=1,
                   device='cpu',max_gpu_published_slots=2)
    sessions=WorkerSessions(pool)
    runtime=N(worker_sessions=sessions,kv_sessions=set())
    p=policy()
    p.params=replace(p.params,policy='vdq')
    scheduler=N(vdq=p,ps=N(attn_tp_rank=0),running_batch=N(reqs=[]),waiting_queue=[],
                tp_worker=N(model_runner=N(model=N(memt_runtime=runtime))))
    def call(s,action,**kw):
        return control.execute_control(scheduler,dict(action=action,session=s,**kw))
    for k in ['a','b','c']:call(k,'create')
    call('a','prepare',request_id='memt|a|query|pin')
    call('b','begin',transaction='tx')
    with pytest.raises(CapacityError):
        call('c','make_gpu_room',migration_id='no-room')
    assert not p.planner.counters['migration_selected']
    call('a','fence')
    res=call('c','make_gpu_room',migration_id='a-out')
    assert res=={'evicted':'a'}
    assert call('c','make_gpu_room',migration_id='a-out')==res
    assert p.planner.counters['migration_selected']==1
    assert sessions.residency.state('a')=='dram_resident'
    call('a','restore',migration_id='a-in')
    assert sessions.residency.state('a')=='gpu_resident'
    assert sessions.transactions['b'].id=='tx'
    call('b','abort',transaction='tx')

def test_book_conservation():
    p=policy()
    a,b=req("A"),req("B")
    p.pages.update({2:{"A","B"},4:{"B"}},4,1.,p)
    p.pages.update({},4,1.5,p)
    assert abs(sum(p.pages.seconds.values())-1.)<1e-8
    p.set_clock(1.5)
    p.on_batch(N(reqs=[a,b]),.03)
    assert abs(sum(row['compute'] for row in p.planner.usage.values())-.03)<1e-8
    assert abs(sum(row['kv'] for row in p.planner.usage.values())-2/191)<1e-8

def test_ready_competition():
    p=policy()
    q=[req("A"),req("B")]
    for r in q:p.on_queued(r)
    p.planner.missed['B']=2
    assert run(p,q)==["B"]
    assert not p.planner.missed.get('B')
    p.on_abort(q[0])
    assert not p.planner.missed

def test_aggregate_and_bucket_not_double_counted():
    import sys
    d=Path(__file__).resolve().parents[1]
    sys.path[:0]=[str(d/'python'),str(d)]
    from report import Report
    action_seconds = Report.action_seconds
    slo_metrics = Report.slo_metrics
    def snap(v):
        return {"/memt/vdq":{"observed_seconds":{"d":v,"d1":v,"p0":v}}}
    assert action_seconds(snap(1.),snap(2.))==2.
    result=slo_metrics([dict(op="query",ttft_ms=10,output_tokens=1,ok=True)],1.,120.,55.,planned=2)
    assert result['slo_attainment_rate']==.5 and result['slo_missing_queries']==1

def test_control_time_is_charged_once():
    p=policy()
    a=req("A")
    p.on_queued(a)
    p.planner.prepared_at(a.rid,.97)
    p.planner.published_seconds["B"]+=.006
    sample=p.planner.control_sample([a])
    p.planner.settle_control(sample,1.)
    p.planner.settle_control(p.planner.control_sample([a]),1.)
    assert p.arrival[a.rid]==p.guard.arrival[a.rid]==.97
    assert p.planner.usage["B"]["publish"]==.006
    assert p.ledger.value["B"]==.006

def test_scan_does_not_shift_cost_or_create_version():
    p=policy()
    q=[req("A"),req("B")]
    for r in q:p.on_queued(r)
    p.ledger.charge("A",.07,1.)
    before=p.ledger.value.copy()
    for _ in range(5):run(p,q,dispatch=False)
    assert p.ledger.value==before and p.planner.missed=={}
    assert not p.forecasts and not p.started
