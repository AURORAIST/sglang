from types import SimpleNamespace as NS
import pytest
from sglang.srt.memory.scheduler.fair_guard import FairGuard
from sglang.srt.memory.scheduler.vdq import VdqScheduler
from sglang.srt.memory.params import Params
from sglang.srt.memory.adapters import batch_action
from sglang.srt.memory.mem.eviction import EvictionCoordinator
from sglang.srt.memory.system import price_queue
from sglang.srt.memory.ledger.cost import RESTORE, WRITEBACK

def make():
    cfg=Params(cost_aware=True,physical_kv=True,multi_version=True)
    ids=lambda r:r.session_id
    owner=lambda s:s[0]
    p=VdqScheduler(cfg,ids,owner,lambda b:batch_action(b,False),commit_of=lambda r:r.commit)
    p.attach(FairGuard(cfg,ids,owner))
    p.set_clock(1.)
    return p

def req(name):
    return NS(rid=name,session_id=name,commit=False,origin_input_ids=[1],output_ids=[],priority=None)

def test_single_book_and_token_events():
    p=make()
    a,b=req("A"),req("B")
    b.commit=True
    g=p.guard
    g.arrival={"A":0.,"B":0.}
    batch=NS(reqs=[a,b],forward_mode=NS(is_extend=lambda:True))
    g.observe_outputs(batch,p)
    assert not g.first_token
    a.output_ids.append(1)
    b.output_ids.append(2)
    g.observe_outputs(batch,p)
    p.on_batch(batch,.02)
    assert g.ledger is p.ledger and g.ledger.value=={"A":.01,"B":.01}
    assert g.first_token=={"A"} and g.ttft_violations==1
    p.set_clock(1.2)
    g.observe_outputs(batch,p)
    assert g.gap_violations==0
    a.output_ids.append(2)
    g.observe_outputs(batch,p)
    assert g.gap_violations==1
    g.on_abort(a)
    assert not g.output_counts

def test_service_only_on_native_accept():
    p=make()
    a,b=req("A"),req("B")
    p.ledger.charge("A",1.,1.)
    p.guard.behind["A"]=1.
    assert p.admit(a,[],[a,b])
    assert "A" in p.guard.behind
    p.record_start(a)
    assert "A" not in p.guard.behind
    p.quotes["A"]=dict(blocked=True,seconds=0.)
    p.arrival["A"]=0.
    assert not p.admit(a,[],[a,b])

def test_resources():
    p=make()
    p.settle_resources(1,{"A":1},4,{})
    p.settle_resources(2,{"B":1},4,{"B":.005})
    assert p.ledger.value=={"A":.25,"B":.005}
    p.settle_resources(2,{},4,{})
    assert p.ledger.value=={"A":.25,"B":.005}

def test_selected_prefix_cost():
    p=make()
    a,b,c=map(req,"ABC")
    p.last_token["A"]=1.
    p.actions.predict=lambda k: .020
    assert not p.protect_decode([a],[],b)
    assert p.protect_decode([a],[b],c)
    assert not p.deferrals

@pytest.mark.parametrize("version,eligible,write,blocked",[(3,True,False,False),(2,True,True,False),(3,False,False,True)])
def test_replica_quote(version,eligible,write,blocked):
    p=make()
    r=req("A")
    m=NS(sessions=NS(instances={"A":"x"}),state=lambda s:"dram_resident",
         replicas={"B":("h",version)},gpu=NS(has_published_capacity=lambda:False))
    m.eviction=EvictionCoordinator(m,None)
    m.eviction._candidates=lambda *args:(False,[("B","y",3)] if eligible else [])
    m.eviction._move_estimator=lambda s:None
    s=NS(vdq=p,waiting_queue=[r],memory=NS(runtime=NS(worker_sessions=NS(residency=m))))
    q=price_queue(s)["A"]
    assert q["blocked"]==blocked and q["write"]==write
    assert q["seconds"]==pytest.approx(p.transfers.predict(RESTORE)+write*p.transfers.predict(WRITEBACK))

def test_weight_and_order():
    p=make()
    a,b=map(req,"AB")
    p.params.tenant_weights.update(A=.5,B=2.)
    p.ledger.charge("A",.04,1.)
    assert not p.admit(a,[],[a,b])
    p.guard.behind["A"]=1.
    q=[b,a]
    p.order(q)
    assert q[0] is a


def test_no_shared_victim_and_no_blocked_floor():
    p=make()
    a,b=req("A"),req("B")
    p.quotes={r.rid:dict(victim="C",seconds=.003,blocked=False) for r in [a,b]}
    assert not p.admit(a,[b],[a,b])
    p.quotes["B"]["blocked"]=True
    p.ledger.charge("A",.07,1.)
    assert p.admit(a,[],[a,b])

def test_single_cost_plan_and_recheck_next_round():
    p=make()
    a,b=req("A"),req("B")
    p.arrival={"A":.90,"B":1.}
    p.predict_cost_s=lambda r: .06 if r is a else .03
    queue=[a,b]
    p.order(queue, plan_admission=True)
    assert queue[0] is b and not p.admit(a,[],queue)
    p.set_clock(1.03)
    p.order(queue, plan_admission=True)
    assert queue[0] is a and p.admit(a,[],queue)
