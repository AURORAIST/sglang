"""First-prerequisite selection is a shadow, never a dispatch callback."""
from dataclasses import replace
import pytest
from test_unified_g2 import case, option, select
from test_retirement_c34 import HISTORY, plan_reclaim
from test_prefix_c2 import free, install
from sglang.srt.memory.resource.batch_capacity import Claim
from sglang.srt.memory.scheduler.staged import Target, recommend
from sglang.srt.memory.lifecycle.recovery import recover_inline


def ask(p,b,a,t,**extra):
    return recommend(p.planner,b,[a],targets={a.head.req.rid:t},ranks=(0,),
                     epoch=1,now=.07,**extra)


def intent(e, sid, action):
    return replace(option(e,sid), dependency=action)


def commit(e):
    a = intent(e,"B","begin")
    a.head.req.commit = True
    return replace(a,head=replace(a.head,commit=True),transaction="tx")


def test_reclaim_receipt_and_no_future_credit():
    e,p,b = case()
    s,w,h,k,c = e
    t = Target("A","A1",0,HISTORY)
    held = k.alloc(k.available_size())
    before = free(e)
    a = intent(e,"B","reclaim")
    assert select(p,b,[a]).outcome == "wait"
    d = ask(p,b,a,t)
    assert d.action=="reclaim" and d.selected[0]=="B" and d.target==("A","A1",0)
    assert d.recheck(p.planner,b,[a],targets={"B":t},ranks=(0,),epoch=1,now=.07)
    assert free(e)==before
    prior = replace(a,dependency=None)
    assert ask(p,b,prior,None).action == "wait"
    receipt = recover_inline(s, plan_reclaim(s,"A","A1",HISTORY))
    assert receipt.returned==(1,16,2)
    assert not d.recheck(p.planner,b,[a],targets={"B":t},ranks=(0,),epoch=1,now=.07)
    # No synthetic credit to an older snapshot.
    assert ask(p,b,prior,None).action == "wait"
    assert ask(p,b,option(e,"B"),None).action == "prefill"
    install(e,"A",0)
    assert not d.recheck(p.planner,b,[a],targets={"B":t},ranks=(0,),epoch=1,now=.07)
    k.free(held)


@pytest.mark.parametrize("fault,reason",[
    ("old","reject_instance"),("version","reject_version"),("history","protected"),
    ("lease","lease"),("uncertain","reconcile"),("cancel","cancelled"),
    ("self","reject_victim"),("pending","wait"),("unknown","missing_target"),
    ("service","unknown_service"),("attempt","invalid_identity"),
    ("begin_query","transaction")])
def test_unsafe_reclaim(fault,reason):
    e,p,b=case()
    s,w,h,k,c=e
    a = intent(e,"B","reclaim")
    t = Target("A","A1",0,HISTORY)
    if fault=="old": t=replace(t,instance="A0")
    if fault=="version": t=replace(t,version=1)
    if fault=="history": t=replace(t,history=HISTORY[:-1])
    if fault=="lease": w.prepare("memt|A|query|q")
    if fault=="uncertain": s.memory._uncertain_reclaims={("A","A1"):object()}
    if fault=="cancel": a=replace(a,cancelled=True)
    if fault=="self": t=Target("B","B1",0,HISTORY)
    if fault=="pending": s.memory.invalidation_pending.add("A")
    if fault=="unknown": t=None
    if fault=="service": a=replace(a,service=None)
    if fault=="attempt": a=replace(a,attempt=-1)
    if fault=="begin_query": a,t=intent(e,"B","begin"),Target("B","B1",0)
    before=free(e)
    d=ask(p,b,a,t)
    assert d.action=="wait" and dict(d.reasons)["B"]==reason
    assert free(e)==before


def test_begin_transaction_is_not_submission():
    e,p,b=case()
    s,w,h,k,c=e
    t=Target("B","B1",0)
    a=commit(e)
    before=w.pool.snapshot()
    d=ask(p,b,a,t)
    assert d.action=="begin" and d.transaction=="tx" and w.pool.snapshot()==before
    assert not w.transactions
    w.begin("B","tx")
    assert not d.recheck(p.planner,b,[a],targets={"B":t},ranks=(0,),epoch=1,now=.07)
    assert ask(p,b,replace(a,dependency=None),None).action=="commit"
    w.abort("B","tx")


def test_competing_claim_must_survive():
    e,p,b=case()
    t=Target("B","B1",0)
    a=commit(e)
    ph=a.phases[0]
    busy=Claim(("A","A1","other"),{"candidate":ph.samples[0].free["candidate"]})
    a=replace(a,phases=(replace(ph,live={0:[*ph.live[0],busy]}),))
    d=ask(p,b,a,t)
    assert d.action=="wait" and dict(d.reasons)["B"]=="blocked:candidate"


def test_unsupported_dependencies_and_claims():
    e,p,b=case()
    a=intent(e,"B","ready")
    assert select(p,b,[a]).outcome=="wait"
    assert ask(p,b,a,None).action=="wait"
    ph=a.phases[0]
    c=replace(ph.live[0][0],amounts={})
    a=replace(a,dependency=None,phases=(replace(ph,live={0:[c]}),))
    assert dict(select(p,b,[a]).reasons)["B"]=="missing_demand"


def constrained():
    from test_native_g1 import StatePool, WorkerSessions, ReceiptResidency, LRUPolicy
    from test_prefix_c2 import barrier
    e,p,b=case()
    s,_,h,k,c=e
    gpu=StatePool({0:(4,)},max_sessions_per_rank=2,max_inflight_commits_per_rank=1,
                  max_gpu_published_slots=1,device="cpu")
    w=WorkerSessions(gpu)
    m=ReceiptResidency(w,32,lambda _:LRUPolicy())
    w.residency=m
    for sid in "AB":
        w.create(sid,instance=sid+"1")
    gpu.ensure("A")
    gpu.storage[0][gpu.sessions["A"]].fill_(65)
    e=s,w,h,k,c
    s.memory.runtime.worker_sessions=w
    return e,p,barrier(e)


def test_eviction_requires_current_victim_and_host():
    e,p,b=constrained()
    a=intent(e,"B","evict")
    t=Target("A","A1",0)
    assert dict(ask(p,b,a,t).reasons)["B"]=="reject_victim"
    a=replace(a,head=replace(a.head,victim="A"))
    d=ask(p,b,a,t)
    assert d.action=="evict" and d.witness[0]=="write"
    ph=a.phases[0]
    f=ph.samples[0]
    cap=replace(f,free=dict(f.free,host=0))
    full=replace(a,phases=(replace(ph,samples={0:cap}),))
    assert dict(ask(p,b,full,t).reasons)["B"]=="blocked:host"
    w=e[1]
    w.prepare("memt|A|query|q")
    assert not d.recheck(p.planner,b,[a],targets={"B":t},ranks=(0,),epoch=1,now=.07)


def test_illegal_then_feasible_alternative():
    e,p,b=case()
    a=intent(e,"B","reclaim")
    alt=option(e,"A")
    d=recommend(p.planner,b,[a,alt],targets={"B":Target("A","obsolete",0,HISTORY)},
                ranks=(0,),epoch=1,now=.07)
    assert d.action=="prefill" and d.selected[0]=="A"


@pytest.mark.parametrize("field,value", [("attempt",False),("version",False),
                                           ("attempt",-1),("cancelled",None)])
def test_invalid_evidence(field,value):
    e,p,b=case()
    a=replace(option(e,"B"),**{field:value})
    assert select(p,b,[a]).outcome=="wait"


def test_no_unnecessary_eviction_or_reclaim():
    e,p,b=case()
    a=intent(e,"B","evict")
    a=replace(a,head=replace(a.head,victim="A"))
    assert ask(p,b,a,Target("A","A1",0)).action=="wait"
    r=intent(e,"B","reclaim")
    assert ask(p,b,r,Target("A","A1",0,HISTORY)).action=="wait"


def test_lifecycle_host_move_restore_and_replica():
    e,p,b=constrained()
    s,w,h,k,c=e
    m=w.residency
    t=Target("A","A1",0)
    dest=Target("B","B1",0)
    a=intent(e,"B","evict")
    a=replace(a,head=replace(a.head,victim="A"))
    prior=ask(p,b,a,t)
    assert prior.action=="evict" and prior.witness[0]=="write"
    assert ask(p,b,intent(e,"B","materialize"),dest).action=="wait"
    assert dict(ask(p,b,option(e,"B"),None).reasons)["B"]=="materialize"
    m.migrate(s,"A","evict","down",0,instance="A1")
    assert not prior.recheck(p.planner,b,[a],targets={"B":t},ranks=(0,),epoch=1,now=.07)
    assert ask(p,b,intent(e,"B","materialize"),dest).action=="materialize"
    # Competing placements cannot both consume the same vacancy.
    r=intent(e,"A","restore")
    up=ask(p,b,r,t)
    assert up.action=="restore" and up.witness[0]=="host"
    assert dict(select(p,b,[option(e,"A")]).reasons)["A"]=="restore"
    m.migrate(s,"A","restore","back",0,instance="A1")
    assert not up.recheck(p.planner,b,[r],targets={"A":t},ranks=(0,),epoch=1,now=.07)
    assert w.pool.storage[0][w.pool.sessions["A"]].tolist()==[65]*4
    assert ask(p,b,intent(e,"B","materialize"),dest).action=="wait"
    again=ask(p,b,a,t)
    assert again.action=="evict" and again.witness[0]=="replica"
    assert not prior.recheck(p.planner,b,[a],targets={"B":t},ranks=(0,),epoch=1,now=.07)
    m.migrate(s,"A","evict","replica",0,instance="A1")
    assert ask(p,b,intent(e,"B","materialize"),dest).action=="materialize"
    w.prepare("memt|B|query|q")
    assert w.pool.published("B") is not None and w.has_active_request("B")
    w.finalize_release(w.fence("B"))
    assert ask(p,b,option(e,"B"),None).action=="prefill"


def test_same_named_transaction_new_generation():
    e,p,b=case()
    w=e[1]
    w.begin("B","tx")
    a=replace(commit(e),dependency=None)
    d=select(p,b,[a])
    first=ask(p,b,a,None)
    assert d.outcome==first.action=="commit"
    w.abort("B","tx")
    w.begin("B","tx")
    assert d.recheck(b,[a],ranks=(0,),epoch=1).outcome=="recheck:reject_generation"
    assert not first.recheck(p.planner,b,[a],targets={},ranks=(0,),epoch=1,now=.07)
    assert select(p,b,[a]).outcome=="commit"


def test_same_version_new_publish_generation():
    e,p,b=constrained()
    s,w,h,k,c=e
    a=option(e,"A")
    d=select(p,b,[a])
    assert d.outcome=="prefill"
    w.residency.migrate(s,"A","evict","down",0,instance="A1")
    w.residency.migrate(s,"A","restore","up",0,instance="A1")
    assert d.recheck(b,[a],ranks=(0,),epoch=1).outcome=="recheck:reject_generation"
