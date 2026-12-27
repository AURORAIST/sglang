from dataclasses import replace
from types import SimpleNamespace as N
import pytest,json
from test_service223 import policy,req
from test_prefix_c2 import barrier
from test_retirement_c34 import fixture,plan_reclaim,HISTORY
from sglang.srt.memory.lifecycle.recovery import recover_inline
from sglang.srt.memory.lifecycle.retirement import ReclaimUncertain
from sglang.srt.memory.resource.batch_capacity import sample,Phase,extend
from sglang.srt.memory.scheduler.service_plan import Head
from sglang.srt.memory.scheduler.unified import Option,propose,Service


def case():
    e,_=fixture()
    s,w,h,k,c=e
    p=policy()
    p.params=replace(p.params,objective="slack_fit")
    return e,p,barrier(e)


def option(e,sid,due=.120,cost=.035,epoch=1):
    s,w,h,k,c=e
    r=req(sid)
    r.req_pool_idx=r.mamba_pool_idx=r.mamba_ping_pong_track_buffer=None
    inst=sid+"1"
    cl=extend((sid,inst,r.rid),h,r,tokens=16,tail=0,page=16,gap=0,prefill=False)
    f=sample(w.residency,epoch,holder=h,kv=k)
    head=Head(r,sid,sid,0,due,cost,False,None,0,False,False,budget=due)
    return Option(head,inst,0,(Phase("extend",epoch,{0:f},{0:[cl]}),),Service(cost),False,True)


def select(p,b,opts,**extra):
    return propose(p.planner,b,opts,ranks=(0,),epoch=1,now=.070,**extra)


def test_shadow_equivalence():
    e,p,b=case()
    opts=[option(e,"A"),option(e,"B",.210)]
    ref=p.planner._slo_first([o.head for o in opts],[],[],.070,False)
    before=(p.planner.counters.copy(),p.planner.last_score.copy(),p.planner.protected_collisions)
    out=select(p,b,opts)
    assert out.selected[2]==ref.req.rid
    assert dict(out.slack)["A"]==pytest.approx(.015)
    assert before==(p.planner.counters,p.planner.last_score,p.planner.protected_collisions)
    assert select(p,b,[opts[0],replace(opts[1],head=replace(opts[1].head,arrival=.2))])==select(p,b,opts[:1])


@pytest.mark.parametrize("change,reason",[
    (dict(instance="old"),"reject_instance"),(dict(version=2),"reject_version"),
    (dict(cancelled=True),"cancelled"),(dict(service=None),"unknown_service"),
    (dict(history=False),"history_required"),(dict(dependency="tenant"),"tenant"),
    (dict(phases=()),"refresh")])
def test_wait(change,reason):
    e,p,b=case()
    a=replace(option(e,"A"),**change)
    out=select(p,b,[a])
    assert out.outcome=="wait" and dict(out.reasons)["A"]==reason
    assert select(p,b,[a,option(e,"B")]).selected[0]=="B"


def test_live_decode():
    e,p,b=case()
    r=req("B")
    p.last_token[r.rid]=.070-p.params.gap_ms/1000.+p.planner.decode(1)+.001
    a=option(e,"A",.200)
    assert select(p,b,[a],live=[r]).outcome=="recheck_decode"
    assert select(p,b,[a],live=[r],decode_ready=True).outcome=="decode"


def test_partial(monkeypatch):
    e,p,b=case()
    s,w,h,k,c=e
    plan=plan_reclaim(s,"A","A1",HISTORY)
    monkeypatch.setattr(h.mamba_allocator,"free",lambda _:(_ for _ in ()).throw(RuntimeError()))
    with pytest.raises(ReclaimUncertain):recover_inline(s,plan)
    out=select(p,b,[option(e,"A"),option(e,"B")])
    assert out.outcome=="wait" and set(dict(out.reasons).values())=={"reconcile"}


def test_recheck():
    e,p,b=case()
    a=option(e,"A")
    assert select(p,b,[a]).selected
    s,w,h,k,c=e
    held=k.alloc(k.available_size())
    out=select(p,b,[option(e,"A")])
    assert dict(out.reasons)["A"]=="blocked:kv"
    assert propose(p.planner,b,[a],ranks=(0,),epoch=2,now=.071).outcome=="wait"
    k.free(held)
    assert select(p,b,[option(e,"A")]).selected


def test_matched():
    e,p,b=case()
    for cost in (.010,.035,.060):
        for due in (.090,.120,.180):
            for status in ("ready","pending","cancelled","history","lease","capacity"):
                a=option(e,"A",due,cost)
                other=option(e,"B",.160,.035)
                if status=="pending":b.scheduler.memory.invalidation_pending.add("A")
                if status=="cancelled":a=replace(a,cancelled=True)
                if status=="history":a=replace(a,history=False)
                if status=="lease":e[1].prepare("memt|A|query|q")
                if status=="capacity":
                    held=e[3].alloc(e[3].available_size())
                    a=option(e,"A",due,cost)
                    other=option(e,"B",.160,.035)
                baseline=p.planner._slo_first([a.head,other.head],[],[],.070,False)
                out=select(p,b,[a,other])
                chosen=out.selected[0] if out.selected else "-"
                assert chosen==(baseline.session if status=="ready" else "-" if status=="capacity" else "B")
                print("G2PAIR",json.dumps([cost,due,status,baseline.session,chosen,out.reasons]))
                if status=="pending":b.scheduler.memory.invalidation_pending.clear()
                if status=="lease":e[1].finalize_release(e[1].fence("A"))
                if status=="capacity":e[3].free(held)


def test_dispatch_recheck():
    e,p,b=case()
    a=option(e,"A")
    proposal=select(p,b,[a])
    assert proposal.selected
    e[1].prepare("memt|A|query|q")
    out=proposal.recheck(b,[a],ranks=(0,),epoch=1)
    assert out.outcome=="recheck:lease"
    e[1].finalize_release(e[1].fence("A"))
    e[1].instances["A"]="A2"
    out=proposal.recheck(b,[replace(a,instance="A2")],ranks=(0,),epoch=1)
    assert out.outcome=="recheck:reject_instance"


def test_epoch_and_attempt():
    e,p,b=case()
    a=option(e,"A")
    assert select(p,b,[a]).selected
    assert propose(p.planner,b,[replace(a,attempt=1)],ranks=(0,),epoch=2,now=.071).outcome=="wait"
    s,w,h,k,c=e
    held=k.alloc(k.available_size())
    out=propose(p.planner,b,[a],ranks=(0,),epoch=1,now=.071)
    assert out.outcome=="wait" and dict(out.reasons)["A"].startswith("blocked")
    k.free(held)


@pytest.mark.parametrize("field,value,why",[
    ("attempt",1,"reject_attempt"),("version",1,"reject_version"),
    ("cancelled",True,"cancelled"),("transaction","new","reject_transaction")])
def test_identity_at_dispatch(field,value,why):
    e,p,b=case()
    a=option(e,"A")
    choice=select(p,b,[a])
    changed=replace(a,**{field:value})
    assert choice.recheck(b,[changed],ranks=(0,),epoch=1).outcome=="recheck:"+why


def test_live_counters_and_recovery():
    e,p,b=case()
    a=option(e,"A")
    s,w,h,k,c=e
    choice=select(p,b,[a])
    for allocator,dimension in [(k,"kv"),(h.mamba_allocator,"mamba")]:
        held=allocator.alloc(allocator.available_size())
        try:
            out=choice.recheck(b,[a],ranks=(0,),epoch=1)
            assert out.outcome=="recheck:blocked:"+dimension
        finally:
            allocator.free(held)
        assert choice.recheck(b,[a],ranks=(0,),epoch=1)==choice
    assert choice.recheck(b,[a,a],ranks=(0,),epoch=1).outcome=="recheck:ambiguous"
    assert choice.recheck(b,[],ranks=(0,),epoch=1).outcome=="recheck:cancelled"


def test_commit_binding():
    e,p,b=case()
    a=option(e,"A")
    a.head.req.commit=True
    a=replace(a,head=replace(a.head,commit=True),transaction="tx")
    assert dict(select(p,b,[a]).reasons)["A"]=="transaction"
    w=e[1]
    w.begin("A","tx")
    choice=select(p,b,[a])
    assert choice.outcome=="commit"
    w.abort("A","tx")
    w.begin("A","next")
    assert choice.recheck(b,[a],ranks=(0,),epoch=1).outcome=="recheck:transaction"


def test_no_invented_remote_capacity():
    e,p,b=case()
    a=option(e,"A")
    ph=a.phases[0]
    both=replace(ph,samples={0:ph.samples[0],1:ph.samples[0]},live={0:ph.live[0],1:ph.live[0]})
    out=propose(p.planner,b,[replace(a,phases=(both,))],ranks=(0,1),epoch=1,now=.07)
    assert dict(out.reasons)["A"]=="refresh_ranks"
