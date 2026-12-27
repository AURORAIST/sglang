import pytest
from test_retirement_c34 import fixture,free,HISTORY,plan_reclaim,execute_reclaim,install
from sglang.srt.memory.lifecycle.retirement import ReclaimUncertain
from sglang.srt.memory.lifecycle.recovery import recover_inline
from sglang.srt.memory.protocol import SessionError


@pytest.mark.parametrize("mode,count,point",[
    (mode,n,point) for mode,n in (("main",1),("lazy",2),("double",3))
    for point in ("normal","before_main","after_main","before_aux","after_aux")
    if n>1 or "aux" not in point])
def test_recovery(mode,count,point,monkeypatch):
    e,req=fixture(mode)
    s,w,h,k,c=e
    install(e,"B",0)
    other=c.slots["B"]
    before=free(e)
    plan=plan_reclaim(s,"A","A1",HISTORY)
    orig=h.mamba_allocator.free
    calls=[]
    def inject(ids):
        calls.append(ids.tolist())
        name={1:"main",2:"aux"}.get(len(calls),"other")
        if point=="before_"+name: raise RuntimeError(point)
        orig(ids)
        if point=="after_"+name: raise RuntimeError(point)
    with monkeypatch.context() as mp:
        mp.setattr(h.mamba_allocator,"free",inject)
        receipt=recover_inline(s,plan)
    assert receipt.returned==(1,16,count)
    assert receipt.compensated=={"before_main":count,"after_main":count-1,
                                 "before_aux":count-1}.get(point,0)
    assert free(e)==tuple(x+y for x,y in zip(before,receipt.returned))
    assert c.slots["B"] is other and not getattr(s.memory,"_uncertain_reclaims",{})
    assert tuple(req.origin_input_ids+req.output_ids)==HISTORY
    assert len(set(h.mamba_allocator.free_slots.tolist()))==h.mamba_allocator.available_size()
    fresh=install(e,"A",0)
    assert recover_inline(s,plan).status=="stale"
    assert c.slots["A"] is fresh and free(e)==before
    print("G2",mode,point,receipt.status,receipt.compensated)


def test_persistent_failure(monkeypatch):
    e,_=fixture()
    s,w,h,k,c=e
    p=plan_reclaim(s,"A","A1",HISTORY)
    def fail(*args):raise RuntimeError("persistent")
    monkeypatch.setattr(h.mamba_allocator,"free",fail)
    with pytest.raises(ReclaimUncertain):recover_inline(s,p)
    before=free(e)
    with pytest.raises(ReclaimUncertain):recover_inline(s,p)
    assert free(e)==before and ("A","A1") in s.memory._uncertain_reclaims


def test_no_delayed_release(monkeypatch):
    e,_=fixture()
    s,w,h,k,c=e
    p=plan_reclaim(s,"A","A1",HISTORY)
    with monkeypatch.context() as mp:
        mp.setattr(h.mamba_allocator,"free",lambda _:(_ for _ in ()).throw(RuntimeError()))
        with pytest.raises(ReclaimUncertain):execute_reclaim(s,p)
    with pytest.raises(ReclaimUncertain):recover_inline(s,p)


def test_group():
    e,_=fixture()
    s,w,h,k,c=e
    p=plan_reclaim(s,"A","A1",HISTORY)
    h.mamba_allocator.alloc_group_begin(1)
    with pytest.raises(SessionError):recover_inline(s,p)
    h.mamba_allocator.alloc_group_end()
    assert c.slots["A"] is p.slot
