from types import SimpleNamespace as N
import pytest
from test_prefix_c2 import build,install,free
from test_l2_actions import setup
from sglang.srt.memory.runtime.worker_sessions import WorkerSessions
from sglang.srt.memory.protocol import SessionError
from sglang.srt.memory.lifecycle.retirement import Retirement,plan_reclaim,execute_reclaim

RID="memt|A|query|same"
HISTORY=tuple(range(16))


def coord(w,stream=None):
    return Retirement(N(sessions=w,scheduler=N(forward_stream=stream)))


def test_legacy_replay_control():
    w,_=setup(WorkerSessions)
    w.prepare(RID)
    old=w.requests[RID].lease
    ids=w.fence("A",RID)
    w.finalize_release(ids)
    w.prepare(RID)
    new=w.requests[RID].lease
    assert new is not old and new.handle==old.handle
    w.fence("A",RID)
    w.finalize_release(ids)
    assert new.state=="released" and not w.pool._leases


@pytest.mark.parametrize("recreate",[False,True])
def test_old_ticket(recreate):
    w,_=setup()
    c=coord(w)
    w.prepare(RID)
    old=c.bind(RID,"A1")
    assert c.retire(old)
    if recreate:
        w.reset("A",close=True)
        w.create("A",instance="A2")
    w.prepare(RID)
    new=c.bind(RID,"A2" if recreate else "A1")
    assert not c.retire(old) and RID in w.requests
    w.fence("A",RID)
    assert not c.retire(old) and w.pool._leases[new.handle]==1
    assert c.retire(new) and not c.retire(new)
    assert not w.pool._leases


@pytest.mark.parametrize("fail_at",[1,2])
def test_sync_retry(fail_at):
    w,m=setup()
    calls=[]
    def sync():
        calls.append(1)
        if len(calls)==fail_at:
            raise RuntimeError("timeout")
    c=coord(w,N(synchronize=sync))
    w.prepare(RID)
    t=c.bind(RID,"A1")
    with pytest.raises(RuntimeError):
        c.retire(t)
    assert t.lease.state=="release_pending" and w.has_active_request("A")
    assert ("A","A1") not in w.evictable_published_sessions()
    with pytest.raises(SessionError):
        w.reset("A",close=True)
    assert c.retire(t) and ("A","A1") in w.evictable_published_sessions()


def test_slice_retry():
    w,_=setup()
    c=coord(w)
    rid="memt|A|commit:4|slice"
    w.begin("A","tx")
    w.prepare(rid,"tx")
    old=c.bind(rid,"A1")
    w.pool.storage[0][old.handle.slot].fill_(99)
    assert c.advance(old,0,2)
    assert not c.advance(old,0,2)
    new=c.retract(old)
    assert new.attempt==1 and new.lease is old.lease
    assert w.pool.storage[0][new.handle.slot].tolist()==[65]*4
    assert not c.advance(old,0,4) and not c.retire(old)
    assert not c.advance(new,2,2)
    assert c.advance(new,0,2) and c.advance(new,2,2)
    assert not c.advance(new,2,2)
    assert c.retire(new)
    w.publish("A","tx")
    w.release_deferred("A")
    assert not w.pool._leases


def fixture(mode="lazy"):
    e=build(mode)
    s,w,h,k,cache=e
    install(e,"A",0)
    req=N(origin_input_ids=list(HISTORY[:11]),output_ids=list(HISTORY[11:]))
    s.session_controller={"A":N(_inflight=False,req_nodes={"h":N(req=req)})}
    return e,req


@pytest.mark.parametrize("mode,slots",[("main",1),("lazy",2),("double",3)])
def test_joint(mode,slots):
    e,req=fixture(mode)
    s,w,h,k,cache=e
    install(e,"B",0)
    other=cache.slots["B"]
    mem=w.pool.published("A")
    before=free(e)
    plan=plan_reclaim(s,"A","A1",HISTORY)
    c=coord(w)
    w.prepare(RID)
    t=c.bind(RID,"A1")
    with pytest.raises(SessionError):
        execute_reclaim(s,plan)
    w.fence("A",RID)
    with pytest.raises(SessionError):
        execute_reclaim(s,plan)
    assert c.retire(t) and free(e)==before
    delta=execute_reclaim(s,plan)
    assert delta==dict(row=1,kv=16,mamba=slots)
    assert w.pool.published("A")==mem and s.memory.get_published_version("A")==0
    assert cache.slots["B"] is other
    assert tuple(req.origin_input_ids+req.output_ids)==HISTORY
    assert execute_reclaim(s,plan) is None
    fresh=install(e,"A",0)
    assert execute_reclaim(s,plan) is None and cache.slots["A"] is fresh
    assert free(e)==before
    print("C34",mode,delta)


@pytest.mark.parametrize("condition",["missing","short","different","inflight","version",
                                      "pending","transaction","protected","new_instance","row_generation"])
def test_no_reclaim(condition):
    e,req=fixture()
    s,w,h,k,cache=e
    p=plan_reclaim(s,"A","A1",HISTORY)
    if condition=="missing": s.session_controller["A"].req_nodes.clear()
    if condition=="short": req.output_ids.pop()
    if condition=="different": req.output_ids[-1]=88
    if condition=="inflight": s.session_controller["A"]._inflight=True
    if condition=="version": cache.memory_versions["A"]=1
    if condition=="pending": s.memory.invalidation_pending.add("A")
    if condition=="transaction": w.begin("A","tx")
    if condition=="protected": cache.slots["A"].cache_protected_len=16
    if condition=="new_instance": w.instances["A"]="A2"
    if condition=="row_generation": h.req_generation[p.row]+=1
    before=free(e)
    with pytest.raises(SessionError):
        execute_reclaim(s,p)
    assert free(e)==before and cache.slots["A"] is p.slot


@pytest.mark.parametrize("change",["page","mamba","extent"])
def test_plan_changed(change):
    e,_=fixture()
    s,w,h,k,cache=e
    p=plan_reclaim(s,"A","A1",HISTORY)
    if change=="page": h.req_to_token[p.row,:16]+=16
    if change=="mamba": p.slot.mamba_pool_idx+=4
    if change=="extent": p.slot.kv_committed_len-=1
    before=free(e)
    with pytest.raises(SessionError):
        execute_reclaim(s,p)
    assert free(e)==before


def test_partial_reclaim(monkeypatch):
    from sglang.srt.memory.lifecycle.retirement import ReclaimUncertain
    e,_=fixture()
    s,w,h,k,cache=e
    p=plan_reclaim(s,"A","A1",HISTORY)
    def fail(*args):
        raise RuntimeError("Mamba release failed")
    monkeypatch.setattr(h.mamba_allocator,"free",fail)
    with pytest.raises(ReclaimUncertain) as err:
        execute_reclaim(s,p)
    assert err.value.observed==dict(row=1,kv=16,mamba=0)
    remaining=free(e)
    with pytest.raises(ReclaimUncertain) as replay:
        execute_reclaim(s,p)
    assert replay.value.observed==err.value.observed and remaining==free(e)
    assert s.memory._uncertain_reclaims[("A","A1")][0] is p
    print("C34 partial",err.value.observed)
