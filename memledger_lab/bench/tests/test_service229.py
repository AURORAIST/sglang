"""Read-only L1 validation with CPU state slots and synthetic native budgets."""
from types import SimpleNamespace as N
from collections import Counter
import pytest
from sglang.srt.memory.runtime.state import StatePool
from sglang.srt.memory.resource.admission import Free, Need, assess, native_snapshot, observe
from pools229 import Pools229
Bridge = Pools229.Bridge
from test_service223 import policy,req


@pytest.mark.parametrize("free,need,extra,blocked",[
    (Free(0,1,100,1,1),Need(True),{},("mem",)),
    (Free(0,1,100,1,1),Need(True),{"victim":"idle","write":True},()),
    (Free(0,1,100,1,0),Need(True),{"victim":"idle","write":True},("host",)),
    (Free(0,1,100,1,0),Need(True),{"victim":"idle"},()),
    (Free(1,0,100,1,1),Need(mamba=True),{},("mamba",)),
    (Free(1,0,100,1,1),Need(mamba=False),{},()),
    (Free(1,1,31,1,1),Need(kv_tokens=17,page=16),{},("kv",)),
    (Free(1,1,32,1,1),Need(kv_tokens=17,page=16),{},()),
    (Free(1,1,32,0,1),Need(candidate=True),{},("candidate",)),
    (Free(0,0,0,0,0),Need(True,True,1,16,True),{"victim":"A","write":True},
     ("host","candidate","kv","mamba")),
    (Free(1,1,1,1,1),Need(),{"unavailable":True},("state",)),
])
def test_independent_peaks(free,need,extra,blocked):
    assert assess(free,need,**extra).blocked==blocked


def test_no_cross_pool_conversion_or_early_source_release():
    result=assess(Free(0,1,15,1,0,1),Need(True,False,10,16),victim="A",write=True)
    assert result.reclaim and result.blocked==("kv",)
    assert assess(Free(0,1,16,1,0),Need(True),victim="A",write=True).blocked==("host",)


def test_unknown_is_not_zero_or_unlimited():
    x=assess(Free(1,None,None,None,None),Need(True,True,17,16))
    assert x.status=="unknown" and x.unknown==("kv","mamba")
    assert assess(Free(1,None,None,None,None),Need(True)).status=="fits"


def test_invalid():
    with pytest.raises(ValueError):
        assess(Free(1,1,1,1,1),Need(page=0))
    with pytest.raises(ValueError):
        assess(Free(1,1,1,1,1),Need(),write=True)


def fixture():
    pool=StatePool({0:(2,2)},max_sessions_per_rank=2,max_inflight_commits_per_rank=1,
                   max_gpu_published_slots=1,device="cpu")
    m=N(gpu=pool,replicas={},host=N(max_slots=1,used_slots=lambda:1))
    p=policy()
    scheduler=N(vdq=p,req_to_token_pool=N(mamba_allocator=N(available_size=lambda:1)),
                memory=N(runtime=N(worker_sessions=N(residency=m))))
    a=N(page_size=16,cur_rem_tokens=40,rem_mamba_slots=1,_mamba_slot_cost=8)
    r=req("A",17)
    r.extend_input_len=17
    r.mamba_pool_idx=None
    return m,scheduler,a,r


def test_shared_gap_reserved_once_and_existing_state_reused():
    m,s,a,r=fixture()
    x=native_snapshot(m,s,a,r,False,{})
    assert x==assess(Free(1,1,40,1,0),Need(True,True,17,16,False,8))
    assert x.tokens==40 and x.status=="fits"
    a.cur_rem_tokens=39
    assert native_snapshot(m,s,a,r,False,{}).blocked==("kv",)
    a.rem_mamba_slots=0
    r.mamba_pool_idx=0
    assert native_snapshot(m,s,a,r,False,{}).tokens==32
    assert native_snapshot(m,s,a,r,False,{}).status=="fits"


def test_deferred_slot_and_shadow_does_not_allocate():
    m,s,a,r=fixture()
    m.gpu.allocate("other","published")
    m.gpu.allocate("other","candidate","txn")
    before=m.gpu.snapshot()
    assert before["deferred_slots"]==1
    assert native_snapshot(m,s,a,r,True,{}).blocked==("mem","candidate")
    s.vdq.quotes={"A":dict(victim="other",write=True)}
    observe(s,a,r)
    assert s.vdq.planner.counters["l1_block_host"]==1
    assert m.gpu.snapshot()==before
    assert not s.vdq.planner.missed


def test_existing_candidate_not_charged_twice():
    m,s,a,r=fixture()
    m.gpu.allocate("A","candidate","txn")
    assert native_snapshot(m,s,a,r,True,{}).status=="fits"


def test_quote_excludes_pinned_and_old_replica_requires_copy():
    p=policy()
    r=req("Q")
    r.n=len(r.origin_input_ids)
    from sglang.srt.memory.ledger.pricing import MigrationCost
    p.transfers=MigrationCost(20.,20.)  # isolate the process-wide EWMA
    live=[req(s) for s in "ABC"]
    gpu={s:2 for s in "ABCD"}
    p.arrival["Q"]=1.
    for v in (1,2):
        p.quotes={"Q":dict(blocked=False,victim="D",seconds=.04 if v==1 else .02)}
        Bridge(True).quote(p,1.,[r],live,gpu,{"Q":0},{"D":v},Counter(),{})
        assert p.quotes["Q"]["victim"]=="D"
        assert p.quotes["Q"]["write"]==(v==1)
        assert p.quotes["Q"]["seconds"]==pytest.approx(.04 if v==1 else .02)
    p.quotes={"Q":dict(blocked=True)}
    Bridge(True).quote(p,1.,[r],live+[req("D")],gpu,{"Q":0},{},Counter(),{})
    assert p.quotes["Q"]["blocked"] and not p.planner.wait_since
