from types import SimpleNamespace as N
from itertools import product
import pytest
from test_receipts_r3 import setup_manager, ReceiptResidency, fault, MigrationPending
from sglang.srt.memory.resource.batch_capacity import (
    Sample, Phase, Claim, check, sample, memory, extend, page_growth)


def phase(s, *claims, name="step"):
    return Phase(name,s.epoch,{0:s},{0:claims})


def one(s,*claims):
    return check([0],[phase(s,*claims)])


a,b = [memory((name,"c"),"commit") for name in ("A1","B1")]


def test_candidate_and_recheck():
    m,_=setup_manager(ReceiptResidency,2)
    s=sample(m,1)
    assert one(s,a).status==one(s,b).status=="fits"
    assert ("step",0,"candidate") in one(s,a,b).blocked
    assert check([0],[phase(s,a),phase(s,b)]).status=="unknown"
    stale=Phase("later",1,{0:s},{0:[b]},{0:{a.key}})
    assert check([0],[phase(s,a),stale]).status=="unknown"
    fresh=Phase("later",2,{0:sample(m,2)},{0:[b]},{0:{a.key}})
    assert check([0],[phase(s,a),fresh]).status=="fits"
    h=m.gpu.allocate("A","candidate","txn")
    current=sample(m,2,reflected={a.key:a.amounts})
    assert one(current,a,a).status=="fits"
    assert one(current,a,b).status=="blocked"
    assert one(current,b).status=="blocked"
    assert m.gpu._allocated[h.slot]==h


def test_shared_device_limit_and_cross_rank():
    c=memory(("C1","h2d"),"restore")
    s=Sample(1,dict(device=1,published=1,candidate=1))
    assert one(s,a,c).blocked==(("step",0,"device"),)
    p=Phase("copy",1,{0:s,1:Sample(1,dict(device=2,published=1,candidate=1))},
            {0:[a,c],1:[a,c]})
    assert check([0,1],[p]).blocked==(("copy",0,"device"),)
    assert check([0,1],[phase(s,a)]).status=="unknown"
    assert check([0],[Phase("stale",2,{0:s},{0:[a]})]).status=="unknown"


def test_identity_and_credit():
    assert one(Sample(1,{}),a).status=="unknown"
    s=Sample(1,dict(device=1,candidate=1))
    assert one(s,a,Claim(a.key,dict(device=2))).status=="unknown"
    assert one(Sample(1,s.free,{a.key:dict(device=2)}),a).status=="unknown"
    with pytest.raises(ValueError):
        check([],[])


@pytest.mark.parametrize("tokens,tail,amount",[(3,3,0),(4,3,16),(19,3,16),(20,3,32),(1,None,None)])
def test_tail(tokens,tail,amount):
    assert page_growth(tokens,tail,16)==amount


def test_native_budget_and_partial_reservation():
    m,_=setup_manager(ReceiptResidency)
    h=N(available_size=lambda:1,mamba_allocator=N(available_size=lambda:2),
        enable_mamba_extra_buffer=True,enable_mamba_extra_buffer_lazy=True)
    r=N(req_pool_idx=None,mamba_pool_idx=None,mamba_ping_pong_track_buffer=None)
    q=extend(("A1","p"),h,r,tokens=4,tail=3,page=16,gap=8)
    assert q.amounts==dict(row=1,mamba=2,kv=24,adder=40,adder_mamba=1)
    kv=N(available_size=lambda:24)
    ad=N(cur_rem_tokens=0,rem_mamba_slots=0)
    def snap():
        return sample(m,1,holder=h,kv=kv,adder=ad,
                      reflected={q.key:dict(adder=40,adder_mamba=1)})
    assert one(snap(),q).status=="fits"
    h.mamba_allocator.available_size=lambda:1
    assert one(snap(),q).blocked==(("step",0,"mamba"),)
    h.mamba_allocator.available_size=lambda:2
    ad.is_hybrid_swa=True
    assert one(snap(),q).status=="unknown"


def test_decode_tail_and_rows():
    h=N(available_size=lambda:0)
    r=N(req_pool_idx=1)
    q=extend(("A1","d"),h,r,tokens=1,tail=1,page=16,gap=0,prefill=False)
    assert one(Sample(1,{}),q).status=="fits"
    r.req_pool_idx=None
    q=extend(("A1","p"),h,r,tokens=1,tail=0,page=16,gap=0)
    assert one(Sample(1,dict(kv=16,adder=32,row=0)),q).blocked==(("step",0,"row"),)


def test_migration_refresh_not_credit():
    m,run=setup_manager(ReceiptResidency)
    c=memory(("B1","h2d"),"restore")
    fault(m)
    with pytest.raises(MigrationPending):
        run("evict","e")
    assert one(sample(m,1),c).status=="unknown"
    run("evict","e")
    assert one(sample(m,2),c).status=="fits"
    run("evict","e")
    d=memory(("C1","h2d"),"restore")
    assert one(sample(m,3),c,d).status=="blocked"
    run("restore","r")
    assert one(sample(m,4),memory(("A1","e2"),"evict")).status=="blocked"
    assert one(sample(m,4),memory(("A1","z"),"reuse_replica")).status=="fits"


def test_exhaustive_candidate_reference():
    # Independent physical oracle: fit a distinct token into each unoccupied slot.
    for cap,n in product(range(5),range(6)):
        for occupied in range(min(cap,n)+1):
            claims=[memory((i,"commit"),"commit") for i in range(n)]
            s=Sample(0,dict(candidate=cap-occupied,device=cap-occupied),
                     {c.key:c.amounts for c in claims[:occupied]})
            result=one(s,*(claims+claims[:occupied]))
            assert result.status==("fits" if n<=cap else "blocked")


def test_lost_ack_waits_for_settlement():
    m,run=setup_manager(ReceiptResidency)
    original=m.gpu.return_slot
    def lost(h):
        m.gpu.return_slot=original
        original(h)
        raise RuntimeError("lost acknowledgement")
    m.gpu.return_slot=lost
    with pytest.raises(MigrationPending):
        run("evict","lost")
    assert m.gpu.free_slots==2
    c=memory(("B1","h2d"),"restore")
    assert one(sample(m,1),c).status=="unknown"
    run("evict","lost")
    assert one(sample(m,2),c).status=="fits"


def test_per_rank_completion_and_conflict():
    s=Sample(1,dict(candidate=1,device=1))
    t=Sample(2,s.free)
    first=Phase("first",1,{0:s,1:s},{0:[a],1:[a]})
    later=Phase("next",2,{0:t,1:t},{0:[b],1:[b]},{0:{a.key}})
    assert check([0,1],[first,later]).unknown==(("next",1,"completion"),)
    changed=Claim(a.key,dict(candidate=0))
    assert check([0],[phase(s,a),phase(t,changed)]).status=="unknown"
