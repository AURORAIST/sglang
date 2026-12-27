"""G1: compare native CPU allocators against serialized L1 observations."""
from types import SimpleNamespace as N
import json
import pytest
import torch
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool, HybridReqToTokenPool
from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from sglang.srt.memory.resource.batch_capacity import (
    Phase, sample, check, extend, memory, begin_claim)
from sglang.srt.memory.resource.ownership import native_held, kv_pages, kv_extent
from sglang.srt.memory.protocol import CapacityError, SessionError, RestoreRequired
from test_receipts_r3 import StatePool, WorkerSessions, ReceiptResidency, LRUPolicy, setup_manager


def assess(s, claims):
    return check([0],[Phase("native",s.epoch,{0:s},{0:claims})])


def compare(case, result, actual, before, after, **detail):
    data=dict(case=case,prediction=result.status,actual=actual,blocked=result.blocked,
              before=before.free,after=after.free,**detail)
    print("G1 "+json.dumps(data,sort_keys=True))
    assert result.status==actual, data


@pytest.mark.parametrize("limit",[1,2])
def test_transaction(limit):
    pool=StatePool({0:(4,)},max_sessions_per_rank=2,max_inflight_commits_per_rank=1,
                   max_gpu_published_slots=limit,device="cpu")
    w=WorkerSessions(pool)
    m=ReceiptResidency(w,32,lambda _:LRUPolicy())
    w.residency=m
    for sid in "AB":
        w.create(sid,instance=sid+"1")
    pool.ensure("A")
    for step,sid in enumerate("BAA"):
        if step==1 and "B" in w.transactions:
            w.abort("B","tx")
        s=sample(m,step)
        key=(sid,sid+"1","begin","tx")
        old=assess(s,[memory(key,"commit")])
        c=begin_claim(m,sid,sid+"1","tx")
        result=assess(s,[c])
        assert sample(m,step)==s
        try:
            w.begin(sid,"tx")
            actual="fits"
        except CapacityError:
            actual="blocked"
        after=sample(m,step+1)
        compare(f"begin-{limit}-{step}-{sid}",result,actual,s,after,
                primitive=old.status,demand=c.amounts)
        if actual=="fits":
            for k in ("device","published","candidate"):
                assert s.free[k]-after.free[k]==c.amounts.get(k,0)
        else:
            assert s.free==after.free
    with pytest.raises(SessionError):
        begin_claim(m,"A","A1","other")
    with pytest.raises(SessionError):
        begin_claim(m,"A","stale","tx")
    w.abort("A","tx")
    assert not w.transactions and sample(m,9).free["candidate"]==1


def test_cold():
    m,run=setup_manager(ReceiptResidency)
    run("evict","e")
    with pytest.raises(RestoreRequired):
        begin_claim(m,"A","A1","t")
    run("restore","r")
    assert begin_claim(m,"A","A1","t").amounts["published"]==0


def holder(mode,rows,slots):
    if mode=="kv":
        return ReqToTokenPool(rows,64,"cpu",False)
    params=N(shape=N(conv=[(4,3)],temporal=(1,4,4)),
             dtype=N(conv=torch.float32,temporal=torch.float32),is_kda=False)
    return HybridReqToTokenPool(size=rows,mamba_size=slots,mamba_spec_state_size=0,
        max_context_len=64,device="cpu",enable_memory_saver=False,cache_params=params,
        mamba_layer_ids=[0],enable_mamba_extra_buffer=mode!="main",
        enable_mamba_extra_buffer_lazy=mode=="lazy")


def request():
    return N(req_pool_idx=None,mamba_pool_idx=None,mamba_ping_pong_track_buffer=None,
             cache_protected_len=0,kv=N(kv_allocated_len=0),kv_committed_len=0,
             inflight_middle_chunks=0)


def pages(n):
    return PagedTokenToKVPoolAllocator(n*16,16,torch.float32,"cpu",None,False)


@pytest.mark.parametrize("mode",["kv","main","lazy","double"])
@pytest.mark.parametrize("n,rows,slots,num_pages",[(1,1,3,1),(2,2,6,2),(2,1,6,2),
                                                  (2,2,6,1),(2,2,3,2),(1,1,1,1)])
def test_native(mode,n,rows,slots,num_pages):
    m,_=setup_manager(ReceiptResidency,2)
    h=holder(mode,rows,slots)
    k=pages(num_pages)
    reqs=[request() for _ in range(n)]
    snap=lambda i:sample(m,i,holder=h,kv=k)
    before=snap(0)
    # Physical alloc calls only: no simulated PrefillAdder or decode kernel.
    claims=[extend((sid,"extent"),h,r,tokens=16,tail=0,page=16,gap=0,prefill=False)
            for sid,r in zip(("A1","B1"),reqs)]
    result=assess(before,claims)
    assert snap(0)==before
    # Matched, independent preflight arm; same budgets, no fall-through on unknown.
    guard_h=holder(mode,rows,slots)
    guard_k=pages(num_pages)
    guard_reqs=[request() for _ in range(n)]
    fresh=sample(m,0,holder=guard_h,kv=guard_k)
    assert fresh==before
    guarded=assess(fresh,[extend((sid,"extent"),guard_h,r,tokens=16,tail=0,
                    page=16,gap=0,prefill=False)
                    for sid,r in zip(("A1","B1"),guard_reqs)])
    if guarded.status=="fits":
        assert guard_h.alloc(guard_reqs) is not None
        reserved=guard_k.alloc(n*16)
        assert reserved is not None
        guard_k.free(reserved)
        for gr in guard_reqs:
            if mode!="kv":
                guard_h.free_mamba_cache(gr)
            guard_h.free(gr)
    assert sample(m,0,holder=guard_h,kv=guard_k)==fresh
    actual="fits"
    indices=None
    try:
        assigned=h.alloc(reqs)
    except AssertionError as e:
        if "Not enough space for mamba" not in str(e):
            raise
        # A failed HybridReqToTokenPool may already hold rows or main slots.
        # Observe the isolated pool, never reuse it for the next case.
        assigned=None
    if assigned is None:
        actual="blocked"
    else:
        indices=k.alloc(n*16)
        if indices is None:
            actual="blocked"
    after=snap(1)
    compare(f"{mode}-{n}-{rows}-{slots}-{num_pages}",result,actual,before,after,
            partial=actual=="blocked" and before.free!=after.free,
            guarded=guarded.status,guard_end=sample(m,0,holder=guard_h,kv=guard_k).free)
    assert guarded.status==actual
    if assigned is None:
        return
    if indices is not None:
        held=native_held(h,reqs)
        assert len(held["rows"])==n
        if mode!="kv":
            assert len(held["mamba"])==before.free["mamba"]-after.free["mamba"]
        for i,r in enumerate(reqs):
            h.req_to_token[r.req_pool_idx,:16]=indices[i*16:(i+1)*16]
            r.kv.kv_allocated_len=16
            assert len(kv_pages(h,r,16)["pages"])==1
        k.free(indices)
    for r in reqs:
        if mode!="kv":
            h.free_mamba_cache(r)
        h.free(r)
    assert snap(2).free==before.free


@pytest.mark.parametrize("n",[3,4,19,20])
def test_tail(n):
    m,_=setup_manager(ReceiptResidency)
    h=holder("lazy",1,2)
    k=pages(2)
    r=request()
    h.alloc([r])
    base=k.alloc(16)
    h.req_to_token[r.req_pool_idx,:13]=base[:13]
    r.kv.kv_allocated_len=r.kv_committed_len=13
    tail=kv_extent(r,16)["tail"]
    before=sample(m,0,holder=h,kv=k)
    c=extend(("A1","next"),h,r,tokens=n,tail=tail,page=16,gap=0,prefill=False)
    result=assess(before,[c])
    # Independent page count from final logical length, no growth helper.
    need=((13+n+15)//16-1)*16
    extra=k.alloc(need)
    after=sample(m,1,holder=h,kv=k)
    compare("tail-"+str(n),result,"blocked" if extra is None else "fits",before,after)
    assert c.amounts==dict(row=0,mamba=0,kv=need)
    if extra is not None and need:
        k.free(extra)
    k.free(base)
    h.free_mamba_cache(r)
    h.free(r)
    assert k.available_size()==32 and h.available_size()==1 and h.mamba_allocator.available_size()==2


def test_one_session_all_pools():
    from sglang.srt.memory.resource.ownership import mem_held
    from sglang.srt.memory.resource.adapters import pool_view
    m,_=setup_manager(ReceiptResidency)
    w=m.sessions
    h=holder("lazy",1,2)
    k=pages(1)
    r=request()
    r.sid="A"
    r.instance="A1"
    mem=N(get_published_version=lambda _:7)
    scheduler=N(req_to_token_pool=h,token_to_kv_pool_allocator=k)
    initial=sample(m,0,holder=h,kv=k)
    def inspect():
        return (pool_view(m,scheduler=scheduler),mem_held(m,mem,r.sid,r.instance),
                native_held(h,[r]),kv_pages(h,r,16))
    claim=begin_claim(m,r.sid,r.instance,"tx")
    growth=extend((r.sid,r.instance,"extend"),h,r,tokens=16,tail=0,page=16,gap=0,prefill=False)
    assert assess(initial,[claim,growth]).status=="fits"
    w.begin(r.sid,"tx")
    assert h.alloc([r]) is not None
    idx=k.alloc(16)
    h.req_to_token[r.req_pool_idx,:16]=idx
    r.kv.kv_allocated_len=16
    live=sample(m,1,holder=h,kv=k)
    view,meminfo,indices,kv=inspect()
    assert inspect()==(view,meminfo,indices,kv)
    assert sample(m,1,holder=h,kv=k)==live
    assert view["mem"]["slots"]==len(meminfo["slots"])==2
    assert view["mamba"]["physical_used_slots"]==len(indices["mamba"])==2
    assert view["kv"]["used_tokens"]==16*len(kv["pages"])==16
    assert len(indices["rows"])==1
    k.free(idx)
    h.free_mamba_cache(r)
    h.free(r)
    w.abort(r.sid,"tx")
    assert sample(m,2,holder=h,kv=k).free==initial.free
    print("G1JOINT "+json.dumps(dict(before=initial.free,live=live.free,
                                      after=sample(m,2,holder=h,kv=k).free)))
