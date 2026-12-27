from types import SimpleNamespace as N
import pytest
import torch
from test_service229 import fixture
from sglang.srt.memory.resource.ownership import native_need, native_held, mem_held, kv_extent
from sglang.srt.memory.resource.admission import native_snapshot
from sglang.srt.memory.mem.host import HostStatePool


@pytest.mark.parametrize("lazy,width,main,free,extra,status", [
    (True,2,None,1,1,"blocked"), (True,2,3,0,1,"blocked"),
    (False,2,None,2,2,"blocked"), (False,2,None,3,2,"fits"),
    (False,1,0,1,1,"fits"), (False,None,0,1,None,"unknown")])
def test_increment(lazy,width,main,free,extra,status):
    m,s,a,r = fixture()
    h = s.req_to_token_pool
    h.enable_mamba_extra_buffer = True
    h.enable_mamba_extra_buffer_lazy = lazy
    h.mamba_ping_pong_track_buffer_size = width
    h.available_size = lambda: 1
    r.req_pool_idx = r.mamba_ping_pong_track_buffer = None
    r.mamba_pool_idx = main
    a.rem_mamba_slots = free
    before = m.gpu.snapshot()
    assert native_need(h,r) == (1,int(main is None),extra)
    decision = native_snapshot(m,s,a,r,False,{})
    assert decision.status == status
    assert decision.tokens == (40 if main is None else 32)
    assert m.gpu.snapshot() == before


def test_request_row_is_independent():
    m,s,a,r = fixture()
    s.req_to_token_pool = N(available_size=lambda:0)
    r.req_pool_idx = None
    assert native_snapshot(m,s,a,r,False,{}).blocked == ("request_row",)
    r.req_pool_idx = 1
    assert native_snapshot(m,s,a,r,False,{}).status == "fits"
    r.req_pool_idx = None
    s.req_to_token_pool.available_size = lambda:None
    assert native_snapshot(m,s,a,r,False,{}).unknown == ("request_row",)


def test_transfer_alias_and_lazy_sentinel():
    h = N(mamba_allocator=object(),enable_mamba_extra_buffer=True,
          enable_mamba_extra_buffer_lazy=True)
    req = N(req_pool_idx=1,mamba_pool_idx=torch.tensor(0),
            mamba_ping_pong_track_buffer=torch.tensor([5,-1]))
    slot = N(**vars(req))
    assert native_need(h,req) == (0,0,0)
    for records in ([req],[req,slot],[slot]):
        assert native_held(h,records) == dict(rows={1},main={0},aux={5},mamba={0,5})
    slot.mamba_ping_pong_track_buffer = N(device=N(type="cuda"),tolist=lambda:pytest.fail())
    assert native_held(h,[slot])["mamba"] is None


@pytest.mark.parametrize("n,pages,tail",[(0,0,0),(15,1,1),(16,1,0),(17,2,15)])
def test_extent(n,pages,tail):
    r = N(kv=N(kv_allocated_len=n), cache_protected_len=min(n,8))
    assert kv_extent(r,16) == dict(allocated=n,protected=min(n,8),pages=pages,tail=tail)
    r.cache_protected_len = n+1
    assert kv_extent(r,16) is None


def test_mem_snapshot():
    from sglang.srt.memory.runtime.worker_sessions import WorkerSessions
    m,_,_,_ = fixture()
    w = m.sessions = WorkerSessions(m.gpu)
    w.create("A",instance="new")
    m.host = HostStatePool({0:(2,2)},32,chunk_bytes=32)
    m.cold = {}
    if "A" not in m.gpu.sessions:
        assert mem_held(m,N(get_published_version=lambda sid:0),"A","new")["slots"] == []
        m.gpu.ensure("A")
    m.replicas["A"] = (m.host.allocate("A"),7)
    m.host.allocate("B")
    m.gpu.allocate("A","candidate","txn")
    mem = N(get_published_version=lambda sid:7)
    rows = mem_held(m,mem,"A","new")["slots"]
    assert sorted((role,v) for *_,role,v in rows) == [
        ("candidate",None),("published",7),("replica",7)]
    from sglang.srt.memory.runtime.worker_sessions import UnknownSessionError
    with pytest.raises(UnknownSessionError):
        mem_held(m,mem,"A","old")

    old = m.gpu.published("A")
    m.gpu.unbind_published("A",old)
    def device_slots():
        return [x for x in mem_held(m,mem,"A","new")["slots"] if x[0]=="device"]
    assert ("device",None,old.slot,old.generation,"unbound",None) in device_slots()
    m.gpu.return_slot(old)
    assert len(device_slots()) == 1
    m.gpu.ensure("A")
    current = m.gpu.published("A")
    assert current.slot == old.slot and current.generation > old.generation
    assert ("device",None,current.slot,current.generation,"published",7) in device_slots()


def test_scheduling_counter_failure_does_not_use_physical():
    m,s,a,r = fixture()
    a.rem_mamba_slots = None
    s.req_to_token_pool.mamba_allocator.schedulable_available_size = lambda:None
    assert native_snapshot(m,s,a,r,False,{}).unknown == ("mamba",)

def test_kv_physical_pages_and_row_epoch():
    from sglang.srt.memory.resource.ownership import kv_pages
    h = N(req_to_token=torch.tensor([[0]*6,[12,13,14,15,28,29]]),
          req_generation=torch.tensor([0,3]),free_slots=[])
    r = N(req_pool_idx=1,kv=N(kv_allocated_len=6),cache_protected_len=3)
    assert kv_pages(h,r,4) == dict(row=1,generation=3,protected_pages={3},
                                   tail_pages={3,7},pages={3,7})
    h.free_slots.append(1)
    assert kv_pages(h,r,4) is None
    h.free_slots.clear()
    r.req_pool_idx = 0
    assert kv_pages(h,r,4) is None
    r.req_pool_idx = 1
    h.req_to_token = N(device=N(type="cuda"))
    assert kv_pages(h,r,4) is None
