from types import SimpleNamespace as N
import pytest
from sglang.srt.memory.runtime.state import StatePool
from sglang.srt.memory.runtime.worker_sessions import WorkerSessions
from sglang.srt.memory.mem.residency import ResidencyManager, MigrationPending, SessionError
from sglang.srt.memory.mem.transfer import TransferError
from sglang.srt.memory.scheduler.lru import LRUPolicy


def setup_manager(cls=ResidencyManager, count=1, host=1):
    pool = StatePool({0:(4,)}, max_sessions_per_rank=count,
                     max_inflight_commits_per_rank=1,device="cpu")
    w = WorkerSessions(pool)
    m = cls(w,host*16,lambda _:LRUPolicy())
    w.residency = m
    for sid in "ABC"[:count]:
        w.create(sid,instance=sid+"1")
        if sid not in pool.sessions:
            pool.ensure(sid)
        pool.storage[0][pool.sessions[sid]].fill_(ord(sid))
    s = N(memory=N(get_published_version=lambda _:7,can_evict=lambda _:True))
    def run(action,key,sid="A"):
        return m.migrate(s,sid,action,key,7,instance=sid+"1")
    return m,run


def fault(m):
    original = m.gpu.return_slot
    def once(h):
        m.gpu.return_slot = original
        raise RuntimeError("injected before physical return")
    m.gpu.return_slot = once


def reproduce(cls):
    m,run = setup_manager(cls)
    run("evict","e")
    run("restore","r")
    fault(m)
    for _ in range(2):
        try:
            run("evict","z")
            outcome = "ok"
        except SessionError as e:
            outcome = type(e).__name__
        print(outcome,m.state("A"),len(m.gpu._allocated),len(m.cold),len(m.replicas),len(m.active))

from sglang.srt.memory.mem.receipts import ReceiptResidency


def test_reuse_fault_retry_and_duplicate(monkeypatch):
    m,run = setup_manager(ReceiptResidency)
    run("evict","e")
    run("restore","r")
    assert m.host.used_slots()==1 and m.gpu.storage[0][m.gpu.sessions["A"]].tolist()==[65]*4
    assert not any(x["returned"] for x in m.events if x["migration"]=="r")
    monkeypatch.setattr(m.transfer,"copy_gpu_to_host",lambda *a:pytest.fail("duplicate DMA"))
    fault(m)
    with pytest.raises(MigrationPending):
        run("evict","z")
    assert m.state("A")=="evict_committing" and "A" in m.cold
    assert len(m.gpu._allocated)==1 and not m.events[-1]["returned"]
    assert m.events[-1]["error"]=="RuntimeError"
    result=run("evict","z")
    assert run("evict","z")==result
    assert m.state("A")=="dram_resident" and not m.gpu._allocated
    assert not m.active and not m.replicas
    events=[e for e in m.events if e["migration"]=="z"]
    assert sum(len(e["returned"]) for e in events)==1
    assert events[0]["reused"] and not events[0]["allocated"]
    run("restore","r2")
    assert m.gpu.storage[0][m.gpu.sessions["A"]].tolist()==[65]*4


@pytest.mark.parametrize("settled",[True,False])
@pytest.mark.parametrize("action",["evict","restore"])
def test_copy_failure(settled,action,monkeypatch):
    m,run=setup_manager(ReceiptResidency)
    if action=="restore":
        run("evict","initial")
    before=m._slots()
    def fail(*a):
        raise TransferError("injected",settled=settled)
    with monkeypatch.context() as mp:
        mp.setattr(m.transfer,"copy_gpu_to_host" if action=="evict" else "copy_host_to_gpu",fail)
        if not settled:
            with pytest.raises(MigrationPending):
                run(action,"bad")
            assert m.state("A")=="failed_pending_cleanup" and before < m._slots()
            assert not m.events[-1]["returned"]
        with pytest.raises(SessionError) as error:
            run(action,"bad")
        assert not isinstance(error.value,MigrationPending)
    assert m._slots()==before and not m.active
    assert m.events[-1]["stage"]=="rollback" and len(m.events[-1]["returned"])==1
    with pytest.raises(SessionError):
        run(action,"bad")
    assert m._slots()==before
    run(action,"fresh")
    assert not m.active


def test_reclaim_receipt():
    m,run=setup_manager(ReceiptResidency,3,2)
    for sid in "AB":
        run("evict","e"+sid,sid)
        run("restore","r"+sid,sid)
    assert len(m.replicas)==2
    run("evict","eC","C")
    reserve,copy,commit,release=m.events[-4:]
    assert len(reserve["returned"])==2 and len(reserve["allocated"])==1
    assert not copy["returned"] and not commit["returned"]
    assert release["returned"]==[reserve["source"]]
    assert m.host.used_slots()==1 and set(m.cold)=={"C"}


def test_reuse_rollback():
    m,run=setup_manager(ReceiptResidency)
    run("evict","e")
    run("restore","r")
    before=m._slots()
    replica=m.replicas["A"]
    m._reserve("A","z","evict",7,N(memory=N(get_published_version=lambda _:7,can_evict=lambda _:True)),"A1")
    m._reclaim_replicas()
    assert m._slots()==before
    m._rollback("A","z","A1")
    assert m.replicas["A"]==replica and m._slots()==before and not m.active
    assert not m.events[-1]["returned"]


@pytest.mark.parametrize("reuse",[False,True])
def test_lost_ack_after_physical_return(reuse):
    m,run = setup_manager(ReceiptResidency)
    old=m.gpu.published("A")
    original=m.gpu.return_slot
    def lose_ack(h):
        m.gpu.return_slot=original
        original(h)
        raise RuntimeError("lost ack")
    m.gpu.return_slot=lose_ack
    with pytest.raises(MigrationPending):
        run("evict","lost")
    assert m.state("A")=="evict_committing" and not m.gpu._allocated
    if reuse:
        m.gpu.ensure("B")
        other=m.gpu.published("B")
        assert other.slot==old.slot and other.generation>old.generation
    run("evict","lost")
    assert not m.active and "A" in m.cold
    if reuse:
        assert m.gpu.published("B")==other
    assert sum(len(e["returned"]) for e in m.events)==1


@pytest.mark.parametrize("stage",["commit","release"])
def test_two_workers_mixed_release(monkeypatch,stage):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    import torch
    pairs=[setup_manager(ReceiptResidency) for _ in range(2)]
    barrier=Barrier(2,timeout=5)
    pending=[None,None]
    def gather(out,value,group):
        pending[group]=value
        barrier.wait()
        out[:]=pending
        barrier.wait()
    monkeypatch.setattr(torch.distributed,"all_gather_object",gather)
    if stage=="release":
        fault(pairs[0][0])
        phases=["committed","released"]
    else:
        pool=pairs[0][0].gpu
        original=pool.unbind_published
        def fail_once(*args):
            pool.unbind_published=original
            raise RuntimeError("before commit")
        pool.unbind_published=fail_once
        phases=["copied","committed"]
    def worker(i):
        m,_=pairs[i]
        s=N(ps=N(attn_tp_size=2),attn_tp_cpu_group=i,
            memory=N(get_published_version=lambda _:7,can_evict=lambda _:True))
        return m.migrate(s,"A","evict","same",7,instance="A1")
    with ThreadPoolExecutor(max_workers=2) as ex:
        futures=[ex.submit(worker,i) for i in range(2)]
        for f in futures:
            with pytest.raises(MigrationPending):
                f.result()
        assert [m.active["A"].phase for m,_ in pairs]==phases
        results=list(ex.map(worker,range(2)))
    assert results[0]==results[1]
    for m,_ in pairs:
        assert not m.active and not m.gpu._allocated and "A" in m.cold
        assert sum(len(e["returned"]) for e in m.events)==1
