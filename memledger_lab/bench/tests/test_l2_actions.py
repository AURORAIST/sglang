from types import SimpleNamespace as N
import pytest
from sglang.srt.memory.runtime import features
from sglang.srt.memory.runtime.control import WorkerControl
from sglang.srt.memory.mount import SessionMemory
from sglang.srt.memory.lifecycle.actions import GuardedSessions, begin_batch
from sglang.srt.memory.protocol import SessionError
from sglang.srt.memory.resource.batch_capacity import sample, Phase, check
from test_receipts_r3 import StatePool, WorkerSessions, ReceiptResidency, LRUPolicy


def setup(cls=GuardedSessions):
    p=StatePool({0:(4,)},max_sessions_per_rank=2,max_inflight_commits_per_rank=2,device="cpu")
    w=cls(p)
    m=ReceiptResidency(w,32,lambda _:LRUPolicy())
    w.residency=m
    for sid in "AB":
        w.create(sid,instance=sid+"1")
        if sid not in p.sessions:
            p.ensure(sid)
        p.storage[0][p.sessions[sid]].fill_(ord(sid))
    return w,m


def retire(w,rid):
    w.finalize_release(w.fence("A",rid))


def buffered(w):
    w.begin("A","tx")
    for i in range(2):
        rid=f"memt|A|commit:2|seg{i}"
        w.prepare(rid,"tx",payload=[i,i+1])
        retire(w,rid)


def test_writers():
    w,m=setup()
    a=("A","A1","x")
    b=("B","B1","x")
    s=sample(m,1)
    claims=begin_batch(m,[a,a,b])
    assert len(claims)==2
    assert check([0],[Phase("begin",1,{0:s},{0:claims})]).status=="fits"
    with pytest.raises(SessionError):
        begin_batch(m,[a,("A","A1","y")])
    with pytest.raises(SessionError):
        begin_batch(m,[("A","old","x")])
    assert sample(m,1)==s
    w.begin("A","x")
    w.begin("B","x")
    assert w.transactions["A"].handle!=w.transactions["B"].handle
    assert begin_batch(m,[a])[0].amounts=={}
    with pytest.raises(SessionError):
        w.begin("A","y")
    w.abort("A","x")
    assert "B" in w.transactions
    w.abort("B","x")
    assert sample(m,1)==s


@pytest.mark.parametrize("cls",[WorkerSessions,GuardedSessions])
def test_fault_between_take_and_prepare(cls,monkeypatch):
    w,m=setup(cls)
    old=w.pool.published("A")
    buffered(w)
    monkeypatch.setattr(features,"commit_merge",lambda:True)
    def fail(e):
        raise RuntimeError("before prepare")
    obj=N(runtime=N(worker_sessions=w),_check_merged_payload=lambda n:None,
          _merged_request=SessionMemory._merged_request,publishing=set(),_merged_commit=set(),
          _control=fail,retire=lambda rid:retire(w,rid))
    env=dict(session="A",transaction="tx")
    with pytest.raises(RuntimeError,match="before prepare"):
        SessionMemory.defer_publish(obj,env,None)
    assert not SessionMemory.defer_publish(obj,env,None)
    assert not w.buffered_length("A","tx")
    if cls is WorkerSessions:
        w.publish("A","tx")
        assert w.pool.published("A")!=old
    else:
        with pytest.raises(SessionError,match="not confirmed"):
            w.publish("A","tx")
        assert w.pool.published("A")==old
        w.abort("A","tx")
        assert w.pool.free_slots==2
        w.begin("A","next")
        assert w.transactions["A"].pending_forward is None


def test_merge_and_deferred_release():
    w,m=setup()
    old=w.pool.published("A")
    buffered(w)
    with pytest.raises(SessionError):
        w.publish("A","tx")
    assert w.take_payload("A","tx")==[0,1,1,2]
    rid=SessionMemory._merged_request("A","tx",4).rid
    with pytest.raises(SessionError):
        w.take_payload("A","tx")
    with pytest.raises(SessionError):
        w.prepare("memt|A|commit:4|other","tx")
    with pytest.raises(SessionError):
        w.prepare(rid,"tx",receipt="wrong")
    w.prepare(rid,"tx")
    cand=w.transactions["A"].handle
    w.pool.storage[0][cand.slot].fill_(99)
    w.advance(rid,2)
    assert w.transactions["A"].pending_forward==rid
    assert w.pool.storage[0][old.slot].tolist()==[65]*4
    with pytest.raises(SessionError):
        w.publish("A","tx")
    w.advance(rid,2)
    assert w.transactions["A"].pending_forward is None
    with pytest.raises(RuntimeError):
        w.advance(rid,1)
    ids=w.fence("A",rid)
    assert w.pool._leases[cand]==1
    with pytest.raises(SessionError):
        w.publish("A","tx")
    w.finalize_release(ids)
    w.finalize_release(ids)
    assert not w.pool._leases
    w.publish("A","tx")
    assert w.pool.published("A").slot==cand.slot
    assert w.pool.storage[0][w.pool.sessions["A"]].tolist()==[99]*4
    assert old in w.deferred_slots["A"] and w.pool.free_slots==1
    with pytest.raises(SessionError):
        w.publish("A","tx")
    w.release_deferred("A")
    w.release_deferred("A")
    assert w.pool.free_slots==2 and w.pool.published("B").owner=="B"


def test_aborted_partial():
    w,m=setup()
    buffered(w)
    w.take_payload("A","tx")
    rid=w.transactions["A"].pending_forward
    w.prepare(rid,"tx")
    w.advance(rid,1)
    retire(w,rid)
    with pytest.raises(SessionError):
        w.publish("A","tx")
    w.abort("A","tx")
    with pytest.raises(SessionError):
        w.abort("A","tx")
    assert w.pool.free_slots==2 and not w.pool._leases


@pytest.mark.parametrize("fail_at",[1,2])
def test_retire_barriers(fail_at):
    w,m=setup()
    w.begin("A","tx")
    rid="memt|A|commit:2|c"
    w.prepare(rid,"tx")
    h=w.requests[rid].lease.handle
    calls=[]
    def sync():
        calls.append("sync")
        if len(calls)==fail_at:
            raise RuntimeError("barrier")
    control=N(sessions=w,scheduler=N(forward_stream=N(synchronize=sync)))
    with pytest.raises(RuntimeError):
        WorkerControl._retire(control,"A",rid)
    assert rid in w.retiring and w.pool._leases[h]==1
    with pytest.raises(SessionError):
        w.abort("A","tx")
    WorkerControl._retire(control,"A",rid)
    WorkerControl._retire(control,"A",rid)
    assert not w.retiring and not w.pool._leases
    w.abort("A","tx")
    assert w.pool.free_slots==2


def test_failed_begin_copy(monkeypatch):
    w,m=setup()
    s=sample(m,1)
    def fail(*args):
        raise RuntimeError("copy")
    monkeypatch.setattr(w,"_copy",fail)
    with pytest.raises(RuntimeError):
        w.begin("A","tx")
    assert not w.transactions and sample(m,1)==s


def test_guarded_publish_checks_version_before_mutating_transaction():
    worker, _ = setup()
    worker.begin("A", "tx", base_version=3)
    with pytest.raises(SessionError, match="stale"):
        worker.publish("A", "tx", current_version=4)
    assert worker.transaction("A", "tx").base_version == 3
