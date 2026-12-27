from types import SimpleNamespace as N
from test_native_g1 import holder,pages,request
from test_l2_actions import setup
from sglang.srt.session.streaming_session import StreamingSession,SessionSlot
from sglang.srt.memory.mount import SessionMemory
from sglang.srt.memory.control import _run_audit_control


def build(mode="lazy"):
    w,m=setup()
    h=holder(mode,4,12)
    k=pages(4)
    cache=StreamingSession(N(req_to_token_pool=h,token_to_kv_pool_allocator=k,page_size=16))
    s=N(tree_cache=cache,ps=N(pp_size=1),waiting_queue=[],abort_request=lambda req:None)
    s.memory=SessionMemory(s,N(worker_sessions=w))
    for sid in "AB":
        s.memory._adopt(sid)
    return s,w,h,k,cache


def install(env,sid,version,kind="slots",prefix=None):
    s,w,h,k,c=env
    r=request()
    assert h.alloc([r]) is not None
    idx=k.alloc(16)
    assert idx is not None
    h.req_to_token[r.req_pool_idx,:16]=idx
    r.kv.kv_allocated_len=r.kv_committed_len=16
    r.last_node=r.swa_uuid_for_lock=None
    r.mamba_last_track_seqlen=r.mamba_branching_seqlen=None
    r.mamba_next_track_idx=getattr(r,"mamba_next_track_idx",None)
    slot=SessionSlot(memory_version=version,prefix_token_ids=prefix)
    slot.save_from_req(r,True)
    getattr(c,kind)[sid]=slot
    return slot


def free(env):
    _,_,h,k,_=env
    return h.available_size(),k.available_size(),h.mamba_allocator.available_size()


def query(sid="A",tokens=tuple(range(16))):
    return N(session=N(session_id=sid,owns_streaming_request=lambda req:True),
             to_finish=None,origin_input_ids=tokens,req_pool_idx=None)


def msg(action,version,instance="A1"):
    return dict(action="publish_"+action,session="A",instance=instance,version=version)
import pytest
from sglang.srt.memory.protocol import SessionError
from sglang.srt.memory.lifecycle.prefix import VersionBarrier,fanout


def barrier(env,peer=False):
    s,w,_,_,_=env
    if peer:
        s.memory.versions.pop("A",None)
    return VersionBarrier(s,w.instances.get)


@pytest.mark.parametrize("mode",["main","lazy","double"])
def test_same_prefix_then_publish(mode):
    e=build(mode)
    s,w,h,k,c=e
    start=free(e)
    other=install(e,"B",0)
    baseline=free(e)
    old=install(e,"A",0)
    assert c.find_active_slot(query()) is old
    live=free(e)
    s.memory.note_publish("A")
    assert free(e)==live and old.memory_version==0
    barrier(e).apply(msg("confirm",1))
    assert c.find_active_slot(query()) is None
    assert free(e)==baseline and c.find_active_slot(query("B")) is other
    assert not c.discard_slot("A")
    c.discard_slot("B")
    assert free(e)==start


@pytest.mark.parametrize("version,prefix,hit",[(1,tuple(range(16)),True),
                                              (1,(90,)*16,False),(2,tuple(range(16)),False)])
def test_promotion(version,prefix,hit):
    e=build()
    s,w,h,k,c=e
    start=free(e)
    install(e,"A",0)
    warmed=install(e,"A",version,"shadow_slots",prefix)
    assert c.find_active_slot(query()) is not warmed
    s.memory.note_publish("A")
    barrier(e).apply(msg("confirm",1))
    actual=c.find_active_slot(query())
    assert (actual is warmed)==hit
    if hit:
        assert free(e)==(3,48,10)
        c.discard_slot("A")
    assert free(e)==start


def test_abort_preserves_published():
    e=build()
    s,w,h,k,c=e
    old=install(e,"A",0)
    baseline=free(e)
    w.begin("A","tx")
    install(e,"A",1,"shadow_slots",tuple(range(16)))
    install(e,"A",0,"commit_slots")
    w.abort("A","tx")
    s.memory.after_control(dict(action="abort",session="A"),True)
    assert free(e)==baseline and c.find_active_slot(query()) is old
    assert not c.commit_slots and not c.shadow_slots


@pytest.mark.parametrize("guarded",[False,True])
def test_duplicate_echo(guarded):
    e=build()
    s,w,h,k,c=e
    b=barrier(e,True)
    b.apply(msg("echo",1))
    install(e,"A",2,"shadow_slots",tuple(range(16)))
    before=free(e)
    if guarded:
        b.apply(msg("echo",1))
    else:
        _run_audit_control(s,msg("echo",1))
    assert ("A" in c.shadow_slots)==guarded
    print("C2 duplicate",guarded,before,free(e))
    assert free(e)==(before if guarded else (4,64,12))


@pytest.mark.parametrize("guarded",[False,True])
def test_late_confirm(guarded):
    e=build()
    s=e[0]
    b=barrier(e)
    s.memory.note_publish("A")
    b.apply(msg("confirm",1))
    s.memory.note_publish("A")
    if guarded:
        with pytest.raises(SessionError):
            b.apply(msg("confirm",1))
    else:
        _run_audit_control(s,msg("confirm",1))
    print("C2 late-confirm",guarded,"A" in s.memory.invalidation_pending)
    assert ("A" in s.memory.invalidation_pending)==guarded


def test_recreate():
    e=build()
    s,w,h,k,c=e
    b=barrier(e)
    install(e,"A",0)
    c.discard_slot("A")
    s.memory._forget_session("A")
    w.reset("A",close=True)
    w.create("A",instance="A2")
    s.memory._adopt("A")
    s.memory.note_publish("A")
    fresh=install(e,"A",1)
    with pytest.raises(SessionError):
        b.apply(msg("confirm",1,"A1"))
    with pytest.raises(SessionError):
        b.apply(msg("echo",2,"A1"))
    assert "A" in s.memory.invalidation_pending
    b.apply(msg("confirm",1,"A2"))
    assert c.find_active_slot(query()) is fresh


def test_two_peers_and_delayed():
    e,x,y=build(),build(),build()
    owner,p,q=barrier(e),barrier(x,True),barrier(y,True)
    for peer in (x,y):
        install(peer,"A",0)
    e[0].memory.note_publish("A")
    y[1].instances["A"]="A2"
    with pytest.raises(SessionError):
        fanout(owner,[p,q],"A","A1",1)
    assert "A" in e[0].memory.invalidation_pending
    y[1].instances["A"]="A1"
    fanout(owner,[p,q],"A","A1",1)
    assert "A" not in e[0].memory.invalidation_pending
    for peer in (x,y):
        assert peer[4].find_active_slot(query()) is None
        assert free(peer)==(4,64,12)
    with pytest.raises(SessionError):
        p.apply(msg("echo",0))


def test_failure_after_stamp(monkeypatch):
    from sglang.srt.memory import control
    e=build()
    p=barrier(e,True)
    def fail(*args):
        raise RuntimeError("injected fence failure")
    monkeypatch.setattr(control,"_fence_session_requests",fail)
    with pytest.raises(RuntimeError):
        p.apply(msg("echo",1))
    assert e[0].memory.get_published_version("A")==1
    with pytest.raises(SessionError,match="Uncertain"):
        p.apply(msg("echo",1))


@pytest.mark.parametrize("missing",["version","instance"])
def test_missing(missing):
    e=build()
    e[0].memory.note_publish("A")
    env=msg("confirm",1)
    del env[missing]
    with pytest.raises(SessionError):
        barrier(e).apply(env)
    assert "A" in e[0].memory.invalidation_pending


def test_retry_only_fence(monkeypatch):
    from sglang.srt.memory import control
    from sglang.srt.memory.lifecycle.prefix import prefix_action
    e=build()
    p=barrier(e,True)
    with monkeypatch.context() as mp:
        def fail(*args):
            raise RuntimeError("fence")
        mp.setattr(control,"_fence_session_requests",fail)
        with pytest.raises(RuntimeError):
            p.apply(msg("echo",1))
        with pytest.raises(RuntimeError):
            p.reconcile_fence("A","A1",1)
    assert prefix_action(p,"A","A1",1,native_hit=True,complete_history=True)=="wait"
    with pytest.raises(SessionError):
        p.reconcile_fence("A","A1",2)
    install(e,"A",2,"shadow_slots",tuple(range(16)))
    before=free(e)
    assert p.reconcile_fence("A","A1",1)["version"]==1
    assert p.apply(msg("echo",1))["fenced"]==[]
    assert free(e)==before and "A" in e[4].shadow_slots


@pytest.mark.parametrize("history,action",[(True,"rebuild"),(None,"history_required"),(False,"history_required")])
def test_history(history,action):
    from sglang.srt.memory.lifecycle.prefix import prefix_action
    e=build()
    b=barrier(e)
    install(e,"A",0)
    e[0].memory.note_publish("A")
    def decide(v,hit):
        return prefix_action(b,"A","A1",v,native_hit=hit,complete_history=history)
    assert decide(1,True)=="wait"
    b.apply(msg("confirm",1))
    assert decide(0,True)=="reject_version"
    assert decide(1,None)=="unknown"
    assert decide(1,e[4].find_active_slot(query()) is not None)==action
    install(e,"A",1)
    assert decide(1,e[4].find_active_slot(query()) is not None)=="reuse"
