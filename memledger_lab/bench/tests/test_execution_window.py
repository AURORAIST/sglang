"""Contracts only. No synthetic performance experiment or capacity grant."""
from types import SimpleNamespace
import pytest

from sglang.srt.memory.scheduler.service_plan import ExecutionCost, ExecutionWindow, TerminalDelivery
from sglang.srt.memory.runtime.service import SessionService
from sglang.srt.memory.runtime.control import WorkerControl


@pytest.mark.parametrize("key,value", [("query",0),("query",True),("query",513),("commit",-1),("commit",12.0)])
def test_invalid_quantum(key,value):
    with pytest.raises(ValueError):
        ExecutionWindow(**{key:value})


def test_native_quantum_safety():
    w=ExecutionWindow()
    for n in range(1,8193):
        def bound(write=False,existing=None,merged=False,page=1,capacity=8192):
            return w.bound(write=write,merged=merged,existing=existing,remaining=n,
                           page=page,step_capacity=capacity)
        assert bound(True,128,True) == (128 if n<=256 else w.commit)
        assert bound(True,128,False)==128 and bound(True,64,True)==64
        assert bound(True,128,True,capacity=256)==128
        assert bound(existing=64)==64 and bound(page=256) is None
        q=bound()
        if n<=w.query:
            assert q is None
        else:
            assert 0<q<=w.query and q%128==0 and (n+q-1)//q==(n+w.query-1)//w.query


def test_only_native_pressure_can_reclaim():
    strict=ExecutionWindow(pressure_only=True,shared_only=True)
    for reason in (None,"decode_first","advance_stream","request_limit","other"):
        assert not strict.allow_reclaim(reason)
    for reason in ("request_rows","no_token"):
        assert strict.allow_reclaim(reason)
    with pytest.raises(ValueError):
        ExecutionWindow(pressure_only=1)


@pytest.mark.parametrize("remaining,bound,expected", [
    (763, 512, None),   # 128+512+123 costs 194.2ms > 512+251 187.6ms
    (641, 512, None),
    (640, 512, 128),
    (600, 512, 128),
    (513, 512, 128),
    (512, 512, None),
    (400, 512, None),
    (256, 512, None),
    (130, 512, None),
    (128, 512, None),
    (1025, 512, 128),   # graph-first tie 237.8ms, earlier boundary
])
def test_continuation_limit_uses_measured_graph_cost(remaining, bound, expected):
    window = ExecutionWindow()
    assert window.continuation_limit(remaining, bound=bound) == expected


def test_continuation_limit_rejects_mixed_or_unaligned_bound():
    window = ExecutionWindow()
    assert window.continuation_limit(763, bound=512, mixed=True) is None
    assert window.continuation_limit(763, bound=512, graph_allowed=False) is None
    assert window.continuation_limit(763, bound=500) is None
    assert window.continuation_limit(763, bound=512, align=256) is None
    assert window.continuation_limit(600, bound=512, align=64) == 128
    assert window.continuation_limit(True, bound=512) is None


def test_execution_cost_separates_graph_and_eager():
    cost = ExecutionCost()
    assert cost.commit(128) == ExecutionCost.Quote("commit", 128, "graph", True, 50.2)
    assert cost.commit(129) == ExecutionCost.Quote("commit", 129, "eager", False, 93.8)
    assert cost.commit(512).ms == 93.8
    assert cost.commit(256).path == "eager"
    assert cost.query(128) == ExecutionCost.Quote("query", 128, "graph", True, 28.8)
    assert cost.query(129) == ExecutionCost.Quote("query", 129, "eager", False, 72.6)
    assert cost.mixed(200) == ExecutionCost.Quote("mixed", 200, "eager", False, 95.0)
    assert cost.commit(128, graph_allowed=False).path == "eager"
    assert cost.commit(200, graph_max=256).path == "graph"
    assert cost.commit(257, graph_max=256).path == "eager"


def test_execution_cost_uses_unified_action_cost_for_quotes():
    cost = ExecutionCost()
    assert cost.actions.predict("commit_graph") == pytest.approx(0.0502)
    assert cost.actions.predict("mixed_eager") == pytest.approx(0.095)
    before = cost.commit(512).ms
    cost.observe("commit", 512, 0.080)
    assert cost.commit(512).ms < before
    assert cost.commit(128).ms == 50.2


def test_execution_cost_commit_plans_use_measured_points():
    cost = ExecutionCost()
    default = cost.commit_plan(763, bound=512)
    assert default.chunks == (512, 251)
    assert default.cost_ms == pytest.approx(93.8 + 93.8)
    graph_first = cost.commit_plan(763, bound=512, first=128)
    assert graph_first.chunks == (128, 512, 123)
    assert graph_first.cost_ms == pytest.approx(50.2 + 93.8 + 50.2)
    assert graph_first.cost_ms > default.cost_ms

    tie = cost.commit_plan(600, bound=512, first=128)
    assert tie.chunks == (128, 472)
    assert tie.cost_ms == pytest.approx(cost.commit_plan(600, bound=512).cost_ms)


def test_tail_order_is_age_guard_independent_of_predictions():
    from sglang.srt.memory.scheduler.tail_preview import TailPreview
    p = SimpleNamespace(
        last_token={},
        arrival={"live": 0.8},
        is_commit=lambda _: False,
        action_tokens=lambda _: 1,
    )
    planner = SimpleNamespace(p=p, packed=None, decode=None)
    head = SimpleNamespace(
        req=SimpleNamespace(rid="head"),
        arrival=0.1,
        service=0.0,
        charge=0.0,
        commit=False,
        decoding=False,
    )
    live = [SimpleNamespace(rid="live")]
    # h=0.9, max(active)=0.2 -> Extend-first; changing E/D does not flip it.
    for extend, decode in ((0.01, 0.5), (0.5, 0.01)):
        planner.packed = lambda batch, cost=extend: cost
        planner.decode = lambda width, cost=decode: cost
        preview = TailPreview(planner, last_forward_was_extend=False)
        winner, score = preview.compare([head], live, (), 1.0, allow_decode=True)
        assert winner is head and score["order"] == "extend_first"
        assert score["extend_ms"] == extend * 1000
        assert score["decode_ms"] == decode * 1000
    # h=0.5, max(active)=0.9 -> Decode-first even when Extend is cheaper.
    p.arrival["live"] = 0.1
    head = SimpleNamespace(
        req=SimpleNamespace(rid="head"),
        arrival=0.5,
        service=0.0,
        charge=0.0,
        commit=False,
        decoding=False,
    )
    for extend, decode in ((0.01, 0.5), (0.5, 0.01)):
        planner.packed = lambda batch, cost=extend: cost
        planner.decode = lambda width, cost=decode: cost
        preview = TailPreview(planner, last_forward_was_extend=False)
        winner, score = preview.compare([head], live, (), 1.0, allow_decode=True)
        assert winner is None and score["order"] == "decode_first"


def test_prepare_guard_never_uses_stale_or_queued_work():
    window=ExecutionWindow(prepare_guard=True)
    ready={"a":1.0}
    records={"a":SimpleNamespace(request=SimpleNamespace(operation="query"))}
    assert window.preparing(ready,records,[],1.001)==("a",1.0)
    assert window.preparing(ready,records,[],1.005) is None
    assert window.preparing(ready,records,[],.999) is None
    assert window.preparing(ready,{},[],1.001) is None
    assert window.preparing(ready,records,[SimpleNamespace(rid="a")],1.001) is None
    assert ExecutionWindow().preparing(ready,records,[],1.001) is None
    records["a"].request.operation="commit"
    assert window.preparing(ready,records,[],1.001) is None


def test_no_split_without_a_decoding_peer():
    shared=ExecutionWindow(pressure_only=True,shared_only=True)
    args=dict(write=False,merged=False,existing=None,remaining=4097,page=1,step_capacity=8192)
    assert shared.bound(**args) is None
    assert shared.bound(**args,decoding=True)==1408
    assert shared.bound(**{**args,"write":True,"merged":True,"existing":128})==512



def _boot(monkeypatch, *, mode=None, legacy=False, **changes):
    from sglang.srt.memory.scheduler.service_plan import ServicePlanner
    for k in ("MEMT_TAIL_EXECUTION_WINDOW","MEMT_EXPERIMENT_RETRY_SLOT","MEMT_EXPERIMENT_TERMINAL_HANDOFF"):
        monkeypatch.delenv(k,raising=False)
    if mode is not None:monkeypatch.setenv("MEMT_TAIL_EXECUTION_WINDOW",mode)
    if legacy:monkeypatch.setenv("MEMT_EXPERIMENT_TERMINAL_HANDOFF","1")
    attrs=dict(ps=SimpleNamespace(attn_tp_size=1),enable_overlap=False,enable_lora=False,
               memory=SimpleNamespace(retain_kv=True),enable_hicache_storage=False,
               server_args=SimpleNamespace(chunked_prefill_size=-1))
    attrs.update(changes)
    p=ServicePlanner(SimpleNamespace(params=SimpleNamespace(objective="tail")))
    for key in ("EXECUTION_WINDOW", "PREPARED_INGRESS", "KV_PRESSURE_ONLY", "INLINE_RETIREMENT", "RETRY_SLOT_CONFLICT"):
        monkeypatch.delenv("MEMT_" + key, raising=False)
    if mode is None:
        monkeypatch.setenv("MEMT_EXECUTION_WINDOW", "1")
    if mode != "0":
        for name in ("KV_PRESSURE_ONLY", "INLINE_RETIREMENT", "RETRY_SLOT_CONFLICT"):
            monkeypatch.setenv("MEMT_" + name, "1")
        if "MEMT_TAIL_PREPARED_INGRESS" not in __import__("os").environ:
            monkeypatch.setenv("MEMT_PREPARED_INGRESS", "1")
    terminal=p.bind_runtime(SimpleNamespace(**attrs))
    return p,terminal


def test_ordinary_service_needs_no_lab_hook(monkeypatch):
    p,t=_boot(monkeypatch)
    assert p.retry_slot_conflict and t is p.delivery and t.enabled and t.inline_retirement
    assert p.execution_window==ExecutionWindow(pressure_only=True,shared_only=True,prepare_guard=True)
    assert p.execution_window.allow_reclaim(None) is False
    assert p.prepared_ingress is True
    assert p.runtime_policy()["window"]["commit"]==512
    assert p.runtime_policy()["inline"] is True


def test_action_tokens_follow_native_span():
    from sglang.srt.memory.scheduler.vdq import VdqScheduler
    planner=VdqScheduler.__new__(VdqScheduler)
    req=SimpleNamespace(origin_input_ids=list(range(4096)),
                        full_untruncated_fill_ids=list(range(4096)),
                        prefix_indices=list(range(3584)),
                        extend_range=SimpleNamespace(start=3584,end=4096),
                        chunk_tokens_limit=None)
    assert planner.action_tokens(req)==512
    req.extend_range=None
    req.chunk_tokens_limit=128
    assert planner.action_tokens(req)==128
    req.full_untruncated_fill_ids=None
    req.prefix_indices=None
    assert planner.action_tokens(req)==128


def test_receive_uses_one_native_handoff(monkeypatch):
    import sglang.srt.memory.scheduler.service_plan as sp
    monkeypatch.setenv("MEMT_TAIL_PREPARED_INGRESS","1")
    p,_=_boot(monkeypatch)
    assert p.prepared_ingress
    calls=[]
    req=SimpleNamespace(rid="query")
    q=[]
    polls=iter([True,False,True])
    def poll(timeout):
        calls.append(timeout)
        return next(polls)
    receiver=SimpleNamespace(scripted_scheduler_hook=None,input_blocker=None,recv_skipper=None,
        max_recv_per_poll=-1,recv_from_tokenizer=SimpleNamespace(poll=poll),recv_requests=lambda:[req])
    rec=SimpleNamespace(request=SimpleNamespace(operation="query"))
    runtime=SimpleNamespace(worker_sessions=SimpleNamespace(requests={req.rid:rec}))
    s=SimpleNamespace(request_receiver=receiver,waiting_queue=q,chunked_req=object(),
        memory=SimpleNamespace(runtime=runtime),gracefully_exit=False,_engine_paused=False,
        process_input_requests=q.extend)
    monkeypatch.setattr(sp,"monotonic_ns",lambda:1_001_000_000)
    p.prepared_at(req.rid,1.)
    owner=s.chunked_req
    p.receive_prepared(s)
    p.receive_prepared(s)
    assert calls==[3] and q==[req] and s.chunked_req is owner
    assert p.counters["prepared_enqueued"]==1
    q.clear()
    p.prepared_at(req.rid,1.)
    p.receive_prepared(s)
    assert calls==[3,3] and not q and p.receive_pending
    p.receive_prepared(s)
    assert calls==[3,3,3] and q==[req] and not p.receive_pending
    q.clear()
    for field in ("complete","inactive"):
        p.prepared_at(req.rid,1.)
        if field=="complete":rec.complete=True
        else:rec.complete=False;s.chunked_req=None
        p.receive_prepared(s)
    assert calls==[3,3,3] and not q


@pytest.mark.parametrize("flags",[{"tp_size":2},{"pp_size":2},{"dp_size":2},{"enable_dp_attention":True}])
def test_ingress_excludes_distributed_receivers(monkeypatch,flags):
    monkeypatch.setenv("MEMT_TAIL_PREPARED_INGRESS","1")
    p,_=_boot(monkeypatch,server_args=SimpleNamespace(chunked_prefill_size=-1,**flags))
    assert not p.prepared_ingress


def test_prepared_yield_is_one_shot(monkeypatch):
    import sglang.srt.memory.scheduler.service_plan as sp
    monkeypatch.setattr(sp,"monotonic_ns",lambda:1_001_000_000)
    monkeypatch.setenv("MEMT_TAIL_PREPARED_INGRESS", "1")
    p,_=_boot(monkeypatch)
    req=SimpleNamespace(rid="query")
    record=SimpleNamespace(request=SimpleNamespace(operation="query"),complete=False)
    scheduler=SimpleNamespace(waiting_queue=[],memory=SimpleNamespace(
        runtime=SimpleNamespace(worker_sessions=SimpleNamespace(requests={"query":record}))))
    p.prepared_at("query",1.0)
    assert not p.defer_for_prepared(scheduler)
    scheduler.waiting_queue.append(SimpleNamespace(rid="other"))
    scheduler.chunked_req=object()
    assert not p.defer_for_prepared(scheduler)
    scheduler.chunked_req=None
    assert p.defer_for_prepared(scheduler)
    assert not p.defer_for_prepared(scheduler)
    scheduler.waiting_queue.append(req)
    assert not p.defer_for_prepared(scheduler)
    scheduler.waiting_queue.clear();record.complete=True
    assert not p.defer_for_prepared(scheduler)


def test_invalid_ingress_mode(monkeypatch):
    monkeypatch.setenv("MEMT_TAIL_PREPARED_INGRESS","maybe")
    with pytest.raises(ValueError):_boot(monkeypatch)


def test_reclaim_is_independent_of_l2_switch(monkeypatch):
    p,_=_boot(monkeypatch)
    policy=p.execution_window
    for window in (policy,None,policy,None):
        p.execution_window=window
        assert p.runtime_policy()["kv_pressure_only"]
        assert not p.allow_kv_reclaim(None) and not p.allow_kv_reclaim("decode")
        assert p.allow_kv_reclaim("no_token") and p.allow_kv_reclaim("request_rows")


def test_no_tail_policy_preserves_native_reclaim(monkeypatch):
    p,_=_boot(monkeypatch,mode="0")
    assert not p.runtime_policy()["kv_pressure_only"] and p.allow_kv_reclaim(None)


def test_explicit_control_does_not_inherit_treatment(monkeypatch):
    p,t=_boot(monkeypatch,mode="0",legacy=True)
    assert p.execution_window is None and t is not None and not t.inline_retirement and not p.retry_slot_conflict
    p,t=_boot(monkeypatch,mode="0")
    assert p.execution_window is None and t is None
    with pytest.raises(ValueError):_boot(monkeypatch,mode="on")


@pytest.mark.parametrize("flags",[
    {"ps":SimpleNamespace(attn_tp_size=2)},{"enable_overlap":True},
    {"memory":SimpleNamespace(retain_kv=False)},{"enable_lora":True},
    {"enable_hicache_storage":True},{"server_args":SimpleNamespace(chunked_prefill_size=4096)}])
def test_unsupported_settings_keep_native_behavior(monkeypatch,flags):
    p,t=_boot(monkeypatch,**flags)
    assert not p.retry_slot_conflict and t is None and p.execution_window is None


@pytest.mark.parametrize("tile,page,expect", [(128,1,128),(128,16,128),(64,1,64),(96,32,32),(0,1,128)])
def test_deterministic_first_split(tile,page,expect):
    from sglang.srt.memory.runtime.features import tail_alignment
    a=tail_alignment(4096,backend="triton",explicit=False,tile=tile,page=page,window=True)
    assert a==expect and 128 % a==0
    if tile:assert tile % a==0 and tile % page==0


@pytest.mark.parametrize("backend,explicit,native,page,chunk", [
    ("triton",True,4096,1,None),("flashinfer",False,4096,1,None),
    ("triton",True,0,1,None),("triton",False,4096,256,None),("triton",True,128,1,64)])
def test_deterministic_incompatible_configuration(backend,explicit,native,page,chunk):
    from sglang.srt.memory.runtime.features import tail_alignment
    with pytest.raises(ValueError):
        tail_alignment(native,backend=backend,explicit=explicit,tile=128,page=page,window=True,chunk=chunk)


def test_no_bound_keeps_native_alignment():
    from sglang.srt.memory.runtime.features import tail_alignment
    for native in (4096,None):
        assert tail_alignment(native,backend="triton",explicit=False,tile=0,page=1,window=False)==native


def test_fence_cannot_retire_another_owner():
    match=SessionService._retired_with_fence
    good=dict(instance="instance",request_id="query",session="conversation",kv={"inflight":False})
    def validate(**kwargs):
        return match({"native_retirement":{**good,**kwargs}},"conversation","instance","query")
    assert validate()==good
    for field in ("instance","request_id","session"):
        assert validate(**{field:"stale"}) is None
    for kv in (None,{},{"inflight":0},{"inflight":True},{"inflight":False,"history_lost":True}):
        assert validate(kv=kv) is None


def test_merged_retirement_must_observe_native_state():
    session="conversation"
    instance="current"
    rid="query"
    terminal=TerminalDelivery()
    terminal.inline_retirement=True
    terminal.progress(session,instance,rid,1,False,1000,1200)
    terminal.progress(session,instance,rid,2,True,1300,1500)
    env=dict(action="fence",session=session,request_id=rid,instance=instance,outcome="completed")
    calls=[]
    kv={"inflight":True}
    def status(envelope):
        calls.append(envelope)
        return {"kv":dict(kv)}
    worker=SimpleNamespace(runtime=SimpleNamespace(kv_sessions={session}),
        sessions=SimpleNamespace(instances={session:instance}),_status=status)
    result={}
    for change in ({"instance":"old"},{"request_id":"other"},{"outcome":"aborted"}):
        WorkerControl._include_retirement(worker,{**env,**change},result,terminal)
    assert not result and not calls
    WorkerControl._include_retirement(worker,env,result,terminal)
    assert not result and len(calls)==1 and session in terminal.pending
    kv["inflight"]=False
    WorkerControl._include_retirement(worker,env,result,terminal)
    assert len(calls)==2 and result["native_retirement"]["kv"]["inflight"] is False
    terminal.control_done(env,result,1600)
    assert not terminal.pending and terminal.counts["inline_retirement"]==1


def test_separate_status_persists_until_false():
    t=TerminalDelivery()
    t.inline_retirement=True
    t.progress('s','v','q',1,False,1,2)
    t.progress('s','v','q',2,True,3,4)
    env=dict(session="s",instance="v",request_id="q",action="fence",outcome="completed")
    t.control_done(env,{},5)
    assert t.pending["s"][-1]["status"] is None
    for inflight in (True,None,0):
        t.control_done(dict(env,action="status"),{"kv":{"inflight":inflight}},6)
        assert "s" in t.pending
    t.control_done(dict(env,action="status"),{"kv":{"inflight":False}},8)
    assert not t.pending and t.counts["inline_retirement"]==0

def test_ingress_expiry_and_parallel_hints(monkeypatch):
    import sglang.srt.memory.scheduler.service_plan as sp
    p,_=_boot(monkeypatch)
    stamp=[1_002_700_000]
    monkeypatch.setattr(sp,"monotonic_ns",lambda:stamp[0])
    records={k:SimpleNamespace(request=SimpleNamespace(operation="query")) for k in ("a","b")}
    polls=[]
    rx=SimpleNamespace(scripted_scheduler_hook=None,input_blocker=None,recv_skipper=None,
        max_recv_per_poll=-1,recv_from_tokenizer=SimpleNamespace(poll=lambda timeout:polls.append(timeout) or True),
        recv_requests=lambda:[SimpleNamespace(rid="a")])
    q=[SimpleNamespace(rid="other")]
    s=SimpleNamespace(memory=SimpleNamespace(runtime=SimpleNamespace(
        worker_sessions=SimpleNamespace(requests=records))),waiting_queue=q,chunked_req=None,
        request_receiver=rx,gracefully_exit=False,_engine_paused=False,process_input_requests=q.extend)
    for k in records:p.prepared_at(k,1.)
    p.receive_prepared(s)
    assert polls==[1] and p.receive_pending and q[-1].rid=="a"
    stamp[0]=1_004_000_000
    assert not p.defer_for_prepared(s)
    p.receive_prepared(s)
    assert polls==[1] and not p.receive_pending and p.prepared["b"]==1.
    assert not p.counters["prepared_yields"]


def test_quote_separates_control_queue_and_execution(monkeypatch):
    p,_=_boot(monkeypatch)
    p.p.action_tokens=lambda r:40
    p.p.is_commit=lambda r:False
    req=SimpleNamespace(rid="a")
    head=SimpleNamespace(req=req)
    p.prepared_at("a",1.,enqueued_ns=970_000_000)
    p.native_entry("a",1.017)
    p.native_entry("a",1.02)
    def quote(dec):
        return p.execution_window_quote(head,[req],1.02,.1,.015,decode_first=dec)
    first=quote(False)
    assert first["rpc_to_prepare_s"]==pytest.approx(.03)
    assert first["prepare_to_native_s"]==pytest.approx(.017)
    assert first["native_to_choice_s"]==pytest.approx(.003)
    assert first["rpc_to_action_s"]==pytest.approx(.15)
    assert quote(True)["rpc_to_action_s"]==pytest.approx(.165)
    assert first["proposed_tokens"]==40
    p.forget("a")
    assert "native_to_choice_s" not in quote(False)
    p.prepared_at("a",1.,enqueued_ns=1_000_000_001)
    p.native_entry("a",1.017)
    assert "rpc_to_action_s" not in quote(False)


def test_ingress_latches_are_bounded(monkeypatch):
    p,_=_boot(monkeypatch)
    for n in range(8200):
        p.prepared_at(n,1.)
        p.prepared_yielded.add(n)
    assert len(p.window_times)==len(p.prepared)==len(p.prepared_yielded)==8192
    assert 0 not in p.window_times and 0 not in p.prepared_yielded


def test_native_prefix_preview_does_not_restore_or_discard():
    from sglang.srt.session.streaming_session import StreamingSession
    session=SimpleNamespace(session_id="s",owns_streaming_request=lambda req:True)
    req=SimpleNamespace(session=session,origin_input_ids=[1,2,3,4],output_ids=[],to_finish=None)
    slot=SimpleNamespace(is_holding_kv=True,kv_committed_len=4,prefix_token_ids=None,
        memory_version=2,req_pool_idx=0,cache_protected_len=0)
    cache=SimpleNamespace(slots={"s":slot},memory_versions={"s":2})
    def peek():return StreamingSession.peek_query_prefix_len(cache,req)
    assert peek()==3
    slot.prefix_token_ids=(1,2)
    assert peek()==2
    slot.prefix_token_ids=(1,5)
    assert peek() is None and cache.slots["s"] is slot
    slot.prefix_token_ids=None
    cache.memory_versions["s"]=3
    assert peek() is None and slot.kv_committed_len==4
    req.to_finish=object()
    assert peek() is None and req.session is session
    req.to_finish=None
    cache.slots.clear()
    assert peek()==0


def test_preview_only_adjusts_the_new_member(monkeypatch):
    p,_=_boot(monkeypatch)
    p.p.is_commit=lambda r:r.rid=="c"
    p.p.action_tokens=lambda r:128 if r.rid=="c" else 212
    p.preview_prefix=lambda r:101
    c=SimpleNamespace(rid="c")
    q=SimpleNamespace(rid="q",origin_input_ids=range(212))
    v=p.execution_window_quote(SimpleNamespace(req=q),[c,q],10.,.082,.017,decode_first=False)
    assert v["before_preview_tokens"]==340 and v["proposed_tokens"]==239
    assert v["action_finish_s"]==.082


@pytest.mark.parametrize("delay,want",[(400000,[3,2]),(2400000,[3]),(3500000,[3])])
def test_retry_spends_only_remaining_budget(monkeypatch,delay,want):
    import sglang.srt.memory.scheduler.service_plan as sp
    p,_=_boot(monkeypatch)
    assert not p.receive_retry
    p.receive_retry=True
    stamp=[1_000_100_000]
    monkeypatch.setattr(sp,"monotonic_ns",lambda:stamp[0])
    calls=[]
    def poll(timeout):
        calls.append(timeout)
        stamp[0]+=delay
        return True
    records={"q":SimpleNamespace(request=SimpleNamespace(operation="query"))}
    q=[SimpleNamespace(rid="c")]
    rx=SimpleNamespace(scripted_scheduler_hook=None,input_blocker=None,recv_skipper=None,
        max_recv_per_poll=-1,recv_from_tokenizer=SimpleNamespace(poll=poll),
        recv_requests=lambda:[SimpleNamespace(rid="other" if len(calls)==1 else "q")])
    s=SimpleNamespace(memory=SimpleNamespace(runtime=SimpleNamespace(
        worker_sessions=SimpleNamespace(requests=records))),waiting_queue=q,chunked_req=None,
        request_receiver=rx,gracefully_exit=False,_engine_paused=False,process_input_requests=q.extend)
    p.prepared_at("q",1.)
    p.receive_prepared(s)
    assert calls==want and p.counters["prepared_repolls"]==len(want)-1
    assert p.receive_pending==(len(want)==1)

@pytest.mark.parametrize("n,cap,available,expected", [
    (128,128,8192,128), (256,128,8192,128), (257,128,8192,257),
    (938,128,8192,512), (930,64,8192,64), (938,128,256,128),
    (938,None,8192,None), (938,128,None,None), (0,128,8192,None)])
def test_preview_uses_native_first_commit_bound(monkeypatch,n,cap,available,expected):
    merged=set()
    p,_=_boot(monkeypatch,page_size=1,max_prefill_tokens=available,
        memory=SimpleNamespace(retain_kv=True,_merged_commit=merged))
    r=SimpleNamespace(rid="write",origin_input_ids=range(n),chunk_tokens_limit=cap)
    p.p.is_commit=lambda x:True
    p.p.action_tokens=lambda x:128 if x is r else 75
    prior=SimpleNamespace(rid="accepted")
    def observe():
        return p.execution_window_quote(SimpleNamespace(req=r),[prior,r],1.,.091,.017,decode_first=False)
    assert observe()["first_commit_tokens"] is None
    merged.add("write")
    receipt=observe()
    assert receipt["first_commit_tokens"]==expected
    assert receipt["before_preview_tokens"]==203
    assert receipt["proposed_tokens"]==75+(expected if expected is not None else 128)
    assert receipt["extend_s"]==receipt["action_finish_s"]==.091
    assert r.chunk_tokens_limit==cap and merged=={"write"}
    for key,val in (("host_hit_length",1),("prefix_indices",[1]),("is_retracted",True),
                    ("session",object()),("output_ids",[3]),("to_finish",object())):
        setattr(r,key,val)
        assert observe()["first_commit_tokens"] is None
        delattr(r,key)
    merged.clear()
    assert observe()["proposed_tokens"]==203


def test_chunk_action_compares_query_first_co_batch_and_commit_chunk():
    w = ExecutionWindow()
    urgent_small = [{"tokens": 80, "wait_ms": 100}]
    decision = w.chunk_action(
        763, urgent_small, bound=512, step_capacity=4096, urgent_ms=80
    )
    assert decision.action == "query_first"
    assert decision.urgent is True
    assert decision.query_first_ms == pytest.approx(28.8)
    assert decision.co_batch_ms == pytest.approx(95.0)
    assert decision.query_delay_ms == pytest.approx(28.8)

    # A large query is eager; preempting commit costs too much relative to
    # co-batching, so the premium guard keeps the mixed batch.
    decision = w.chunk_action(
        763, [{"tokens": 260, "wait_ms": 100}], bound=512,
        step_capacity=4096, urgent_ms=80,
    )
    assert decision.action == "co_batch"
    assert decision.query_first_ms == pytest.approx(72.6)
    assert decision.co_batch_ms == pytest.approx(95.0)

    # A graph-eligible final chunk is cheaper separately than as a mixed batch.
    decision = w.chunk_action(
        128, [{"tokens": 64, "wait_ms": 10}], bound=128,
        step_capacity=4096, urgent_ms=80, commit_wait_ms=50,
    )
    assert decision.action == "commit_chunk"
    assert decision.commit_chunk_ms == pytest.approx(50.2)
    assert decision.co_batch_ms == pytest.approx(95.0)

    decision = w.chunk_action(
        128, [{"tokens": 64, "wait_ms": 60}], bound=128,
        step_capacity=4096, urgent_ms=80, commit_wait_ms=10,
    )
    assert decision.action == "query_first"

    # No query means no scheduling choice.
    decision = w.chunk_action(763, [], bound=512)
    assert decision.action == "commit_chunk"
    assert decision.reason == "no_queries"

    # If co-batch cannot fit beside the commit chunk, urgent query preempts.
    decision = w.chunk_action(
        512, [{"tokens": 200, "wait_ms": 100}], bound=512,
        step_capacity=512, urgent_ms=80,
    )
    assert decision.action == "query_first"
    decision = w.chunk_action(
        512, [{"tokens": 200, "wait_ms": 10}], bound=512,
        step_capacity=512, urgent_ms=80, commit_wait_ms=50,
    )
    assert decision.action == "commit_chunk"


def test_chunk_action_uses_deadline_urgency_and_mixed_switch():
    w = ExecutionWindow()
    query = [{"tokens": 80, "wait_ms": 50}]
    decision = w.chunk_action(
        763, query, bound=512, step_capacity=4096, urgent_ms=1000,
        deadline_ms=120,
    )
    assert decision.action == "co_batch"
    decision = w.chunk_action(
        763, query, bound=512, step_capacity=4096, urgent_ms=1000,
        deadline_ms=70,
    )
    assert decision.action == "query_first"
    decision = w.chunk_action(
        763, query, bound=512, step_capacity=4096, urgent_ms=80,
        mixed_allowed=False,
    )
    assert decision.action == "query_first"
    assert decision.co_batch_ms is None
