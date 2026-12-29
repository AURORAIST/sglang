"""Exercise observer boundaries with the real CPU state pool and planner."""
from collections import Counter
import json
from types import SimpleNamespace as N

import pytest
from test_service223 import policy, req
from test_decision_trace_policy import Adder
from trace263 import Trace263
ReceiptWindow = Trace263.ReceiptWindow
transaction_observers = Trace263.transaction_observers
verify_reclaim_guard = Trace263.verify_reclaim_guard
key = Trace263.key


def sessions():
    from sglang.srt.memory.runtime.state import StatePool
    from sglang.srt.memory.runtime.worker_sessions import WorkerSessions
    pool = StatePool({0:(3,)}, max_sessions_per_rank=4, max_inflight_commits_per_rank=2,
                     device="cpu", max_gpu_published_slots=2)
    return WorkerSessions(pool)


@pytest.mark.parametrize("active", [False, True])
def test_transactions_keep_version_checks_and_publish_once(active):
    from sglang.srt.memory.protocol import SessionError
    w = sessions()
    w.create("a")
    state = dict(tx={}, counters=Counter(), overflow=0)
    begin, publish = transaction_observers(type(w).begin, type(w).publish,
        lambda: (state, "guard1_target") if active else None)
    begin(w, "a", "t", base_version=3)
    with pytest.raises(SessionError, match="stale"):
        publish(w, "a", "t", current_version=4)
    assert w.transaction("a","t").base_version == 3
    assert "publish" not in state["tx"].get(key("t"), {})
    publish(w, "a", "t", current_version=3)
    assert not w.transactions and len(w.deferred_slots["a"]) == 1
    assert state["overflow"] == 0
    if active:
        assert set(state["tx"][key("t")]) == {"lane","begin","busy","retired","publish"}
    else:
        assert not state["tx"]


def test_missing_begin_does_not_turn_success_into_failure():
    w = sessions()
    w.create("a")
    w.begin("a", "t", base_version=1)
    state = dict(tx={}, counters=Counter(), overflow=0)
    _, publish = transaction_observers(type(w).begin, type(w).publish, lambda: (state,"guard1_target"))
    publish(w,"a","t",current_version=1)
    assert not w.transactions and not state["tx"]
    assert state["overflow"] == state["counters"]["publish_without_begin"] == 1


def test_independent_guard_remains_fixed():
    planner = policy().planner
    sched = N(ps=N(attn_tp_size=1), enable_overlap=False, enable_lora=False,
              memory=N(retain_kv=True), enable_hicache_storage=False,
              server_args=N(chunked_prefill_size=-1))
    planner.bind_runtime(sched, environment={"MEMT_EXECUTION_WINDOW":"1","MEMT_KV_PRESSURE_ONLY":"1"})
    guard = planner.reclaim_policy
    assert guard is not planner.execution_window
    verify_reclaim_guard(planner, guard)
    planner.execution_window = None
    verify_reclaim_guard(planner, guard)
    planner.reclaim_policy = None
    with pytest.raises(RuntimeError):
        verify_reclaim_guard(planner, guard)


def exercise(capture):
    p, w = policy(), sessions()
    p.ledger.charge("A", .07, 1.)
    w.create("a")
    window = ReceiptWindow(p.planner, w, "trial/worker") if capture else None
    a = Adder()
    for item in p.planner.candidates([req("A#0"),req("B#0")], [], a):
        if capture:
            window.decision.submit(a, item)
        else:
            a.add_one_req(item)
        break
    p.planner.dispatch(a.can_run_list)
    if capture:
        window.decision.dispatch(a.can_run_list,17,False)
        window.collect()
    w.begin("a","tx",base_version=0)
    w.publish("a","tx",current_version=0)
    w.release_deferred("a")
    data = window.collect(final=True) if capture else None
    assert p.planner.decision_trace is None and w.lifecycle_trace is None
    return (item.rid,p.started,p.admitted,dict(p.ledger.value),dict(p.planner.missed),
            dict(p.planner.counters),w.latest),data


def test_paired_receipts_preserve_accounting():
    baseline,_ = exercise(False)
    variant,data = exercise(True)
    assert baseline == variant
    assert data["capture_intact"]
    assert [x["kind"] for x in data["lifecycle"]] == ["promote","return_slot"]
    assert data["decision"][-1]["members"] == ((variant[0],1),)
    assert data["decision"][-1]["batch_id"] == 17
    assert all(x["run_id"] == data["run_id"] for k in ("decision","lifecycle") for x in data[k])
    json.dumps(data, allow_nan=False)


def test_no_stealing_and_loss_is_visible():
    p,w = policy().planner,sessions()
    old = p.configure_decision_trace(run_id="owner")
    with pytest.raises(RuntimeError):
        ReceiptWindow(p,w,"other")
    assert p.decision_trace is old and w.lifecycle_trace is None
    p.configure_decision_trace()
    win = ReceiptWindow(p,w,"test",capacity=2,limit=1)
    for i in range(4):
        win.decision.dispatch([],i,True)
    win.collect()
    win.decision.dispatch([],5,True)
    data = win.collect(final=True)
    assert not data["capture_intact"] and len(data["decision"]) == 1
    assert data["dropped"]["decision_ring"] == data["dropped"]["decision_limit"] == 2
    assert win.collect(final=True) is data


def test_existing_trace_is_not_detached_if_replaced():
    p,w = policy().planner,sessions()
    win = ReceiptWindow(p,w,"test")
    replacement = w.configure_lifecycle_trace(run_id="next")
    assert not win.collect(final=True)["capture_intact"]
    assert w.lifecycle_trace is replacement
    assert p.decision_trace is None


def test_evidence_drain_does_not_end_pending_decision():
    p,w = policy(),sessions()
    win = ReceiptWindow(p.planner,w,"test")
    a = Adder()
    it = p.planner.candidates([req("A#0"),req("B#0")],[],a)
    item = next(it)
    win.collect()
    win.decision.submit(a,item)
    it.close()
    win.collect()
    p.planner.dispatch(a.can_run_list)
    win.decision.dispatch(a.can_run_list,18,False)
    rows = win.collect(final=True)["decision"]
    assert [x["kind"] for x in rows] == ["decision","proposal","submitted","native_result","dispatch"]
    assert rows[-1]["members"] == ((item.rid,rows[0]["decision_id"]),)
