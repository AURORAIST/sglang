"""Production window boundaries, receipts and scoring. No generated workload metrics."""
import json
from types import SimpleNamespace as NS

import pytest
from sglang.srt.memory.scheduler.execution_window import ExecutionWindow
from test_decision_trace_policy import Adder
from test_service223 import req
from test_tail_window_contract import tail_policy
from tail import PhaseAudit


def planner_case(*, prefix=0, cap=None, host=False, size=4309):
    p=tail_policy()
    item=req("memt|query|worker",size)
    item.chunk_tokens_limit=cap
    item.needs_host_load_back=lambda:host
    s=req("another")
    p.arrival[item.rid]=0.
    p.last_token[s.rid]=.98
    pl=p.planner
    pl.execution_window=ExecutionWindow(shared_only=True)
    pl._window_page=1
    pl._window_capacity=8192
    pl.preview_prefix=lambda r:prefix
    return p,item,s


@pytest.mark.parametrize("decoding,allow,prefix,cap,host,expected",[
    (True,True,0,None,False,1536),
    (True,False,0,None,False,1536),
    (False,False,0,None,False,4309),
    (True,True,4308,None,False,1),
    (True,True,2310,None,False,1999),
    (True,True,0,256,False,256),
    (True,True,0,None,True,4309),
])
def test_first_query_limit_is_the_same_before_and_after_matching(decoding,allow,prefix,cap,host,expected):
    p,r,s=planner_case(prefix=prefix,cap=cap,host=host)
    pl=p.planner
    peek=[]
    pl.preview_prefix=lambda q:peek.append(q.rid) or prefix
    adder=Adder()
    other=req("B#1")
    p.arrival[other.rid]=.25
    gen=pl.candidates([r,other],[s],adder,allow_decode=allow,decoding=decoding)
    assert next(gen) is r
    quote=pl.last_score["window"]
    actual=pl.execution_window.request_limit(r,write=False,merged=False,
        remaining=4309-prefix,page=1,step_capacity=8192,decoding=decoding)
    assert min(actual or 4309,4309-prefix)==expected==quote["member_tokens"]==quote["proposed_tokens"]
    assert pl.counters["visible_heads"]==2 and pl.counters["heads_priced_for_order"]==1
    assert pl.counters["actions_evaluated"]==1+int(allow)
    assert peek==[r.rid] and r.chunk_tokens_limit is cap
    assert not p.started and not p.admitted and not adder.can_run_list
    gen.close()


@pytest.mark.parametrize("prefix,accepted,exact,wrong,unknown",[
    (0,1536,1,0,0),(0,4309,0,1,0),(None,1536,0,0,1),(0,None,0,0,1)])
def test_receipt_joins_only_the_selected_member(prefix,accepted,exact,wrong,unknown):
    p,r,s=planner_case(prefix=prefix)
    trace=p.planner.configure_decision_trace(run_id="cpu-window")
    adder=Adder()
    gen=p.planner.candidates([r],[s],adder,decoding=True)
    assert next(gen) is r
    r.extend_range=NS(length=accepted)
    trace.before_match(r)
    trace.submit(adder,r)
    gen.close()
    p.planner.dispatch(adder.can_run_list)
    trace.dispatch(adder.can_run_list,41,False,extend_lens=[accepted])
    assert p.started==p.admitted==1
    receipt=dict(decision=trace.drain(),run_id="cpu-window",worker=1,domain="tp1",
                 capture_intact=True,dropped={"ring":0})
    checked=PhaseAudit().verify_decisions(json.loads(json.dumps(receipt)))
    w=checked["window"]
    assert (w["exact"],w["mismatches"],w["unknown"])==(exact,wrong,unknown)
    assert checked["linked"]==1 and w["scored_orders"]==2
    assert w["comparable"]+w["unknown"]==1
    if accepted:
        dispatch=next(row for row in receipt["decision"] if row["kind"]=="dispatch")
        dispatch["extend_lens"]=(accepted+1,)
        check=PhaseAudit().verify_decisions(receipt)["window"]
        assert check["admission_to_dispatch_drift"]==1
        assert check["mismatches"]==int(prefix is not None)


def test_locked_prefill_previews_one_member_without_native_mutation():
    p,r,s=planner_case()
    prior=req("other",57)
    heads=p.planner._heads([r],[s],[prior],set(),1.)
    winner,score=p.planner.preview_tail(heads,[s],[prior],1.,allow_decode=False,
        last_forward_was_extend=True,execution_window=p.planner.execution_window,
        preview_prefix=p.planner.preview_prefix,page=1,capacity=8192,decoding=True)
    assert winner.req is r and score["scored_orders"]==1 and score["order"]=="pack"
    assert score["window"]["proposed_tokens"]==1536+57
    assert score["window"]["member_tokens"]==1536 and r.chunk_tokens_limit is None
    assert p.planner.last_score=={} and not p.started
