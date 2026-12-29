from types import SimpleNamespace as N
from test_p0_observer import sessions, policy, req, Adder, ReceiptWindow


def test_competitors_share_one_unmodified_pool_snapshot():
    w, p = sessions(), policy()
    w.create("A",instance="A1")
    w.create("B",instance="B1")
    w.begin("A","tx",base_version=2)
    if w.pool.published("B") is None:
        w.pool.ensure("B")
    w.pool.set_published_budget(1)
    w.residency = N(gpu=w.pool,host=None)
    cap=ReceiptWindow(p.planner,w,"trial")
    mem=N(runtime=N(worker_sessions=w),published={"A":2,"B":1})
    cap.decision.resource_source=N(memory=mem,req_to_token_pool=N())
    adder=Adder()
    adder.page_size=1
    adder.cur_rem_tokens=250
    adder.rem_mamba_slots=3
    before=w.pool.snapshot()
    ledger=dict(p.ledger.value)
    queue=[req("A",commit=True),req("B")]
    it=p.planner.candidates(queue,[],adder)
    chosen=next(it)
    rows=cap.decision.drain()
    record=rows[0]["pre_match"]
    assert record["common"]["published_headroom"]==-1
    assert record["common"]["kv_tokens"]==250
    assert record["candidates"][0]["base_version"]==2
    assert record["candidates"][1]["candidate_slot"] is None
    assert rows[0]["counterfactual_feasible"] is None
    assert len(record["candidates"])==2 and not adder.can_run_list
    assert before==w.pool.snapshot() and ledger==p.ledger.value
    assert not p.started and chosen in queue
    it.close()


def test_missing_snapshot_does_not_change_selection():
    p, ref=policy(),policy()
    trace=p.planner.configure_decision_trace(run_id="test")
    trace.resource_source=N()
    q=[req("A"),req("B")]
    assert next(p.planner.candidates(q,[],Adder())).rid==next(ref.planner.candidates(q,[],Adder())).rid
    row=trace.drain()[0]
    assert row.get("pre_match_error") and row["counterfactual_feasible"] is None
    assert p.ledger.value==ref.ledger.value
