import copy
import json
import pytest
from test_p0_observer import sessions, ReceiptWindow, policy, req, Adder
from tail import PhaseAudit


def real_capture(release=True):
    w=sessions()
    p=policy()
    w.create("a",instance="a1")
    cap=ReceiptWindow(p.planner,w,"test/worker")
    rid="memt|a|commit:4|n1"
    w.begin("a","tx",base_version=0)
    w.transactions["a"].payload.extend([1,2,3,4])
    w.take_payload("a","tx")
    w.prepare(rid,"tx")
    w.advance(rid,1)
    w.rewind(rid)
    w.advance(rid,4)
    w.finalize_release(w.fence("a",rid))
    w.publish("a","tx",current_version=0)
    if release:
        w.release_deferred("a")
    a=Adder()
    gen=p.planner.candidates([req("A#0"),req("B#0")],[],a)
    cap.decision.submit(a,next(gen),admit=False)
    cap.decision.submit(a,next(gen))
    gen.close()
    p.planner.dispatch(a.can_run_list)
    cap.decision.dispatch(a.can_run_list,17,False)
    return json.loads(json.dumps(cap.collect(final=True)))


def test_evidence_does_not_mutate_worker_records():
    cap=real_capture()
    old=copy.deepcopy(cap)
    x=PhaseAudit().verify_lifecycle(cap)
    assert x["net_written_tokens"]==4 and x["events"]["merged_verified"]==1
    assert x["slot_release_verified"] and x["returned"]==1
    d=PhaseAudit().verify_decisions(cap)
    assert d["acceptance_rate"]==.5 and d["linked"]==1 and d["rejected"]==1
    assert d["strict_opportunity_rate"] is None and d["user_benefit_rate"] is None
    assert cap==old


def test_no_implicit_release():
    result=PhaseAudit().verify_lifecycle(real_capture(False))
    assert result["pending"]==1 and result["slot_release_verified"] is None
    assert PhaseAudit().verify_lifecycle(None)["slot_release_verified"] is None


@pytest.mark.parametrize("field",["instance","generation","slot"])
def test_other_slot_cannot_settle(field):
    cap=real_capture()
    last=cap["lifecycle"][-1]
    last[field]="another" if field=="instance" else last[field]+1
    with pytest.raises(ValueError):
        PhaseAudit().verify_lifecycle(cap)


def test_rewind_gap_duplicate_and_missing_receipt():
    cap=real_capture()
    next(x for x in cap["lifecycle"] if x["kind"]=="rewind")["previous_end"]=0
    with pytest.raises(ValueError):
        PhaseAudit().verify_lifecycle(cap)
    cap["decision"].append(cap["decision"][-1])
    with pytest.raises(ValueError):
        PhaseAudit().verify_decisions(cap)
    cap=real_capture()
    cap["decision"]=[x for x in cap["decision"] if x["kind"]!="native_result"]
    with pytest.raises(ValueError):
        PhaseAudit().verify_decisions(cap)


COMMON = dict(physical_slots=2, published_headroom=2, published_allocated=0,
              candidate_headroom=1, request_rows=2, request_row_tracked=True,
              kv_tokens=64, page=4, mamba=2, mamba_fallback=None, shared_gap=4,
              host_slots=1, reclaimable=0, migration_pending=False)


def cand(rid, tenant, **extra):
    row = dict(rid=rid, tenant=tenant, session=rid, victim=None, request_row=0,
               mamba_main=0, mamba_aux=0, mamba_need=False, extend_tokens=8,
               publish_required=True, candidate_required=False, commit=False,
               quote_write=False, quote_blocked=False)
    row.update(extra)
    return row


def snapshot_capture(specs):
    rows = []
    for did, (cands, chosen, accepted) in enumerate(specs, 1):
        heads = [[c["tenant"], c["rid"], 0.0, c["commit"]] for c in cands]
        rows.append(dict(kind="decision", decision_id=did, heads=heads, prefix=[],
                         active=[], allow_decode=True,
                         pre_match=dict(phase="before_select_before_match",
                                        common=dict(COMMON), candidates=cands)))
        rows.append(dict(kind="proposal", decision_id=did, rid=chosen))
        if chosen is not None:
            rows.append(dict(kind="submitted", decision_id=did, rid=chosen))
            rows.append(dict(kind="native_result", decision_id=did, rid=chosen,
                             accepted=accepted, accepted_extend_tokens=None))
    return dict(decision=rows, run_id="m7", capture_intact=True, dropped={})


def test_strict_feasibility_removes_first_choice():
    capture = snapshot_capture([
        ([cand("a","T1"), cand("b","T2")], "a", True),
        ([cand("a","T1"), cand("b","T2", extend_tokens=100)], "a", True),
        ([cand("a","T1"), cand("b","T2", mamba_main=None)], "a", False),
        ([cand("a","T3"), cand("b","T4")], None, None),
    ])
    result = PhaseAudit().strict_feasibility(capture)
    assert result["visible_competitions"] == 4
    assert result["pre_match_snapshots"] == 4
    assert result["decisions_with_choice"] == 3
    assert result["strict_alternatives"] is None
    assert result["strict_opportunity_rate"] is None
    assert result["l1_cross_tenant_alternatives"] == 1
    assert abs(result["l1_screen_rate"] - 1/3) < 1e-9
    assert result["any_candidate_alternatives"] == 1
    assert result["unproven_possible"] == 1
    assert result["no_choice_decisions"] == 1
    assert result["candidate_statuses"] == {"fits": 6, "blocked": 1, "unknown": 1}
    assert result["blocked_reasons"] == {"kv": 1}
    assert result["unknown_reasons"] == {"mamba_layout": 1}
    assert result["chosen_statuses"] == {"fits": 3}
    assert result["accepted_chosen"] == 2
    assert result["accepted_chosen_with_l1_alternative"] == 1


def test_snapshot_replay_matches_native_assessment():
    from test_service229 import fixture
    from sglang.srt.memory.resource.admission import (
        native_snapshot, snapshot_common, snapshot_candidate,
        fill_mamba_fallback, assess_snapshot)
    m, s, a, r = fixture()
    holder = s.req_to_token_pool
    sessions = getattr(s.memory.runtime, "worker_sessions", None)
    for mutate in (lambda: None,
                   lambda: setattr(a, "cur_rem_tokens", 39),
                   lambda: setattr(a, "rem_mamba_slots", 0),
                   lambda: setattr(r, "mamba_pool_idx", 0)):
        mutate()
        live = native_snapshot(m, s, a, r, False, {})
        common = snapshot_common(m.gpu, m.gpu.snapshot(), holder, a, m)
        row = snapshot_candidate(s, sessions, m.gpu, holder, r, tenant="A",
                                 session_id=s.vdq._session(r), commit=False,
                                 victim=None, quote={})
        if row["mamba_main"] or row["mamba_aux"]:
            fill_mamba_fallback(common, holder)
        assert assess_snapshot(common, row) == live


def test_decision_trace_sink_roundtrip(tmp_path):
    p = policy()
    path = tmp_path / "trace.jsonl"
    trace = p.planner.configure_decision_trace(run_id="r", sink=str(path))
    gen = p.planner.candidates([req("A#0"), req("B#0")], [], Adder())
    next(gen)
    gen.close()
    trace.close()
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows[0]["kind"] == "decision" and all(x["run_id"] == "r" for x in rows)
    assert {x["kind"] for x in rows} >= {"decision", "proposal"}


def test_unmatched_nonempty_and_missing_snapshot_remain_unknown():
    capture = snapshot_capture([
        ([cand("a","T1"), cand("b","T2",input_tokens=100,extend_tokens=0)], "a", True),
        ([cand("x","T1"), cand("y","T2")], "x", True),
    ])
    del capture["decision"][4]["pre_match"]
    before = copy.deepcopy(capture)
    stats = PhaseAudit().strict_feasibility(capture)
    assert stats["decisions_with_choice"] == stats["unproven_possible"] == 2
    assert stats["l1_cross_tenant_alternatives"] == 0
    assert stats["unknown_reasons"] == {"unmatched_work": 1}
    assert stats["strict_opportunity_rate"] is None
    assert stats["missing_pre_match"] == 1
    assert before == capture


def test_foreign_or_repeated_decision_is_not_a_second_vote():
    capture = snapshot_capture([([cand("a","T1"), cand("b","T2")], "a", True)])
    capture["decision"].append(capture["decision"][0])
    with pytest.raises(ValueError, match="duplicate decision"):
        PhaseAudit().strict_feasibility(capture)
    capture["decision"].pop()
    capture["decision"][0]["run_id"] = "other"
    with pytest.raises(ValueError, match="mixed run"):
        PhaseAudit().strict_feasibility(capture)
