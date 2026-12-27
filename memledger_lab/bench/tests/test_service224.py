"""CPU regressions for lexicographic SLO decisions on the real VDQ interface."""
from dataclasses import replace
from types import SimpleNamespace as N
from test_service223 import policy, req, run
from sglang.srt.memory.params import Params
from sglang.srt.memory.ledger.pricing import MigrationCost


def test_slo_overrides_window_protection_and_user_priority():
    for objective, expected in (("joint218", "B#1"), ("slo_first", "A#1")):
        p = policy()
        p.params = replace(p.params, objective=objective)
        a, b = req("A#1"), req("B#1")
        p.arrival.update({a.rid: .92, b.rid: 1.})
        a.priority, b.priority = 5, 0
        p.ledger.charge("A", .4, 1.)
        p.planner.missed[b.rid] = 2
        assert run(p, [b, a]) == [expected]
        if objective == "slo_first":
            snap = p.planner.snapshot()
            assert snap["last_score"]["best_loss"] == 0
            assert snap["last_score"]["worst_loss"] == 1
            assert snap["counters"]["protection_yielded_to_slo"] == 1


def test_decode_before_protected_when_one_stream_would_fail():
    p = policy()
    q, live = req("A#0", 128), req("B#0")
    p.arrival[q.rid] = 1.
    p.planner.missed[q.rid] = 3
    p.last_token[live.rid] = .97
    assert run(p, [q], [live]) == []
    assert p.planner.last_score["selected"] == "decode"
    assert p.planner.last_score["worst_loss"] == 1


def test_lost_objective_once_even_after_multiple_gaps_and_abort():
    p = policy()
    q = req("Q")
    p.on_queued(q)
    for stamp in (1.12, 1.175, 1.24, 1.32):
        q.output_ids.append(1)
        p.planner.observe_output(q, stamp)
        p.planner.observe_output(q, stamp+.05)
    stats = p.planner.service["Q"]
    assert (stats["late_first"], stats["late_gap"], stats["failed_queries"]) == (0, 2, 1)
    a = req("A")
    p.arrival[a.rid] = 1.275
    p.set_clock(1.36)
    assert run(p, [a], [q]) == ["A"]
    assert p.planner.last_score["best_loss"] == 0 and p.planner.last_score["worst_loss"] == 1
    p.on_abort(q)
    assert not p.planner.failed


def test_commit_only_inherits_real_query_deadline():
    p = policy()
    c, a, b = req("A#tx", commit=True), req("A#next"), req("B")
    c.sid = a.sid
    p.arrival.update({c.rid: .90, a.rid: .965, b.rid: 1.})
    heads = p.planner._heads([c,b], [], [], set(), 1.)
    assert heads[0].deadline == float("inf")
    assert heads[0].dependent is None
    p.planner.missed[b.rid] = 3
    assert run(p, [b,c,a]) == [c.rid]
    assert p.planner.last_score["worst_loss"] == 1
    assert p.planner.last_score["best_loss"] == 0


def test_forecast_is_not_a_second_completed_query():
    p = policy()
    c, q = req("C", commit=True), req("Q")
    p.forecasts["C"] = ([[0,1,1,1,120],[1,2,1,0,95]],"commit",None)
    p.arrival.update({"C":1., "Q":1.})
    assert run(p, [q,c]) == ["C"]
    assert p.planner.last_score["worst_loss"] == 0
    assert p.planner.last_score["chain_risk"] == 0


def test_one_loss_beats_two_even_if_one_tenant_behind():
    p = policy()
    a, b, c = req("A",128), req("B"), req("C")
    p.arrival[a.rid] = .95
    p.last_token.update({"B":.97, "C":.97})
    p.planner.missed["A"] = 5
    assert run(p, [a], [b,c]) == []
    assert p.planner.last_score["best_loss"] == 1
    assert p.planner.last_score["worst_loss"] == 2


def test_placement_separates_debt_reuse_and_bus_time():
    p = policy()
    live = req("A")
    p.transfers = MigrationCost(writeback_ms=20., restore_ms=20.)
    p.last_token["A"] = .98
    sched = N(running_batch=N(reqs=[live]),waiting_queue=[])
    mgr = N(cold={"B": 1},replicas={"C":("host",3)})
    v = N(raw=True,balance={"C":.7},_weight=lambda sid:1.)
    out = p.planner.placement(sched,mgr,v,"B","i",[("D","i",2),("C","i",3)])
    assert out[0][0] == "C" and not out[1] and abs(out[-1]-.020)<1e-9
    assert not p.planner.wait_since
    # A real sample changes H2D to 19 ms. A valid replica still costs no D2H.
    p.transfers.observe("restore", .015)
    second = p.planner.placement(sched,mgr,v,"B","i",[("D","i",2),("C","i",3)])
    assert second[0][0] == "C" and abs(second[-1]-.019)<1e-9


def test_invalid_objective_cannot_silently_disable_slo():
    import os
    from unittest.mock import patch
    with patch.dict(os.environ, {"MEMT_VDQ_OBJECTIVE": "joint218"}):
        assert Params.from_env().objective == "joint218"
    try:
        Params(objective="typo")
    except ValueError:
        pass
    else:
        raise AssertionError("accepted undefined ordering")




def test_preview_uses_same_rank_without_spending_retry(monkeypatch):
    from sglang.srt.memory.mem.eviction import EvictionCoordinator
    p = policy()
    p.params = replace(p.params,policy="vdq")
    p.transfers = MigrationCost(writeback_ms=20., restore_ms=20.)
    p.last_token["A"] = .960
    live = req("A")
    sched = N(vdq=p,running_batch=N(reqs=[live]),waiting_queue=[])
    mgr = N(cold={"B": 1},replicas={"C":("host",3)})
    v = N(raw=False,_weight=lambda sid:0.)
    e = EvictionCoordinator(mgr,v)
    candidates = [("D","i",1),("C","i",3)]
    monkeypatch.setattr(e, "_candidates", lambda *args:(False,candidates))
    monkeypatch.setattr(e, "_move_estimator", lambda *args:None)
    before = dict(p.planner.counters)
    for i in range(3):
        assert e.preview(sched,"B","i") == ("C",False,False)
    assert p.planner.counters == before and not p.planner.wait_since
    assert p.planner.placement(sched,mgr,v,"B","i",candidates)[0][0] == "C"


def test_close_prefix_before_extension_causes_gap():
    p = policy()
    a,b,c = req("A"),req("B"),req("C")
    p.arrival.update({"A":1.,"B":1.})
    p.last_token["C"] = 1.
    assert run(p,[a,b],[c],limit=2) == ["A"]
    assert p.planner.last_score["selected"] == "seal"
    assert p.planner.last_score["best_loss"] == 0
    assert p.planner.last_score["worst_loss"] == 1
