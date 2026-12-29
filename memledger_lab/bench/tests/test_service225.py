"""CPU contract tests against the scheduler and benchmark entry points."""
from types import SimpleNamespace as N
from pathlib import Path
from dataclasses import replace
import sys
from test_service223 import req,run,policy
from sglang.srt.memory.params import Params
from sglang.srt.memory.slo import ttft_budget_ms
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from workload import Objective
good = Objective.good
resolve_contract = Objective.resolve_contract


def schedule(name="slack_fit",gap=100.):
    p=policy()
    p.params=replace(p.params,objective=name,slo_profile="length",gap_ms=gap)
    p.guard.params=p.params
    return p


def test_length_contract_boundaries_and_missing_input():
    for n,b in [(1,120),(64,120),(65,180),(512,180),(513,240),(2048,240),(2049,360),(20000,360)]:
        assert ttft_budget_ms(n,120,"length")==b
        x=dict(input_tokens=n,ok=True,ttft_ms=b,output_tokens=2,gaps_ms=[100.])
        assert good(x,120,100,"length")
        assert not good(dict(x,ttft_ms=b+.01),120,100,"length")
        assert not good(dict(x,gaps_ms=[100.01]),120,100,"length")
        assert not good(dict(x,input_tokens=None),120,100,"length")
        assert not good(dict(x,coalesced=True),120,100,"length")
    assert not good(dict(ok=True,input_tokens=8192,ttft_ms=150,output_tokens=1))


def test_same_cardinality_does_not_override_version_or_cap():
    p=schedule()
    a,c,b=req("A#q"),req("A#c",commit=True),req("B#q")
    c.sid=a.sid
    p.arrival.update({a.rid:.95,c.rid:.97,b.rid:.90})
    p.quotes[b.rid]={"blocked":True,"seconds":0.}
    assert run(p,[a,b,c],limit=3)==[c.rid]
    assert a.rid not in p.planner.missed and b.rid not in p.planner.missed


def test_insert_only_if_healthy_gap_fits():
    for gap,expected in [(55.,[]),(100.,["A"])]:
        p=schedule(gap=gap)
        a,b=req("A",200),req("B")
        p.arrival[a.rid]=1.
        p.last_token[b.rid]=1.
        assert run(p,[a],[b])==expected
    p=schedule()
    a,b=req("A",200),req("B")
    p.arrival["A"]=1.
    p.last_token["B"]=1.
    p.quotes["A"]=dict(seconds=.040,blocked=False)
    assert run(p,[a],[b])==[]
    assert p.planner.last_score["best_loss"]==0


def test_equal_loss_prefers_larger_excess_over_a_recent_violation():
    for name,want in [("slo_first",["B"]),("slack_fit",["A"])]:
        p=schedule(name)
        a,b=req("A",200),req("B")
        p.arrival.update(A=.4,B=.65)
        p.guard.behind["B"]=.99
        # Both already missed; waiting beyond the budget is 420 vs 230 ms.
        assert run(p,[a,b])==want
        assert p.planner.last_score["best_loss"]==0

def test_observation_and_guard_use_same_budget():
    p=schedule()
    r=req("A",1000)
    p.on_queued(r)
    p.guard.arrival[r.rid]=1.
    for t in (1.225,1.315,1.420):
        p.set_clock(t);p.guard.set_clock(t)
        r.output_ids.append(0)
        p.guard.observe_outputs(N(reqs=[r]),p)
        p.planner.observe_output(r,t)
    assert p.guard.ttft_violations==0 and p.guard.gap_violations==1
    assert p.planner.service["A"]["late_first"]==0
    assert p.planner.service["A"]["failed_queries"]==1


def test_server_contract_and_legacy_regrade():
    args=N()
    snap={"/memt/vdq":schedule().snapshot()}
    cfg=resolve_contract(args,snap)
    assert not cfg["mismatch"] and (args.slo_profile,args.slo_gap_ms)==("length",100.)
    assert resolve_contract(N(slo_profile="fixed",slo_gap_ms=55.),snap)["mismatch"]
    a=N()
    resolve_contract(a,{})
    assert a.slo_profile=="fixed" and a.slo_gap_ms==55.


def test_disabled_contract_rejects_explicit_budgets(monkeypatch):
    import pytest
    monkeypatch.setenv("MEMT_VDQ","1")
    for name in ("OBJECTIVE","SLO_PROFILE","TTFT_MS","GAP_MS"):
        monkeypatch.delenv("MEMT_VDQ_"+name,raising=False)
    assert Params.from_env().objective=="slack_fit"
    monkeypatch.setenv("MEMT_VDQ_SLO_PROFILE","off")
    params=Params.from_env()
    monkeypatch.setenv("MEMT_VDQ_OBJECTIVE","tail")  # archived config
    assert (params.objective,params.slo_profile,params.ttft_ms,params.gap_ms)==("tail","off",None,None)
    for key,v in (("TTFT_MS","120"),("GAP_MS","55"),("GAP_MS","0"),("SLO_PROFILE","fixed"),("SLO_PROFILE","length")):
        with monkeypatch.context() as ctx:
            ctx.setenv("MEMT_VDQ_"+key,v)
            with pytest.raises(ValueError,match="thresholds|budgets"):
                Params.from_env()


def test_profile_roundtrip(monkeypatch):
    for name in ("MEMT_VDQ_SLO_PROFILE","MEMT_VDQ_OBJECTIVE","MEMT_VDQ_GAP_MS","MEMT_VDQ_TTFT_MS"):
        monkeypatch.delenv(name,raising=False)
    monkeypatch.setenv("MEMT_VDQ","1")
    monkeypatch.setenv("MEMT_VDQ_OBJECTIVE","slack_fit")
    params=Params.from_env()
    assert (params.objective,params.slo_profile,params.gap_ms)==("slack_fit","length",120.)
    monkeypatch.setenv("MEMT_VDQ_OBJECTIVE","slo_first")
    assert Params.from_env().gap_ms==55.
    monkeypatch.setenv("MEMT_VDQ_SLO_PROFILE","length")
    assert Params.from_env().gap_ms==120.
    monkeypatch.setenv("MEMT_VDQ_GAP_MS","100")
    assert Params.from_env().gap_ms==100.


def test_missing_queries_and_report_use_declared_tier():
    from report import Report
    slo_metrics = Report.slo_metrics
    x=dict(op="query",ok=True,input_tokens=1024,ttft_ms=210.,output_tokens=2,gaps_ms=[90.])
    assert slo_metrics([x],1.,120.,100.,planned=2,profile="length")["slo_attainment_rate"]==.5
    assert slo_metrics([x],1.,120.,55.)["slo_attaining_queries"]==0




def test_two_way_restore_boundary():
    # A fresh 120 ms gap permits the 112 ms path. Ten ms already used does not.
    for last,want in ((1.,["A"]),(.990,[])):
        p=schedule(gap=120.)
        a,b=req("A",200),req("B")
        p.arrival[a.rid]=1.
        p.last_token[b.rid]=last
        p.quotes["A"]={"seconds":.04,"blocked":False}
        assert run(p,[a],[b])==want


def test_commit_for_actual_long_successor_inherits_its_budget():
    p=schedule(gap=120.)
    c,q=req("Q#tx",commit=True),req("Q#turn",1024)
    c.sid=q.sid
    p.arrival.update({c.rid:.90,q.rid:1.})
    h=p.planner._heads([c,q],[],[],set(),1.)[0]
    assert h.commit and h.dependent==q.rid
    assert abs(h.deadline-(1.+.24-.06)) < 1e-9


def test_length_contract_uses_full_elapsed_gap_and_base_multiplier():
    x=dict(input_tokens=600, start_ms=50.,first_token_ms=291.,ttft_ms=5.,
           ok=True,gaps_ms=[119.9],output_tokens=2)
    assert not good(x,120.,120.,"length")
    assert good(x,125.,120.,"length")
    assert not good(dict(x,gaps_ms=[120.1]),125.,120.,"length")
