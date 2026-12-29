"""Competition under the frozen length/120 contract."""
from test_service225 import schedule, req, run, Params

def test_slot_contract(monkeypatch):
    monkeypatch.setenv("MEMT_VDQ","1")
    for key in ("OBJECTIVE","SLO_PROFILE","TTFT_MS","GAP_MS"):
        monkeypatch.delenv("MEMT_VDQ_"+key,raising=False)
    assert Params.from_env().objective=="slack_fit"
    monkeypatch.setenv("MEMT_VDQ_OBJECTIVE","tail")
    default=Params.from_env()
    assert (default.objective,default.slo_profile,default.ttft_ms,default.gap_ms)==("tail","off",None,None)
    monkeypatch.setenv("MEMT_VDQ_OBJECTIVE","slot_fit")
    p=Params.from_env()
    assert (p.objective,p.slo_profile,p.ttft_ms,p.gap_ms)==("slot_fit","length",120.,120.)

def test_viable_before_overdue_without_extra_losses():
    p=schedule("slot_fit",120.)
    p.arrival.update(A=.1,B=1.)
    p.last_token["C"]=1.
    assert run(p,[req("A"),req("B")],[req("C")])==["B"]

def test_no_bypass_of_capacity_or_commit_order():
    p=schedule("slot_fit",120.)
    a,b,c=req("A"),req("B"),req("C",commit=True)
    c.sid=a.sid
    p.arrival.update(A=.1,B=.2,C=.3)
    p.quotes["B"]=dict(blocked=True,seconds=0.)
    assert run(p,[a,b,c])==["C"]

def test_healthy_decode_beats_two_expired_heads():
    p=schedule("slot_fit",120.)
    p.arrival.update(A=.1,B=.2)
    p.last_token["C"]=.90
    assert run(p,[req("A",200),req("B",200)],[req("C")])==[]
