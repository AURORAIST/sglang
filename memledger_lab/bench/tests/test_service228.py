"""CPU-only checks for the read-only VDQ228 accounting paths."""
import gzip
from types import SimpleNamespace
import pytest

from sglang.srt.memory.ledger.impact import Impact, Relation
from sglang.srt.memory.ledger.interference import OnlineInterference, quotas


def history(last="query"):
    x = OnlineInterference()
    for i,s in enumerate("ABA"):
        x.record_access(str(i),s,"T",last if i==2 else "query","v",i,100.)
    for _ in range(2):
        x.record_recovery("1","v","copy",.1)
    return x


def test_query_losses_do_not_cancel():
    s = history().snapshot(1,{})
    assert s["tenants"]["T"]["phi_ms"] == 0
    row = s["query_impact_v2"]["tenants"]["T"]
    assert row["matched"] == 3 and row["gain"] == row["harm"] == 100
    assert row["mean_harm"] == pytest.approx(100/3)


def test_commit_only_updates_history():
    x = history("commit")
    row = x.snapshot(1,{})["query_impact_v2"]["tenants"]["T"]
    assert row["matched"] == 2 and row["mean_harm"] == 50 and row["gain"] == 0
    x.record_access("3","B","T","query","v",3,100.)
    assert x.snapshot(1,{})["query_impact_v2"]["tenants"]["T"]["gain"] == 100


def test_unmatched_instance_and_reset():
    x = history()
    x.record_recovery("1","other","m",.05)
    v = x.snapshot(1,{})["query_impact_v2"]
    assert v["unmatched_recoveries"] == 1 and v["tenants"]["T"]["harm"] is None
    x.reset()
    assert not x.snapshot(1,{})["query_impact_v2"]["tenants"]


def test_hypothetical_quota_flag():
    x = history()
    assert x.snapshot(4,{str(k):1 for k in range(40)})["query_impact_v2"]["quota_oversubscribed"]
    assert sum(quotas(4,{},list(map(str,range(40)))).values())==40


def test_missing_reference_is_unknown():
    v = Impact("ms","isolated")
    v.add(2., None)
    assert v.snapshot()["gain"] is None and v.snapshot()["harm"] is None


def test_reserved_metadata_has_no_effect(tmp_path):
    from audit228 import Audit228
    Audit = Audit228.Audit
    r = SimpleNamespace(rid="a",sid="A",version=0)
    views=[]
    for weight in (None,1,3,1000):
        path=tmp_path/"trial"
        a=Audit(path,weight)
        a.begin(1,0.)
        a.release(r,"B",0,True,.02)
        a.action("prefill",[r],.08)
        a.file.close()
        f=tmp_path/"trial.actions.csv.gz"
        with gzip.open(f) as stream:
            views.append((stream.read(),a.counts,a.durations))
        f.unlink()
    assert all(v==views[0] for v in views)
    assert Relation("1","A","take")==Relation("1","A","take",weight=3)


@pytest.mark.parametrize("w",[0,-1,True,float("nan"),float("inf")])
def test_invalid_relation(w):
    with pytest.raises(ValueError):
        Relation("1","A","take",weight=w)
