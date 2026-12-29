"""Configuration boundaries and archived I/O. No model, service or simulated latency."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import pytest

from pipeline import Pipeline
AbcBaseline = Pipeline.AbcBaseline
from report import PlannerGate as planner_gate

abc = AbcBaseline()


def archive():
    if not (abc.PLAN/"events.jsonl").is_file():
        pytest.skip("sealed handoff1 archive not mounted")
    return abc.PLAN


def test_only_declared_factors_change(monkeypatch):
    monkeypatch.setenv("MEMT_FAKE_OVERRIDE","1")
    monkeypatch.setenv("SGLANG_BIN","/invalid")
    a,b,c=map(abc.configuration,"ABC")
    assert {k for k in a if a[k]!=b[k]}=={"MEMT_VDQ_OBJECTIVE","MEMT_VDQ_SLO_PROFILE"}
    assert {k for k in b if b[k]!=c[k]}==set(abc.TOGGLES)
    assert a.keys()==b.keys()==c.keys()
    assert all(v["MEMT_ADAPTIVE_BUDGET"]=="0" for v in (a,b,c))
    for arm in "ABC":
        env=abc.environment(arm,abc.DEFAULT_TREE,"",31800)
        assert not {"MEMT_ABC_RUN","SGLANG_BIN","MEMT_FAKE_OVERRIDE"}&env.keys()
        assert env["CUDA_VISIBLE_DEVICES"]==""
    with pytest.raises(ValueError):
        abc.configuration("other")


@pytest.mark.parametrize("arm",list("ABC"))
def test_real_cli_and_planner(monkeypatch,arm,tmp_path,capsys):
    from pipeline import Pipeline
    for k in list(os.environ):
        if k.startswith("MEMT_"):
            monkeypatch.delenv(k)
    for k,v in abc.configuration(arm).items():
        monkeypatch.setenv(k,v)
    monkeypatch.setattr(sys,"argv",abc.client_args(arm,31800,tmp_path))
    args=Pipeline().arguments()
    assert args.require_joint_planner and args.baseline_arm==arm and args.plan==abc.PLAN
    abc.check_arm(arm)
    got=json.loads(capsys.readouterr().out.splitlines()[-1])
    assert got["profile"]==args.slo_profile==("length" if arm=="A" else "off")
    assert got["shared_ledger"] and got["runtime"]["prefix_preview"] is (arm=="C")
    assert not got["contract"]["mismatch"] and not got["runtime"]["receive_retry"]


def test_historical_control_labels_and_outputs():
    archive()
    if not (abc.TRACE/"corpus.jsonl").is_file():
        pytest.skip("mixed trace not mounted")
    items=abc.check_replay()
    assert [entry["matches_C_switches"] for entry in items]==[True,False,False,True]
    assert {entry["io"] for entry in items}=={"1bcde85894f1eb2fc0addfa33af2f5609d21dff8a9c3cb96499f40a44976a911"}
    assert [x["ledger"]["observed_delta"]["started"] for x in items if x["ledger"]]==[227,227]


@pytest.mark.parametrize("case",["policy","width","preview","traffic","missing","other_arm"])
def test_reject_unpaired_evidence(case):
    root=archive()
    snap=abc.read(root/"before.json")
    vdq=snap["/memt/vdq"]
    record=abc.read(root/"run.json")
    contract=record["slo_contract"]
    if case=="policy":
        vdq["policy"]="other"
    elif case=="width":
        vdq["decode_width"]+=1
    elif case=="preview":
        vdq["service_plan"]["runtime_policy"]["prefix_preview"]=False
    elif case=="missing":
        del vdq["service_plan"]["runtime_policy"]["prefix_preview"]
    elif case=="traffic":
        evidence=record["planner_evidence"]
        for k in ("admitted","started","prefill"):
            evidence["observed_delta"][k]+=1
        with pytest.raises(ValueError,match="cross-traffic"):
            abc.verify_counts(evidence)
        return
    with pytest.raises(ValueError):
        planner_gate.identity(snap,contract,baseline_arm="B" if case=="other_arm" else "C")


def test_event_identity_is_independent_of_finish_order():
    rows=[json.loads(x) for x in (archive()/"events.jsonl").read_text().splitlines()]
    digest=abc.io_fingerprint(rows)
    assert abc.io_fingerprint(rows[::-1])==digest
    assert abc.io_fingerprint([dict(rows[0],output_sha256="0"*64)]+rows[1:])!=digest
    for invalid in [rows[:-1],rows[1:]+[rows[-1]], [dict(rows[0],tenant="changed")]+rows[1:],
                    [dict(rows[0],output_sha256="g"*64)]+rows[1:]]:
        with pytest.raises(ValueError):
            abc.io_fingerprint(invalid)


def test_capture_limited_to_claimed_window(monkeypatch,tmp_path):
    from test_p0_observer import sessions
    from test_service223 import policy
    worker=sessions()
    p=policy()
    original=lambda items:items
    scheduler=NS(vdq=p,memory=NS(runtime=NS(worker_sessions=worker)),process_input_requests=original)
    ticks=iter(range(0,10**10,200_000_000))
    monkeypatch.setattr(abc,"time",NS(monotonic_ns=lambda:next(ticks)))
    abc.install_capture(scheduler,tmp_path)
    assert scheduler.process_input_requests(["warmup"])==["warmup"]
    assert p.planner.decision_trace is worker.lifecycle_trace is None
    (tmp_path/"start-capture").touch()
    scheduler.process_input_requests([])
    assert abc.read(tmp_path/"capture-ready.json")==dict(worker=os.getpid(),run=tmp_path.name)
    assert p.planner.decision_trace.resource_source is scheduler and worker.lifecycle_trace is not None
    (tmp_path/"seal").touch()
    scheduler.process_input_requests([])
    data=abc.read(tmp_path/"receipts.json")["p0"]
    assert data["capture_intact"] and not any(data["dropped"].values())
    assert scheduler.process_input_requests is original
    assert p.planner.decision_trace is worker.lifecycle_trace is None


def test_diagnostic_and_run_reuse_guards(monkeypatch,tmp_path):
    monkeypatch.setattr(abc,"RUNS",tmp_path)
    root=abc.run_path("diag-1")
    root.mkdir()
    abc.write(root/"design.json",dict(capture=True))
    abc.write(root/"outcomes.json",dict(diagnostic=True))
    with pytest.raises(ValueError,match="diagnostic"):
        abc.compare(["diag-1"]*3)
    for invalid in ("","../abc","/tmp","--","a b"):
        with pytest.raises(ValueError):
            abc.run_path(invalid)
    with pytest.raises(ValueError,match="acknowledge"):
        abc.wait_record(root/"absent",timeout=0)

def test_archived_pair_closes_all_endpoints():
    left=archive()
    right=abc.SOURCE/"guard4_target"
    forward=abc.paired_queries(left,right)
    backward=abc.paired_queries(right,left)
    for metric,v in forward.items():
        reverse=backward[metric]
        assert v["faster"]+v["slower"]+v["same"]==163
        assert v["slower"]==reverse["faster"]
        assert v["median_delta_ms"]==-reverse["median_delta_ms"]
        assert v["tenant_count"]==34
        assert v["worst_set_overlap"]==reverse["worst_set_overlap"]
        assert v["p99_ms"]==reverse["p99_ms"][::-1]
    assert forward["service_ttft"]["slower"]==89
    assert forward["service_ttft"]["worst_set_overlap"]==0
    assert forward["completion"]["slower"]==131
    assert forward["completion"]["slower_tenants"]==29
