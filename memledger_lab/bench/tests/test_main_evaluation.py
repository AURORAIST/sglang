"""Checks for the normal main service and the shared timeline report."""
import sys

import pytest

from pipeline import Pipeline
AbcBaseline = Pipeline.AbcBaseline
MainService = Pipeline.MainService
from report import TailEvaluation
evaluate_run = TailEvaluation.evaluate_run
modules = TailEvaluation.modules
query_latency_attribution = TailEvaluation.query_latency_attribution
read = TailEvaluation.read

experiment = AbcBaseline()
service = MainService()


def history(label="handoff1",number=1):
    root=experiment.LAB/"results/tail"/label/"trial"/f"guard{number}_target"
    if not (root/"run.json").is_file() or not (experiment.TRACE/"corpus.jsonl").is_file():
        pytest.skip("real trace and evidence not mounted")
    return root


def test_main_service_is_independent_of_ablation_and_hooks(monkeypatch):
    monkeypatch.setenv("MEMT_VDQ_GAP_MS","55")
    monkeypatch.setenv("MEMT_ABC_RUN","old")
    monkeypatch.setenv("PYTHONPATH","/old")
    cfg=service.configuration()
    env=service.environment(cfg,experiment.DEFAULT_TREE,"",30000)
    assert cfg==experiment.configuration("C")
    assert tuple(env[k] for k in ("MEMT_RESIDENT_SLOTS","MEMT_CANDIDATE_SLOTS","MEMT_HOST_SLOTS"))==("4","2","21")
    assert env["MEMT_SLOT_POLICY"]=="lazy" and env["MEMT_AUTO_EVICT"]=="1"
    assert env["MEMT_ADAPTIVE_BUDGET"]=="0"
    assert cfg["MEMT_VDQ_SLO_PROFILE"]=="off" and cfg["MEMT_VDQ_OBJECTIVE"]=="tail"
    assert all(k not in env for k in ("MEMT_VDQ_GAP_MS","MEMT_ABC_RUN","PYTHONPATH"))
    assert env["CUDA_VISIBLE_DEVICES"]==""
    with pytest.raises(ValueError):
        service.configuration(window=False)
    assert service.configuration(retry_slot=False)["MEMT_RETRY_SLOT_CONFLICT"]=="0"


def test_query_latency_attribution_separates_admission_wait():
    events=[
        dict(op="query",ok=True,tenant="t",session_key="s#0#0",turn=0,
             start_ms=10.0,query_call_ms=15.0,admission_wait_ms=100.0,
             ttft_ms=20.0,first_token_ms=135.0),
        dict(op="query",ok=True,tenant="t",session_key="s#0#1",turn=1,
             start_ms=200.0,query_call_ms=205.0,admission_wait_ms=0.0,
             ttft_ms=40.0,first_token_ms=245.0),
        dict(op="commit",ok=True),
    ]
    result=query_latency_attribution(events,slow_ms=100.0)
    assert result["queries"]==2
    assert result["parts_ms"]==dict(ttft_ms=170.0,pre_call_ms=10.0,
                                    admission_wait_ms=100.0,service_ttft_ms=60.0)
    assert result["slow_queries"]==1
    assert result["slowest"][0]["admission_wait_ms"]==100.0
    assert result["slow_shares"]["admission_wait_ms"]==pytest.approx(100/125,abs=1e-4)


def test_query_latency_attribution_splits_server_wait_from_model_time():
    events=[
        dict(op="query",ok=True,tenant="t",session_key="s#0#0",turn=0,
             start_ms=10.0,query_call_ms=15.0,admission_wait_ms=100.0,
             ttft_ms=320.0,first_token_ms=435.0,
             server_admission_wait_ms=300.0,server_queue_wait_ms=240.0,
             server_capacity_wait_ms=260.0,server_capacity_attempt_ms=20.0,
             server_restore_wait_ms=30.0,server_other_wait_ms=10.0),
        dict(op="query",ok=True,tenant="t",session_key="s#0#1",turn=1,
             start_ms=500.0,query_call_ms=505.0,admission_wait_ms=0.0,
             ttft_ms=140.0,first_token_ms=645.0,
             server_admission_wait_ms=100.0,server_queue_wait_ms=80.0,
             server_capacity_wait_ms=80.0,server_capacity_attempt_ms=0.0,
             server_restore_wait_ms=20.0,server_other_wait_ms=0.0),
    ]
    result=query_latency_attribution(events,slow_ms=200.0)
    assert result["queries"]==2
    assert result["server_partition"]["complete"] is True
    assert result["parts_ms"]["ttft_ms"]==570.0
    assert result["parts_ms"]["server_admission_wait_ms"]==400.0
    assert result["parts_ms"]["server_queue_wait_ms"]==320.0
    assert result["parts_ms"]["server_capacity_attempt_ms"]==20.0
    assert result["parts_ms"]["server_restore_wait_ms"]==50.0
    assert result["parts_ms"]["server_other_wait_ms"]==10.0
    assert result["parts_ms"]["model_ttft_ms"]==60.0
    assert result["partition_ms"]==dict(pre_call_ms=10.0,
        client_admission_wait_ms=100.0,server_queue_wait_ms=320.0,
        server_restore_wait_ms=50.0,server_capacity_attempt_ms=20.0,
        server_other_wait_ms=10.0,model_ttft_ms=60.0)
    assert sum(result["partition_ms"].values())==pytest.approx(570.0)
    assert result["slowest"][0]["server_queue_wait_ms"]==240.0
    assert result["slowest"][0]["model_ttft_ms"]==20.0
    assert result["slow_partition_shares"]["server_queue_wait_ms"]==pytest.approx(240/425,abs=1e-4)


def test_main_requires_actual_module_and_capacity_evidence():
    snap=read(history()/"before.json")
    # The archived 21-slot run stays valid evidence for its original deployment.
    gpu=snap["/memt/vdq"]["tiers"]["resources"]["gpu"]
    assert gpu["capacity_slots"]==21
    with pytest.raises(ValueError,match="capacity drift: gpu"):
        service.verify_main(snap)
    gpu["capacity_slots"]=4
    with pytest.raises(ValueError,match="capacity drift: dram"):
        service.verify_main(snap)
    snap["/memt/vdq"]["tiers"]["resources"]["dram"]["capacity_slots"]=37
    slots=snap["/memt/stats"]["slot_observation"]
    slots["published_capacity_slots"]=4
    caps=read(history()/"run.json")["capabilities"]
    capacity=caps["capacity"]
    with pytest.raises(ValueError,match="capacity drift: declared"):
        service.verify_main(snap,capabilities=caps)
    capacity["declared"]["resident_slots"]=4
    effective=capacity["effective"]
    size=effective["session_bytes"]
    effective.update(resident_slots=4,published_budget_slots=4,host_slots=37,host_bytes=37*size,
                     published_state_bytes=4*size,gpu_state_bytes=6*size)
    service.verify_main(snap,capabilities=caps)
    effective["host_slots"]=21
    with pytest.raises(ValueError,match="capacity drift: effective"):
        service.verify_main(snap,capabilities=caps)
    slots["candidate_capacity_slots"]=3
    with pytest.raises(ValueError,match="capacity drift: physical slots"):
        service.verify_main(snap)
    slots["candidate_capacity_slots"]=2
    with pytest.raises(ValueError,match="second receive"):
        service.verify_main(read(history(number=2)/"before.json"))
    snap["/memt/vdq"]["tiers"]["resources"]["gpu"]["capacity_slots"]+=1
    with pytest.raises(ValueError,match="capacity"):
        service.verify_main(snap)


def test_main_ordinary_cli_has_no_arm(monkeypatch):
    from pipeline import Pipeline
    monkeypatch.setattr(sys,"argv",["pipeline.py","run","--trace","t","--plan","p","--out","o",
                                   "--slo-profile","off"])
    args=Pipeline().arguments()
    assert args.slo_profile=="off" and not hasattr(args,"baseline_arm")
    monkeypatch.setattr(sys,"argv",["pipeline.py","serve","--tree","runtime","--check-only"])
    args=Pipeline().arguments()
    assert args.check_only and args.device is None and not hasattr(args,"baseline_arm")


@pytest.mark.parametrize("name,queries,commits,scans,orders",[
    ("handoff1",163,64,277,486),("dayrepair1",3584,1416,7927,12809)])
def test_three_sections_and_no_false_benefit(name,queries,commits,scans,orders):
    report=evaluate_run(experiment.TRACE,history(name))
    assert set(report)=={"data","model","evaluation"}
    counts=report["data"]["counts"]
    scheduling=report["model"]["scheduling"]
    assert counts["query"]==queries and counts.get("commit",0)==commits
    assert scheduling["scans"]==scans and scheduling["scored_orders"]==orders
    assert scheduling["ledger"]["observed_delta"]["started"]==queries+commits
    assert report["model"]["execution"]["first_span_accuracy"] is None
    assert report["model"]["lifecycle"]["release"]=="unknown"
    assert report["evaluation"]["user_benefit_rate"] is None
    assert report["evaluation"]["observed"]["valid_queries"]==queries


@pytest.mark.parametrize("corrupt",["counters","drift","ledger","other_run"])
def test_fail_on_unmatched_module_evidence(corrupt):
    root=history()
    before,after=(read(root/p) for p in ("before.json","after.json"))
    meta=read(root/"run.json")
    p=after["/memt/vdq"]["service_plan"]
    if corrupt=="counters":
        p["counters"]["heads_priced_for_order"]=1
    elif corrupt=="drift":
        p["runtime_policy"]["receive_retry"]=True
    elif corrupt=="ledger":
        meta["planner_evidence"]["observed_delta"]["started"]+=1
    else:
        meta["plan"]["query"]+=1
    with pytest.raises(ValueError):
        modules(before,after,meta["slo_contract"],meta["plan"],meta["planner_evidence"])
