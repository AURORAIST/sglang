"""Cross-module invariants of the production scheduler, CPU only."""
from types import SimpleNamespace as Obj
import pytest
from sglang.srt.memory.params import Params
from sglang.srt.memory.scheduler.service_plan import ServicePlanner
from sglang.srt.memory.scheduler.execution_window import ExecutionOptions


def bind(params, config):
    planner = ServicePlanner(Obj(params=params))
    scheduler = Obj(ps=Obj(attn_tp_size=1), enable_overlap=False, enable_lora=False,
                    memory=Obj(retain_kv=True), enable_hicache_storage=False,
                    server_args=Obj(chunked_prefill_size=-1))
    planner.bind_runtime(scheduler, environment=config)
    return planner


@pytest.mark.parametrize("params", [Params(objective="slack_fit"),
    Params(objective="tail", slo_profile="off", ttft_ms=None, gap_ms=None)])
@pytest.mark.parametrize("name,key", [
    ("EXECUTION_WINDOW", "window"), ("KV_PRESSURE_ONLY", "kv_pressure_only"),
    ("RETRY_SLOT_CONFLICT", "retry_slot"), ("INLINE_RETIREMENT", "inline"),
    ("EXPERIMENT_TERMINAL_HANDOFF", "handoff")])
def test_each_feature_is_independent(params, name, key):
    disabled = bind(params, {"MEMT_VDQ_OBJECTIVE": params.objective}).runtime_policy()
    keys = {"window", "kv_pressure_only", "retry_slot", "inline", "handoff", "prepared_ingress"}
    assert not any(disabled[k] for k in keys)
    p = bind(params, {"MEMT_" + name: "1"})
    active = {k for k in keys if p.runtime_policy()[k]}
    assert active == ({key, "handoff"} if key == "inline" else {key})
    assert p.allow_kv_reclaim(None) == (key != "kv_pressure_only")
    assert p.p.params is params


def test_preparation_needs_timing_and_respects_work_limits():
    with pytest.raises(ValueError):
        ExecutionOptions(prepared_ingress=True)
    p = bind(Params(), {"MEMT_EXECUTION_WINDOW":"1", "MEMT_PREPARED_INGRESS":"1",
                        "MEMT_COMMIT_WINDOW_TOKENS":"256", "MEMT_QUERY_WINDOW_TOKENS":"1024"})
    assert (p.execution_window.commit, p.execution_window.query) == (256, 1024)
    assert p.prepared_ingress and not p.retry_slot_conflict and p.delivery is None


def test_disabled_contract_still_checks_fairness():
    with pytest.raises(ValueError, match="fairness"):
        Params(objective="tail", slo_profile="off", ttft_ms=None, gap_ms=None,
               fairness_interval_ms=0)
