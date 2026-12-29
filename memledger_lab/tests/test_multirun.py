import json
import sys
from pathlib import Path
from types import SimpleNamespace

LAB = Path(__file__).resolve().parents[1]
if str(LAB) not in sys.path:
    sys.path.insert(0, str(LAB))

from pipeline import Pipeline
MultiRun = Pipeline.MultiRun
from pipeline import Versions

multirun = MultiRun()


def _write_run(directory, *, ttft_p95, tenant_p95, capacity=None, config_hash="cfg"):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "run.json").write_text(
        json.dumps(
            {
                "complete": True,
                "seconds": 10.0,
                "configuration": {"sha256": config_hash},
                "capabilities": {"capacity": capacity or {"adaptive_budget": {"enabled": False}}},
            }
        )
    )
    rows = [
        {"scope": "all", "ttft_p50_ms": ttft_p95 / 2, "ttft_p95_ms": ttft_p95},
        {"scope": "u-a", "ttft_p95_ms": tenant_p95[0]},
        {"scope": "u-b", "ttft_p95_ms": tenant_p95[1]},
    ]
    (directory / "summary.json").write_text(json.dumps({"rows": rows}))


def test_environment_snapshot_filters_runtime_keys_and_redacts_secrets():
    env = {
        "MEMT_RESIDENT_SLOTS": "8",
        "MEMT_TENANT_KEYS": "secret",
        "MEMT_MIN_KV_TOKENS": "2048",
        "SGLANG_FOO": "1",
        "CHUNKED_PREFILL_SIZE": "512",
        "HOME": "/home/lxy",
    }
    snap = Versions.environment_snapshot(env)
    assert snap == {
        "CHUNKED_PREFILL_SIZE": "512",
        "MEMT_MIN_KV_TOKENS": "2048",
        "MEMT_RESIDENT_SLOTS": "8",
        "MEMT_TENANT_KEYS": "<redacted>",
        "SGLANG_FOO": "1",
    }


def test_configuration_snapshot_hashes_trace_plan_and_is_deterministic(tmp_path):
    trace = tmp_path / "trace"
    trace.mkdir()
    (trace / "manifest.json").write_text('{"hashes": {}}')
    plan = tmp_path / "plan"
    plan.mkdir()
    (plan / "plan.json").write_text('{"schema": "x"}')
    (plan / "plan.jsonl").write_text('{"session_key":"a"}\n')
    overlay = tmp_path / "manifest.json"
    overlay.write_text('{"source_of_truth":"overlay"}')
    first = Versions.configuration_snapshot(
        trace_root=trace, plan_root=plan, overlay_manifest=overlay, environ={}
    )
    second = Versions.configuration_snapshot(
        trace_root=trace, plan_root=plan, overlay_manifest=overlay, environ={}
    )
    assert first == second
    assert set(first["hashes"]) == {
        "trace_manifest_sha256",
        "plan_manifest_sha256",
        "plan_jsonl_sha256",
        "overlay_manifest_sha256",
    }


def test_summarize_and_aggregate_runs_report_median_and_tenant_tail(tmp_path):
    _write_run(tmp_path / "r1", ttft_p95=100.0, tenant_p95=(100.0, 300.0))
    _write_run(tmp_path / "r2", ttft_p95=200.0, tenant_p95=(200.0, 600.0))
    first = multirun.summarize_run(tmp_path / "r1")
    second = multirun.summarize_run(tmp_path / "r2")
    assert first["tenant_metrics"]["median_tenant_p95_ms"] == 200.0
    assert first["tenant_metrics"]["max_tenant_p95_ms"] == 300.0
    assert first["tenant_metrics"]["worst_tenant_p95_ratio"] == 1.5
    aggregate, tenant_aggregate = multirun.aggregate_runs([first, second])
    assert aggregate["ttft_p95_ms"]["median"] == 150.0
    assert aggregate["ttft_p95_ms"]["min"] == 100.0
    assert aggregate["ttft_p95_ms"]["max"] == 200.0
    assert tenant_aggregate["worst_tenant_p95_ratio"]["median"] == 1.5


def test_summarize_run_reports_resource_and_service_fairness(tmp_path):
    run = tmp_path / "r1"
    run.mkdir()
    (run / "run.json").write_text(
        json.dumps({"complete": True, "seconds": 10.0, "configuration": {}})
    )
    rows = [
        {"scope": "all", "ttft_p50_ms": 100.0, "ttft_p95_ms": 200.0},
        {"scope": "u-a", "queries": 10, "ttft_p95_ms": 100.0},
        {"scope": "u-b", "queries": 10, "ttft_p95_ms": 300.0},
        {"scope": "u-c", "queries": 2, "ttft_p95_ms": 1000.0},
    ]
    (run / "summary.json").write_text(json.dumps({"rows": rows}))
    (run / "after.json").write_text(
        json.dumps(
            {
                "/memt/stats": {
                    "tenant_resources": {
                        "fairness": {
                            "jain_resource": 0.91,
                            "jain_demand_relative": 0.8,
                            "worst_share_ratio": 1.7,
                            "share_ratio_median": 1.05,
                            "service": {"jain_service": 0.88},
                        }
                    }
                }
            }
        )
    )
    summarized = multirun.summarize_run(run)
    metrics = summarized["tenant_metrics"]
    assert metrics["jain_tenant_ttft_p95"] == 0.8
    assert metrics["worst_eligible_tenant_p95_ratio"] == 1.5
    assert metrics["resource_jain"] == 0.91
    assert metrics["resource_jain_demand_relative"] == 0.8
    assert metrics["resource_jain_service"] == 0.88
    assert metrics["resource_worst_share_ratio"] == 1.7
    assert metrics["resource_share_ratio_median"] == 1.05
    _, tenant_aggregate = multirun.aggregate_runs([summarized])
    assert tenant_aggregate["jain_tenant_ttft_p95"]["median"] == 0.8
    assert tenant_aggregate["resource_jain"]["median"] == 0.91


def test_multirun_invokes_repeats_and_writes_configuration_snapshot(tmp_path):
    trace = tmp_path / "trace"
    trace.mkdir()
    (trace / "manifest.json").write_text('{"hashes": {}}')
    out = tmp_path / "multi"
    args = SimpleNamespace(
        url="http://127.0.0.1:30000",
        trace=trace,
        plan=None,
        out=out,
        label="exp",
        runs=2,
        timeout=30,
        python="/usr/bin/python3",
    )
    snapshot_hash = Versions.configuration_snapshot(trace_root=trace)["sha256"]
    commands = []

    def fake_invoke(command, capture_output, text):
        commands.append(command)
        run_dir = Path(command[command.index("--out") + 1])
        value = 100.0 if len(commands) == 1 else 200.0
        _write_run(
            run_dir,
            ttft_p95=value,
            tenant_p95=(value, value * 2),
            config_hash=snapshot_hash,
        )
        return SimpleNamespace(returncode=0, stdout="ok", stderr="")

    metadata = multirun.run_multirun(args, ["--timeline"], invoke=fake_invoke)
    assert len(commands) == 2
    assert all("--timeline" in command for command in commands)
    assert metadata["complete"] is True
    assert metadata["runs_completed"] == 2
    assert metadata["configuration_sha256"] == snapshot_hash
    assert metadata["configuration_consistent"] is True
    assert metadata["server_capacity_consistent"] is True
    assert metadata["aggregate"]["ttft_p95_ms"]["median"] == 150.0
    assert (out / "multirun.json").is_file()
    assert (out / "run-01.log").is_file()
