"""Unified tenant attribution and the read-only tenant resource ledger."""

from types import SimpleNamespace

import pytest

from sglang.srt.ledger.accounting.ledger import Ledger
from sglang.srt.ledger.accounting.stores import MemoryStore
from sglang.srt.ledger.scoped import ScopedLedger
from sglang.srt.memory.ledger import stats as stats_module
from sglang.srt.memory.ledger.tenant_resources import TenantResources
build_tenant_resources = TenantResources.build_tenant_resources
compute_fairness = TenantResources.compute_fairness


def _account():
    return stats_module.MemoryStatsRegistry(ledger=Ledger(store=MemoryStore()))


def test_retired_session_keeps_tenant_attribution_until_flush():
    store = _account()
    store.bind("s1", "acme", instance="i1")
    store.record_query("s1", tokens_read=10, tenant_id="acme")
    store.record_commit("s1", tokens_written=20, tenant_id="acme")
    store.record_migration(
        "s1", "m1", "restore", {"bytes": 64, "duration": 0.25}, tenant_id="acme"
    )
    # This is the close order used by the worker's accounting pass.
    store.forget_tenant("s1")
    store.release("s1")

    view = store.get_stats()
    assert view["retired"]["s1"]["tenant_id"] == "acme"
    assert "acme" in view["tenants"]
    assert "default" not in view["tenants"]
    ledger = view["tenant_resources"]
    assert ledger["read_only"] is True
    row = ledger["tenants"]["acme"]
    assert row["queries"] == 1 and row["commits"] == 1
    assert row["migration_s"] == pytest.approx(0.25)
    assert row["restore_s"] == pytest.approx(0.25)
    assert row["restore_bytes"] == 64
    assert ledger["totals"]["queries"] == 1

    store.flush_retired()
    assert store.tenant("s1") == "default"
    assert store.get_stats()["retired"] == {}


def test_reused_session_identifier_rebinds_retired_tenant():
    store = _account()
    store.bind("s1", "acme", instance="i1")
    store.forget_tenant("s1")
    store.release("s1")
    assert store.tenant("s1") == "acme"

    store.bind("s1", "beta", instance="i2")
    view = store.get_stats()
    assert view["sessions"]["s1"]["tenant_id"] == "beta"
    assert view["retired"] == {}


def test_scoped_ledger_aggregates_directional_migrations_and_residency():
    ledger = ScopedLedger()
    ledger.record("create", "acme", "s1", instance="i1", ts_ns=1_000_000_000)
    ledger.record(
        "residency",
        "acme",
        "s1",
        instance="i1",
        tier="matrix",
        quantities={"bytes": 100},
        ts_ns=1_000_000_000,
    )
    ledger.record(
        "residency",
        "acme",
        "s1",
        instance="i1",
        tier="host",
        quantities={"bytes": 50},
        ts_ns=1_000_000_000,
    )
    ledger.record(
        "evict",
        "acme",
        "s1",
        instance="i1",
        quantities={"bytes": 80, "seconds": 0.25},
        detail={"direction": "d2h"},
        ts_ns=2_000_000_000,
    )
    ledger.record(
        "restore",
        "acme",
        "s1",
        instance="i1",
        quantities={"bytes": 80, "seconds": 0.5},
        detail={"direction": "h2d"},
        ts_ns=2_000_000_000,
    )
    ledger.record(
        "residency",
        "acme",
        "s1",
        instance="i1",
        tier="matrix",
        quantities={"bytes": 0},
        ts_ns=2_000_000_000,
    )
    ledger.record(
        "residency",
        "acme",
        "s1",
        instance="i1",
        tier="host",
        quantities={"bytes": 0},
        ts_ns=2_000_000_000,
    )

    bucket = ledger.snapshot()["tenants"]["acme"]
    assert bucket["migrations"] == 2
    assert bucket["migration_bytes"] == 160
    assert bucket["migration_seconds"] == pytest.approx(0.75)
    assert bucket["evict_bytes"] == 80
    assert bucket["evict_seconds"] == pytest.approx(0.25)
    assert bucket["restore_bytes"] == 80
    assert bucket["restore_seconds"] == pytest.approx(0.5)
    assert bucket["residency"]["matrix"]["byte_s"] == pytest.approx(100.0)
    assert bucket["residency"]["host"]["byte_s"] == pytest.approx(50.0)


def test_build_tenant_resources_merges_sources_without_double_counting():
    tenants = {
        "acme": {
            "queries": 2,
            "commits": 1,
            "tokens_read": 100,
            "tokens_written": 50,
            "migrations": 1,
            "migration_bytes": 80,
            "migration_seconds": 0.25,
        }
    }
    scoped_tenants = {
        "acme": {
            "conversations": 1,
            "queries": 2,
            "commits": 1,
            "tokens_read": 100,
            "tokens_written": 50,
            "tokens_reused": 30,
            "tokens_recomputed": 5,
            "migrations": 1,
            "migration_bytes": 80,
            "migration_seconds": 0.25,
            "evict_bytes": 80,
            "evict_seconds": 0.25,
            "restore_bytes": 0,
            "restore_seconds": 0.0,
            "residency": {
                "matrix": {"byte_s": 12.0, "seconds": 1.0},
                "host": {"byte_s": 4.0, "seconds": 1.0},
            },
        }
    }
    planner = {
        "acme": {
            "compute": 3.0,
            "extend": 2.0,
            "decode": 1.0,
            "kv": 0.25,
            "publish": 0.5,
            "slot_s": 2.0,
            "mem": 0.4,
            "writeback": 0.1,
        }
    }
    placement = {
        "gpu": {"capacity_slots": 8, "used_slots": {"acme": 2}},
        "dram": {"capacity_slots": 32, "used_slots": {"acme": 1}},
        "kv_tokens": None,
    }

    ledger = build_tenant_resources(
        tenants=tenants,
        scoped_tenants=scoped_tenants,
        planner_resources=planner,
        residency=placement,
    )
    row = ledger["tenants"]["acme"]
    assert row["queries"] == 2
    assert row["sessions"] == 1
    assert row["tokens_reused"] == 30
    assert row["tokens_recomputed"] == 5
    assert row["compute_s"] == pytest.approx(3.0)
    assert row["extend_s"] == pytest.approx(2.0)
    assert row["decode_s"] == pytest.approx(1.0)
    assert row["kv_hold_s"] == pytest.approx(0.25)
    assert row["publish_s"] == pytest.approx(0.5)
    assert row["gpu_slot_s"] == pytest.approx(2.0)
    assert row["gpu_slot_fraction_s"] == pytest.approx(0.4)
    assert row["writeback_s"] == pytest.approx(0.1)
    assert row["evict_s"] == pytest.approx(0.25)
    assert row["evict_bytes"] == 80
    assert row["gpu_state_bytes_s"] == pytest.approx(12.0)
    assert row["host_state_bytes_s"] == pytest.approx(4.0)
    assert row["live_gpu_slots"] == 2
    assert row["live_host_slots"] == 1
    assert ledger["capacity"] == {
        "gpu_slots": 8,
        "host_slots": 32,
        "kv_tokens": None,
    }
    assert ledger["totals"]["compute_s"] == pytest.approx(3.0)
    assert ledger["totals"]["gpu_slot_s"] == pytest.approx(2.0)
    assert ledger["totals"]["sessions"] == 1


def test_build_tenant_resources_falls_back_to_resource_seconds_and_bounds():
    ledger = build_tenant_resources(
        tenants={"a": {"queries": 1}, "b": {"queries": 2}},
        resource_seconds={"b": {"slot_s": 1.0, "mem": 0.2, "writeback": 0.5}},
        max_tenants=1,
    )
    assert "a" in ledger["tenants"]
    assert "b" not in ledger["tenants"]
    row = ledger["tenants"]["__other__"]
    assert row["queries"] == 2
    assert row["gpu_slot_s"] == pytest.approx(1.0)
    assert row["gpu_slot_fraction_s"] == pytest.approx(0.2)
    assert row["writeback_s"] == pytest.approx(0.5)
    assert ledger["overflow_tenants"] == 1


def test_vdq_records_phase_and_raw_slot_seconds():
    from sglang.srt.memory.ledger.cost import DECODE, PREFILL, Action
    from sglang.srt.memory.params import Params
    from sglang.srt.memory.scheduler.vdq import VdqScheduler

    policy = VdqScheduler(
        Params.from_env(),
        lambda req: req.session_id,
        lambda session: session.split("#", 1)[0],
        lambda batch: batch.action,
    )
    req = SimpleNamespace(
        rid="r1",
        session_id="acme#0#0",
        origin_input_ids=[1, 2, 3, 4],
        output_ids=[1, 2],
    )
    decode_batch = SimpleNamespace(reqs=[req], action=Action(DECODE, 0, 1))
    policy.on_batch(decode_batch, 0.5)

    extend_req = SimpleNamespace(
        rid="r2",
        session_id="acme#0#0",
        origin_input_ids=[1, 2, 3, 4],
        output_ids=[],
    )
    extend_batch = SimpleNamespace(reqs=[extend_req], action=Action(PREFILL, 4, 1))
    policy.on_batch(extend_batch, 1.0)

    usage = policy.planner.usage["acme"]
    assert usage["compute"] == pytest.approx(1.5)
    assert usage["decode"] == pytest.approx(0.5)
    assert usage["extend"] == pytest.approx(1.0)

    policy.settle_resources(10.0, {"acme": 2, "beta": 1}, 8, {"acme": 0.3})
    policy.settle_resources(12.0, {"acme": 1}, 8, {})
    assert policy.resource_time["acme"]["slot_s"] == pytest.approx(4.0)
    assert policy.resource_time["acme"]["mem"] == pytest.approx(0.5)
    assert policy.resource_time["acme"]["writeback"] == pytest.approx(0.3)
    assert policy.resource_time["beta"]["slot_s"] == pytest.approx(2.0)
    assert policy.planner.usage["acme"]["slot_s"] == pytest.approx(4.0)


def test_get_stats_attaches_tenant_resources_with_scheduler_view():
    store = _account()
    store.bind("s1", "u-test", instance="i1")
    store.record_query("s1", tokens_read=10, tenant_id="u-test")

    class _Residency:
        def tenant_resources(self, tenant_of):
            return {
                "gpu": {
                    "capacity_slots": 8,
                    "used_slots": {"u-test": 1},
                },
                "dram": {"capacity_slots": 32, "used_slots": {}},
                "kv_tokens": None,
            }

    residency = _Residency()
    runtime = SimpleNamespace(
        worker_sessions=SimpleNamespace(residency=residency)
    )
    scheduler = SimpleNamespace(
        memory=SimpleNamespace(runtime=runtime),
        ps=SimpleNamespace(attn_tp_rank=0),
        vdq=SimpleNamespace(
            params=None,
            resource_time={"u-test": {"slot_s": 2.0, "mem": 0.25, "writeback": 0.1}},
            planner=SimpleNamespace(
                usage={
                    "u-test": {
                        "compute": 1.5,
                        "extend": 1.0,
                        "decode": 0.5,
                        "slot_s": 2.0,
                        "mem": 0.25,
                        "writeback": 0.1,
                    }
                }
            ),
        ),
    )
    ledger = store.get_stats(scheduler=scheduler)["tenant_resources"]
    row = ledger["tenants"]["u-test"]
    assert row["queries"] == 1
    assert row["compute_s"] == pytest.approx(1.5)
    assert row["extend_s"] == pytest.approx(1.0)
    assert row["decode_s"] == pytest.approx(0.5)
    assert row["gpu_slot_s"] == pytest.approx(2.0)
    assert row["writeback_s"] == pytest.approx(0.1)
    assert row["live_gpu_slots"] == 1
    assert ledger["capacity"]["gpu_slots"] == 8


def test_compute_fairness_jain_and_share_ratio():
    resources = {
        "tenants": {
            "a": {
                "queries": 5,
                "tokens_read": 50,
                "tokens_written": 0,
                "compute_s": 3.0,
                "service_first": 10,
                "service_gaps": 10,
                "late_first": 1,
                "late_gap": 9,
            },
            "b": {
                "queries": 5,
                "tokens_read": 50,
                "tokens_written": 0,
                "compute_s": 1.0,
                "service_first": 10,
                "service_gaps": 10,
                "late_first": 0,
                "late_gap": 0,
            },
            "c": {
                "queries": 1,
                "tokens_read": 10,
                "tokens_written": 0,
                "compute_s": 0.0,
                "service_first": 3,
                "service_gaps": 2,
                "late_first": 0,
                "late_gap": 0,
            },
            "__memt_warmup__": {"queries": 3, "compute_s": 100.0},
            "__other__": {"queries": 3, "compute_s": 100.0},
        },
        "totals": {"compute_s": 4.0},
    }
    fairness = compute_fairness(resources, min_service_samples=20)
    assert fairness["included_tenants"] == 3
    assert fairness["excluded_tenants"] == ["__memt_warmup__", "__other__"]
    assert fairness["composite_dimensions"] == ["compute_s"]
    assert fairness["jain_resource"] == pytest.approx(0.533333)
    assert fairness["jain_demand_relative"] == pytest.approx(0.533333)
    assert fairness["worst_share_ratio"] == pytest.approx(1.65)
    assert fairness["worst_share_ratio_tenant"] == "a"
    assert fairness["worst_resource_tenant"] == "a"
    assert fairness["worst_resource_share"] == pytest.approx(0.75)
    assert fairness["by_dimension"]["compute_s"]["jain"] == pytest.approx(0.533333)
    row_a = fairness["tenants"]["a"]
    assert row_a["composite_share"] == pytest.approx(0.75)
    assert row_a["demand_share_queries"] == pytest.approx(5.0 / 11.0, abs=1e-6)
    assert row_a["share_ratio"] == pytest.approx(1.65)
    assert row_a["service_samples"] == 20
    assert row_a["service_compliance"] == pytest.approx(0.5)
    assert fairness["tenants"]["c"]["service_eligible"] is False
    assert fairness["service"]["eligible_tenants"] == 2
    assert fairness["service"]["low_sample_tenants"] == 1
    assert fairness["service"]["jain_service"] == pytest.approx(0.9)
    assert fairness["service"]["worst_service_tenant"] == "a"
    assert fairness["service"]["worst_service_compliance"] == pytest.approx(0.5)


def test_compute_fairness_weights_override_demand_shares():
    resources = {
        "tenants": {
            "a": {"queries": 1, "compute_s": 3.0},
            "b": {"queries": 1, "compute_s": 1.0},
        },
        "totals": {"compute_s": 4.0},
    }
    fairness = compute_fairness(resources, weights={"a": 3.0, "b": 1.0})
    assert fairness["weighted"] is True
    assert fairness["tenants"]["a"]["weight_share"] == pytest.approx(0.75)
    assert fairness["tenants"]["a"]["share_ratio_weight"] == pytest.approx(1.0)
    assert fairness["tenants"]["b"]["share_ratio_weight"] == pytest.approx(1.0)
    assert fairness["jain_weighted"] == pytest.approx(1.0)


def test_build_tenant_resources_includes_service_fairness():
    ledger = build_tenant_resources(
        tenants={
            "a": {"queries": 10, "tokens_read": 100},
            "b": {"queries": 10, "tokens_read": 100},
        },
        planner_resources={
            "a": {"compute": 3.0},
            "b": {"compute": 1.0},
        },
        service_tenants={
            "a": {
                "first": 10,
                "gaps": 10,
                "late_first": 1,
                "late_gap": 9,
                "failed_queries": 0,
            },
            "b": {
                "first": 10,
                "gaps": 10,
                "late_first": 0,
                "late_gap": 0,
                "failed_queries": 0,
            },
        },
        weights={"a": 3.0, "b": 1.0},
    )
    assert ledger["tenants"]["a"]["service_first"] == 10
    assert ledger["tenants"]["a"]["late_gap"] == 9
    fairness = ledger["fairness"]
    assert fairness["jain_resource"] == pytest.approx(0.8)
    assert fairness["service"]["jain_service"] == pytest.approx(0.9)
    assert fairness["weighted"] is True
    assert fairness["jain_weighted"] == pytest.approx(1.0)


def test_merge_stats_recomputes_fairness_after_combining_ranks():
    left = build_tenant_resources(
        tenants={"a": {"queries": 10, "tokens_read": 100}},
        planner_resources={"a": {"compute": 5.0}},
    )
    right = build_tenant_resources(
        tenants={"a": {"queries": 10, "tokens_read": 100}},
        planner_resources={"a": {"compute": 0.0}},
    )
    merged = stats_module.merge_stats(
        [{"tenant_resources": left}, {"tenant_resources": right}]
    )["tenant_resources"]
    assert merged["fairness"]["included_tenants"] == 1
    assert merged["fairness"]["jain_resource"] == pytest.approx(1.0)


def test_merge_stats_sums_tenant_resources():
    left = build_tenant_resources(
        tenants={"a": {"queries": 1}},
        planner_resources={"a": {"compute": 1.0}},
        residency={
            "gpu": {"capacity_slots": 8, "used_slots": {"a": 1}},
            "dram": {"capacity_slots": 32, "used_slots": {}},
        },
    )
    right = build_tenant_resources(
        tenants={"a": {"queries": 2}},
        planner_resources={"a": {"compute": 2.0}},
        residency={
            "gpu": {"capacity_slots": 8, "used_slots": {"a": 1}},
            "dram": {"capacity_slots": 32, "used_slots": {}},
        },
    )
    merged = stats_module.merge_stats(
        [{"tenant_resources": left}, {"tenant_resources": right}]
    )["tenant_resources"]
    assert merged["tenants"]["a"]["queries"] == 3
    assert merged["tenants"]["a"]["compute_s"] == pytest.approx(3.0)
    assert merged["capacity"]["gpu_slots"] == 16
    assert merged["totals"]["queries"] == 3