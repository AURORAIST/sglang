"""Capacity-budget and few-slot observability instrumentation."""

import asyncio
from types import SimpleNamespace

import pytest

from sglang.srt.memory.protocol import CapacityError, PublishedCapacityError
from sglang.srt.memory.runtime.observability import CapacityObservation, Observability
capacity_refusal_reason = Observability.capacity_refusal_reason
from sglang.srt.memory.runtime.service import Session, SessionService
from sglang.srt.memory.runtime.state import StatePool

IDENTITY = {
    "max_prefill_tokens": 8,
    "chunk_tokens": 1,
    "memt_runtime": {
        "max_sessions_per_rank": 2,
        "max_inflight_commits_per_rank": 1,
        "min_kv_tokens": 1,
    },
}


def test_histogram_tracks_count_sum_max_and_buckets():
    observation = CapacityObservation()
    observation.observe_admission_wait("query", 0.002)
    observation.observe_admission_wait("query", 0.050)
    snap = observation.snapshot()["admission_wait"]["query"]
    assert snap["count"] == 2
    assert snap["total_ms"] == pytest.approx(52.0)
    assert snap["max_ms"] == pytest.approx(50.0)
    assert snap["buckets"]["le_5ms"] == 1
    assert snap["buckets"]["le_50ms"] == 2


def test_tenant_wait_histograms_are_compact_and_bounded():
    observation = CapacityObservation(MAX_TENANTS=2)
    observation.observe_admission_wait("query", 0.010, tenant="tenant-a")
    observation.observe_admission_wait("query", 0.200, tenant="tenant-a")
    observation.observe_admission_wait("begin", 0.002, tenant="tenant-b")
    observation.observe_slot_hold("query", 0.050, tenant="tenant-a")
    observation.record_retry_wait(0.030, success=True, tenant="tenant-a")
    # A third tenant does not grow the bounded per-tenant stores.
    observation.observe_admission_wait("query", 0.001, tenant="tenant-c")
    snap = observation.snapshot()
    tenant = snap["tenant_admission_wait"]["tenant-a"]["query"]
    assert tenant["count"] == 2
    assert tenant["max_ms"] == pytest.approx(200.0)
    assert tenant["avg_ms"] == pytest.approx(105.0)
    assert tenant["p50_ms"] == 10.0
    assert tenant["p95_ms"] == 250.0
    assert "buckets" not in tenant
    assert snap["tenant_slot_hold"]["tenant-a"]["query"]["count"] == 1
    assert snap["tenant_retry_wait"]["tenant-a"]["count"] == 1
    assert snap["tenant_admission_wait"]["__other__"]["query"]["count"] == 1
    assert snap["tenant_overflow"] == 1
    compact = observation.snapshot(include_tenants=False)
    assert "tenant_admission_wait" not in compact
    assert "tenant_slot_hold" not in compact
    observation.reset()
    snap = observation.snapshot()
    assert snap["admission_wait"]["query"]["count"] == 0
    assert snap["tenant_overflow"] == 0
    assert snap["tenant_admission_wait"]["tenant-a"]["query"]["count"] == 0


def test_tenant_wait_overview_reports_imbalance_only_after_warmup():
    observation = CapacityObservation()
    for index in range(9):
        observation.observe_admission_wait(
            "query", 0.001 * (index + 1), tenant=f"tenant-{index}"
        )
    # 9 tenants but only 9 samples: wait for enough samples.
    cold = observation.tenant_wait_overview()
    assert cold["imbalance"] is None
    for _ in range(11):
        observation.observe_admission_wait("query", 0.090, tenant="tenant-8")
    warm = observation.tenant_wait_overview()
    assert warm["tenants"] == 9
    assert warm["worst_tenant"] == "tenant-8"
    assert warm["worst_count"] == 12
    assert warm["imbalance"] > 1.0
    empty = CapacityObservation().tenant_wait_overview()
    assert empty["tenants"] == 0
    assert empty["imbalance"] is None


def test_capacity_refusal_reasons_are_stable():
    assert capacity_refusal_reason(CapacityError("No idle MemT GPU session can be evicted")) == "no_idle_victim"
    assert capacity_refusal_reason(CapacityError("Transaction capacity exhausted")) == "transaction_capacity"
    assert capacity_refusal_reason(CapacityError("No free MemT Published GPU slot")) == "published_slots"
    assert capacity_refusal_reason(CapacityError("MemT placement deferred for a running Decode step")) == "placement_deferred"


def test_admission_queue_snapshot_tracks_waiters_and_outcomes():
    observation = CapacityObservation()
    observation.configure_queue(limit=1, fair=False, timeout_ms=1000, max_waiting=1)
    waiter = observation.open_waiter(
        tenant="tenant-a",
        session="s1",
        action="prepare",
        kind="restore",
        reason="no_idle_victim",
        rank=0,
        resource="gpu_slot",
        request_id="rid1",
    )
    assert waiter is not None
    assert observation.update_waiter(
        waiter.waiter, reason="published_slots", attempts=2
    )
    second = observation.open_waiter(
        tenant="tenant-b",
        session="s2",
        action="prepare",
        kind="restore",
        reason="no_idle_victim",
        rank=0,
        resource="gpu_slot",
    )
    assert second is None
    snap = observation.snapshot()["admission_queue"]
    assert snap["enabled"] is True
    assert snap["depth"] == 1 and snap["peak_depth"] == 1
    assert snap["overflow"] == 1
    entry = snap["waiting"][0]
    assert entry["position"] == 1
    assert entry["tenant"] == "tenant-a"
    assert entry["session"] == "s1"
    assert entry["action"] == "prepare"
    assert entry["kind"] == "restore"
    assert entry["reason"] == "published_slots"
    assert entry["resource"] == "gpu_slot"
    assert entry["request_id"] == "rid1"
    assert entry["attempts"] == 2
    assert entry["waited_ms"] >= 0
    assert snap["by_tenant"] == {"tenant-a": 1}
    assert snap["by_kind"] == {"restore": 1}
    assert snap["by_action"] == {"prepare": 1}
    closed = observation.close_waiter(waiter.waiter, "admitted", waited_seconds=0.25)
    assert closed.tenant == "tenant-a"
    snap = observation.snapshot()["admission_queue"]
    assert snap["depth"] == 0 and snap["waiting"] == []
    assert snap["enqueued"] == 1 and snap["admitted"] == 1
    assert snap["wait"]["count"] == 1
    assert snap["wait"]["total_ms"] == pytest.approx(250.0)
    assert snap["tenant_queue_wait"]["tenant-a"]["count"] == 1
    observation.reset()
    snap = observation.snapshot()["admission_queue"]
    assert snap["depth"] == 0 and snap["enqueued"] == 0 and snap["overflow"] == 0
    assert snap["wait"]["count"] == 0


def test_service_observes_capacity_refusals_and_retry_success(monkeypatch):
    monkeypatch.setenv("MEMT_AUTO_EVICT", "1")
    monkeypatch.setenv("MEMT_MAX_HOST_STATE_BYTES", "64")
    monkeypatch.setenv("MEMT_RESTORE_CONCURRENCY", "1")
    monkeypatch.setenv("MEMT_RESTORE_RETRY_MS", "1")
    monkeypatch.setenv("MEMT_RESTORE_RETRY_MAX_MS", "1")
    monkeypatch.setenv("MEMT_RESTORE_ADMISSION_TIMEOUT_MS", "1000")

    async def scenario():
        calls = []

        class Channel:
            async def call(self, rank, action, session, **payload):
                calls.append(action)
                if len(calls) < 3:
                    raise CapacityError("No idle MemT GPU session can be evicted")
                return {"residency": "gpu_resident"}

        service = SessionService(Channel, IDENTITY, dp_size=1, clock=lambda: 0)
        state = service.sessions["s1"] = Session(0, token="lease", expires=30)
        await service._allocate_request(
            state, "prepare", "s1", can_restore=True, request_id="rid"
        )
        snap = service.observations.snapshot()
        assert snap["capacity_refusals"]["no_idle_victim"] == 2
        assert snap["capacity_retries"] == 1
        assert snap["capacity_retry_successes"] == 1
        assert snap["capacity_retry_wait"]["count"] == 1
        assert snap["tenant_retry_wait"]["default"]["count"] == 1

    asyncio.run(scenario())


def test_service_observes_capacity_timeout(monkeypatch):
    monkeypatch.setenv("MEMT_AUTO_EVICT", "1")
    monkeypatch.setenv("MEMT_MAX_HOST_STATE_BYTES", "64")
    monkeypatch.setenv("MEMT_RESTORE_CONCURRENCY", "1")
    monkeypatch.setenv("MEMT_RESTORE_RETRY_MS", "1")
    monkeypatch.setenv("MEMT_RESTORE_RETRY_MAX_MS", "1")
    monkeypatch.setenv("MEMT_RESTORE_ADMISSION_TIMEOUT_MS", "5")

    async def scenario():
        class Channel:
            async def call(self, rank, action, session, **payload):
                raise CapacityError("Transaction capacity exhausted")

        service = SessionService(Channel, IDENTITY, dp_size=1, clock=lambda: 0)
        state = service.sessions["s1"] = Session(0, token="lease", expires=30)
        with pytest.raises(CapacityError, match="Transaction capacity"):
            await service._allocate_request(
                state, "begin", "s1", can_restore=True, transaction="tx"
            )
        snap = service.observations.snapshot()
        assert snap["capacity_timeouts"] >= 1
        assert snap["capacity_refusals"]["transaction_capacity"] >= 1

    asyncio.run(scenario())


def test_service_observes_begin_and_slot_hold(monkeypatch):
    monkeypatch.setenv("MEMT_AUTO_EVICT", "0")

    async def scenario():
        class Channel:
            async def call(self, rank, action, session, **payload):
                return {"receipts": {}}

        service = SessionService(Channel, IDENTITY, dp_size=1, clock=lambda: 0)
        state = service.sessions["s1"] = Session(
            0, token="lease", expires=30, tenant_id="tenant-a"
        )
        await service._begin({"transaction": "tx"}, "s1", state)
        request = SimpleNamespace(
            rid="rid", nonce="nonce", operation="query", session="s1", length=0
        )
        internal = SimpleNamespace(rid="internal")
        import time

        state.admitted_ns = time.monotonic_ns() - 2_000_000
        await service.finish(request, internal, state, success=True)
        snap = service.observations.snapshot()
        assert snap["admission_wait"]["begin"]["count"] == 1
        assert snap["slot_hold"]["query"]["count"] == 1
        assert snap["tenant_admission_wait"]["tenant-a"]["begin"]["count"] == 1
        assert snap["tenant_slot_hold"]["tenant-a"]["query"]["count"] == 1
        assert 0 < snap["slot_hold"]["query"]["total_ms"] < 1000

    asyncio.run(scenario())


def test_state_pool_observes_peak_slots_and_refusals():
    pool = StatePool(
        {0: (2,)},
        max_sessions_per_rank=4,
        max_inflight_commits_per_rank=2,
        device="cpu",
        max_gpu_published_slots=2,
    )
    pool.ensure("a")
    pool.ensure("b")
    pool.allocate("c", "candidate", "tx1")
    pool.allocate("d", "candidate", "tx2")
    with pytest.raises(PublishedCapacityError):
        pool.allocate("e", "published")
    with pytest.raises(CapacityError):
        pool.allocate("f", "candidate", "tx3")
    snap = pool.observation_snapshot()
    assert snap["peak_allocated_slots"] == 4
    assert snap["peak_published_slots"] == 2
    assert snap["peak_candidate_slots"] == 2
    assert snap["candidate_peak_occupancy"] == pytest.approx(1.0)
    assert snap["published_refusals"] == 1
    assert snap["state_refusals"] == 1


def test_merge_stats_preserves_slot_observation_peaks():
    from sglang.srt.memory.ledger.stats import Stats
    merge_stats = Stats.merge_stats

    merged = merge_stats(
        [
            {"slot_observation": {"peak_allocated_slots": 2, "published_refusals": 1}},
            {"slot_observation": {"peak_allocated_slots": 3, "published_refusals": 0}},
        ]
    )
    assert merged["slot_observation"]["peak_allocated_slots"] == 3
    assert merged["slot_observation"]["published_refusals"] == 1


def test_capacity_snapshot_reports_state_budget(monkeypatch):
    from sglang.srt.memory.mount import SessionMemory

    monkeypatch.setenv("MEMT_SLOT_POLICY", "lazy")
    monkeypatch.setenv("MEMT_GPU_STATE_AUTOSIZE", "1")
    monkeypatch.setenv("MEMT_MAX_GPU_STATE_BYTES", str(24 * 4))
    mount = SimpleNamespace(
        runtime=SimpleNamespace(
            worker_sessions=SimpleNamespace(
                pool=SimpleNamespace(
                    max_published=24,
                    max_commits=2,
                    layer_shapes={0: (1,)},
                ),
                residency=SimpleNamespace(
                    host=SimpleNamespace(slot_bytes=4, max_slots=32)
                ),
            )
        )
    )
    snap = SessionMemory.capacity_snapshot(mount)
    assert snap["resident_slots"] == 24
    assert snap["published_state_bytes"] == 24 * 4
    assert snap["candidate_state_bytes"] == 2 * 4
    assert snap["gpu_state_bytes"] == 26 * 4
    assert snap["state_budget_bytes"] == 24 * 4
    assert snap["state_budget_slots"] == 24
    assert snap["state_budget_headroom_bytes"] == 0
    assert snap["state_autosize"] is True