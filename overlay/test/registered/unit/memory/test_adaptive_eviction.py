"""Observation-driven adaptive victim ranking and its service controller."""

import asyncio
from types import SimpleNamespace

import pytest

from sglang.srt.memory.memkv.victims import (
    AdaptiveVdqVictimPolicy,
    VdqVictimPolicy,
)
from sglang.srt.memory.runtime.adaptive_eviction import AdaptiveEvictionController
from sglang.srt.memory.runtime.config import Config
adaptive_eviction_enabled = Config.adaptive_eviction_enabled
from sglang.srt.memory.scheduler import build_eviction_policy


class _Migrations:
    def __init__(self, *, writeback=20.0, restore=20.0):
        self.values = {"writeback": writeback, "restore": restore}

    def predict(self, kind):
        return self.values.get(kind, 20.0)


class _Sessions:
    def __init__(self, active=()):
        self.active = set(active)

    def has_active_request(self, session):
        return session in self.active


def _residency(*, replicas=None, cold=None, active=()):
    return SimpleNamespace(
        sessions=_Sessions(active),
        replicas=dict(replicas or {}),
        cold=dict(cold or {}),
    )


def _policy(residency=None, *, writeback=20.0, restore=20.0, tenant_of=None):
    policy = AdaptiveVdqVictimPolicy(
        residency or _residency(), tenant_of=tenant_of
    )
    policy.migrations = _Migrations(writeback=writeback, restore=restore)
    return policy


def test_adaptive_eviction_is_env_gated_and_requires_vdq(monkeypatch):
    monkeypatch.delenv("MEMT_ADAPTIVE_EVICTION", raising=False)
    assert not adaptive_eviction_enabled()
    assert type(build_eviction_policy("vdq")) is VdqVictimPolicy

    monkeypatch.setenv("MEMT_ADAPTIVE_EVICTION", "1")
    assert adaptive_eviction_enabled()
    assert isinstance(
        build_eviction_policy("vdq"), AdaptiveVdqVictimPolicy
    )
    with pytest.raises(ValueError, match="MEMT_ADAPTIVE_EVICTION"):
        build_eviction_policy("lru")

    monkeypatch.setenv("MEMT_ADAPTIVE_EVICTION", "yes")
    with pytest.raises(ValueError, match="MEMT_ADAPTIVE_EVICTION"):
        adaptive_eviction_enabled()


def test_adaptive_policy_clamps_hints_and_rejects_invalid_values():
    policy = _policy()
    updated = policy.set_hints(
        {"writeback_scale": 9.0, "reuse_scale": 0.0, "pingpong_scale": 3.0}
    )
    assert updated["writeback_scale"] == 3.0
    assert updated["reuse_scale"] == 1.0
    assert updated["pingpong_scale"] == 2.0
    assert updated["fairness_scale"] == 1.0
    with pytest.raises(ValueError, match="finite"):
        policy.set_hints({"reuse_scale": float("nan")})
    with pytest.raises(ValueError, match="finite"):
        policy.set_hints({"reuse_scale": True})
    snap = policy.adaptive_snapshot()
    assert snap["hint_updates"] == 1
    assert snap["hint_changes"]["writeback_scale"] == 1
    assert snap["hint_changes"]["pingpong_scale"] == 1
    assert snap["hint_changes"]["reuse_scale"] == 0
    # Re-applying clamped values is not a new hint change.
    policy.set_hints(updated)
    assert policy.adaptive_snapshot()["hint_updates"] == 1


def test_pingpong_observation_protects_recently_thrashed_session():
    policy = _policy()
    policy.on_access("a")
    policy.on_access("b")
    # Keep the baseline deterministic: a is much hotter than b, so VDQ evicts
    # b first. A recent restore->evict ping-pong on b must reverse that.
    policy.hits["a"] = 10
    policy.hits["b"] = 0
    assert policy.order_candidates(["a", "b"])[0] == "b"

    policy.restored("b", 1, 0.02)
    policy.evicted("b", 1, copied=False)
    snap = policy.adaptive_snapshot()
    assert snap["restores"] == 1
    assert snap["evictions"] == 1
    assert snap["replica_evictions"] == 1
    assert snap["copy_evictions"] == 0
    assert snap["pingpong_events"] == 1

    policy.set_hints({"pingpong_scale": 2.0})
    assert policy.order_candidates(["a", "b"])[0] == "a"


def test_writeback_scale_prefers_replica_under_copy_pressure():
    residency = _residency(
        replicas={"replica": ("host", 1)}, active={"replica"}
    )
    policy = _policy(residency, writeback=10.0, restore=20.0)
    assert policy.order_candidates(["cold", "replica"]) == ["cold", "replica"]
    policy.set_hints({"writeback_scale": 3.0})
    assert policy.order_candidates(["cold", "replica"]) == ["replica", "cold"]


def test_reuse_scale_protects_observed_reuse_weight():
    residency = _residency(replicas={"b": ("host", 1)})
    policy = _policy(residency, writeback=12.0, restore=20.0)
    policy.on_access("b")
    assert policy.order_candidates(["a", "b"])[0] == "b"
    policy.set_hints({"reuse_scale": 1.5})
    assert policy.order_candidates(["a", "b"])[0] == "a"


def test_fairness_scale_strengthens_raw_tenant_debt_protection(monkeypatch):
    monkeypatch.setenv("MEMT_VDQ_RAW", "1")
    policy = _policy(tenant_of=lambda session: session.split(":")[0])
    policy.balance["A"] = 10.0
    replica = {"A:x": ("host", 1)}
    base = policy._victim_cost(
        "A:x", writeback=20.0, restore=20.0, replicas=replica, cold={}
    )
    assert base == pytest.approx(2.0, abs=1e-3)
    policy.set_hints({"fairness_scale": 2.5})
    protected = policy._victim_cost(
        "A:x", writeback=20.0, restore=20.0, replicas=replica, cold={}
    )
    assert protected == pytest.approx(5.0, abs=1e-3)
    policy.balance["A"] = 100.0
    capped = policy._victim_cost(
        "A:x", writeback=20.0, restore=20.0, replicas=replica, cold={}
    )
    assert capped == pytest.approx(20.0, abs=1e-3)
    assert policy.adaptive_snapshot()["max_balance"] == pytest.approx(100.0)


def test_adaptive_audit_actions_expose_policy_and_set_hints():
    from sglang.srt.memory.control import Control
    _run_audit = Control._run_audit

    policy = _policy()
    pool = SimpleNamespace(
        observation_snapshot=lambda: {
            "published_capacity_slots": 8,
            "published_budget_slots": 8,
        }
    )
    scheduler = SimpleNamespace(
        memory=SimpleNamespace(
            runtime=SimpleNamespace(
                worker_sessions=SimpleNamespace(
                    pool=pool,
                    residency=SimpleNamespace(
                        eviction=SimpleNamespace(policy=policy)
                    ),
                )
            )
        )
    )
    result = _run_audit(
        scheduler,
        {
            "action": "set_eviction_hints",
            "hints": {"writeback_scale": 2.0, "pingpong_scale": 9.0},
        },
    )
    assert result["hints"]["writeback_scale"] == 2.0
    assert result["hints"]["pingpong_scale"] == 2.0
    observation = _run_audit(scheduler, {"action": "slot_observation"})
    assert observation["eviction_policy"]["enabled"] is True
    assert observation["eviction_policy"]["hints"]["writeback_scale"] == 2.0


def test_eviction_coordinator_records_paid_eviction_observation(monkeypatch):
    pytest.importorskip("torch")
    from sglang.srt.memory import control
    from sglang.srt.memory.runtime.state import StatePool
    from sglang.srt.memory.runtime.worker_sessions import WorkerSessions

    monkeypatch.setenv("MEMT_SLOT_POLICY", "lazy")
    monkeypatch.setenv("MEMT_MAX_HOST_STATE_BYTES", "24")
    monkeypatch.setenv("MEMT_AUTO_EVICT", "1")
    monkeypatch.setenv("MEMT_POLICY", "vdq")
    monkeypatch.setenv("MEMT_ADAPTIVE_EVICTION", "1")
    monkeypatch.setenv("MEMT_VDQ_RAW", "0")
    monkeypatch.setenv("MEMT_MAX_INFLIGHT_COMMITS", "1")
    pool = StatePool(
        {0: (3,)},
        max_sessions_per_rank=4,
        max_inflight_commits_per_rank=1,
        device="cpu",
        max_gpu_published_slots=2,
    )
    sessions = WorkerSessions(pool)
    runtime = SimpleNamespace(worker_sessions=sessions, kv_sessions=set())
    scheduler = SimpleNamespace(
        tp_worker=SimpleNamespace(
            model_runner=SimpleNamespace(model=SimpleNamespace(memt_runtime=runtime))
        ),
        ps=SimpleNamespace(attn_tp_rank=0),
    )

    def call(session, action, **payload):
        return control.execute_control(
            scheduler, {"action": action, "session": session, **payload}
        )

    for session in ("a", "b", "c"):
        call(session, "create")
    for session in ("a", "b"):
        rid = f"memt|{session}|query|first"
        call(session, "prepare", request_id=rid)
        call(session, "fence", request_id=rid)
    policy = sessions.residency.eviction.policy
    assert isinstance(policy, AdaptiveVdqVictimPolicy)
    result = call("c", "make_gpu_room", migration_id="pressure")
    assert result["evicted"] in {"a", "b"}
    snap = policy.adaptive_snapshot()
    assert snap["evictions"] == 1
    assert snap["copy_evictions"] == 1


def _enable_controller(monkeypatch, *, calm="2"):
    monkeypatch.setenv("MEMT_ADAPTIVE_EVICTION", "1")
    monkeypatch.setenv("MEMT_ADAPTIVE_EVICTION_INTERVAL_MS", "20")
    monkeypatch.setenv("MEMT_ADAPTIVE_EVICTION_CALM_TICKS", calm)
    monkeypatch.setenv("MEMT_ADAPTIVE_EVICTION_HIGH_WAIT_MS", "50")
    monkeypatch.setenv("MEMT_ADAPTIVE_EVICTION_HIGH_OCCUPANCY", "0.8")


def _observation(*, refusals=0, retries=0, timeouts=0, count=0, wait_ms=0.0):
    return {
        "admission_wait": {"query": {"count": count, "total_ms": wait_ms}},
        "capacity_refusals": {"no_idle_victim": refusals} if refusals else {},
        "capacity_retries": retries,
        "capacity_timeouts": timeouts,
    }


def _slot(
    *,
    occupancy=0.0,
    restores=0,
    evictions=0,
    copy_evictions=0,
    pingpong_events=0,
    max_balance=0.0,
):
    return {
        "published_capacity_slots": 8,
        "published_budget_slots": 8,
        "published_budget_occupancy": occupancy,
        "candidate_occupancy": 0.0,
        "eviction_policy": {
            "enabled": True,
            "restores": restores,
            "evictions": evictions,
            "copy_evictions": copy_evictions,
            "pingpong_events": pingpong_events,
            "max_balance": max_balance,
        },
    }


def test_controller_timeout_pressure_tunes_and_calm_decays(monkeypatch):
    _enable_controller(monkeypatch)

    class FakeService:
        def __init__(self):
            self.calls = []
            self.observation = _observation()
            self.slot = _slot()

        async def slot_observation(self):
            return self.slot

        async def rank_stats(self):
            return {
                "capacity_observation": self.observation,
                "slot_observation": self.slot,
            }

        async def set_eviction_hints(self, hints):
            self.calls.append(dict(hints))
            return {"hints": dict(hints), "ranks": {0: {}}, "errors": None}

    async def scenario():
        service = FakeService()
        service.observations = SimpleNamespace(
            snapshot=lambda: service.observation
        )
        controller = AdaptiveEvictionController(service)

        assert await controller.tick() is None
        assert controller.calm_ticks == 1

        service.observation = _observation(timeouts=1)
        service.slot = _slot(
            occupancy=0.9,
            restores=1,
            evictions=2,
            copy_evictions=1,
            pingpong_events=1,
        )
        action = await controller.tick()
        assert action["action"] == "tune"
        assert action["reason"] == "timeouts"
        hints = controller.hints
        assert hints["writeback_scale"] == pytest.approx(1.5)
        assert hints["reuse_scale"] == pytest.approx(1.25)
        assert hints["pingpong_scale"] == pytest.approx(0.5)
        assert hints["fairness_scale"] == pytest.approx(1.0)
        assert service.calls[-1] == hints

        service.observation = _observation()
        service.slot = _slot(
            occupancy=0.2,
            restores=1,
            evictions=2,
            copy_evictions=1,
            pingpong_events=1,
        )
        assert await controller.tick() is None
        assert controller.calm_ticks == 1
        decay = await controller.tick()
        assert decay["reason"] == "decay"
        assert controller.hints["writeback_scale"] == pytest.approx(1.25)
        assert controller.hints["reuse_scale"] == pytest.approx(1.0)
        assert controller.hints["pingpong_scale"] == pytest.approx(0.0)
        assert controller.hints["fairness_scale"] == pytest.approx(1.0)
        assert len(service.calls) == 2
        snap = controller.snapshot()
        assert snap["hint_changes"]["writeback_scale"] == 2
        assert snap["hint_changes"]["reuse_scale"] == 2
        assert snap["hint_changes"]["pingpong_scale"] == 2
        assert snap["hint_changes"]["fairness_scale"] == 0
        assert snap["broadcast_attempts"] == 2
        assert snap["broadcast_ms_total"] >= snap["last_broadcast_ms"] > 0
        assert snap["last_change_at"] is not None
        assert snap["history"][-1]["duration_ms"] > 0
        assert "at" in snap["history"][-1]

    asyncio.run(scenario())


def test_controller_ignores_normal_many_session_contention(monkeypatch):
    _enable_controller(monkeypatch)

    class FakeService:
        def __init__(self):
            self.calls = []
            self.observation = _observation(
                refusals=1, retries=1, count=1, wait_ms=100.0
            )
            self.slot = _slot(
                occupancy=0.95,
                restores=1,
                evictions=2,
                copy_evictions=1,
                pingpong_events=1,
            )

        async def slot_observation(self):
            return self.slot

        async def rank_stats(self):
            return {
                "capacity_observation": self.observation,
                "slot_observation": self.slot,
            }

        async def set_eviction_hints(self, hints):
            self.calls.append(dict(hints))
            return {"hints": dict(hints), "ranks": {0: {}}, "errors": None}

    async def scenario():
        service = FakeService()
        service.observations = SimpleNamespace(
            snapshot=lambda: service.observation
        )
        controller = AdaptiveEvictionController(service)
        for _ in range(5):
            assert await controller.tick() is None
        assert service.calls == []
        assert controller.hints == AdaptiveEvictionController.BASELINE
        assert controller.actions == 0

    asyncio.run(scenario())


def test_controller_tunes_only_on_extreme_copy_or_pingpong_ratio(monkeypatch):
    _enable_controller(monkeypatch)

    class FakeService:
        def __init__(self):
            self.calls = []
            self.observation = _observation()
            self.slot = _slot(
                occupancy=0.95,
                restores=60,
                evictions=100,
                copy_evictions=95,
                pingpong_events=95,
            )

        async def slot_observation(self):
            return self.slot

        async def rank_stats(self):
            return {
                "capacity_observation": self.observation,
                "slot_observation": self.slot,
            }

        async def set_eviction_hints(self, hints):
            self.calls.append(dict(hints))
            return {"hints": dict(hints), "ranks": {0: {}}, "errors": None}

    async def scenario():
        service = FakeService()
        service.observations = SimpleNamespace(
            snapshot=lambda: service.observation
        )
        controller = AdaptiveEvictionController(service)
        action = await controller.tick()
        assert action["action"] == "tune"
        assert "writeback_copy" in action["reason"]
        assert "pingpong" in action["reason"]
        assert controller.hints["writeback_scale"] == pytest.approx(1.5)
        assert controller.hints["reuse_scale"] == pytest.approx(1.25)
        assert controller.hints["pingpong_scale"] == pytest.approx(0.5)

    asyncio.run(scenario())


def test_controller_calibrates_to_measured_contention_and_tenant_wait(monkeypatch):
    _enable_controller(monkeypatch)

    class FakeService:
        def __init__(self):
            self.calls = []
            self.observation = _observation()
            self.wait_overview = {
                "tenants": 20,
                "samples": 100,
                "median_avg_ms": 4000.0,
                "max_avg_ms": 7600.0,
                "worst_tenant": "tenant-tail",
                "worst_count": 4,
                "imbalance": 1.9,
            }
            self.slot = _slot(
                occupancy=0.95,
                restores=70,
                evictions=100,
                copy_evictions=68,
                pingpong_events=80,
            )
            self.slot["active_sessions"] = 2

        async def slot_observation(self):
            return self.slot

        async def rank_stats(self):
            return {
                "capacity_observation": self.observation,
                "slot_observation": self.slot,
            }

        async def set_eviction_hints(self, hints):
            self.calls.append(dict(hints))
            return {"hints": dict(hints), "ranks": {0: {}}, "errors": None}

    async def scenario():
        service = FakeService()
        service.observations = SimpleNamespace(
            snapshot=lambda: service.observation,
            tenant_wait_overview=lambda: service.wait_overview,
        )
        controller = AdaptiveEvictionController(service)
        action = await controller.tick()
        assert action["action"] == "tune"
        for reason in ("writeback_copy", "pingpong", "tenant_wait"):
            assert reason in action["reason"]
        assert controller.hints["writeback_scale"] == pytest.approx(1.5)
        assert controller.hints["reuse_scale"] == pytest.approx(1.25)
        assert controller.hints["pingpong_scale"] == pytest.approx(0.5)
        assert controller.hints["fairness_scale"] == pytest.approx(1.25)
        second = await controller.tick()
        assert second["reason"] == "writeback_copy,pingpong,tenant_wait"
        assert controller.hints["fairness_scale"] == pytest.approx(1.5)
        assert controller.actions == 2
        assert await controller.tick() is None
        assert controller.actions == 2
        metrics = controller.snapshot()["last_metrics"]
        assert metrics["tenant_wait_imbalance"] == pytest.approx(1.9)
        assert metrics["worst_tenant_wait_avg_ms"] == pytest.approx(7600.0)

    asyncio.run(scenario())


def test_controller_balance_threshold_triggers_fairness_target(monkeypatch):
    _enable_controller(monkeypatch)
    monkeypatch.setenv("MEMT_ADAPTIVE_EVICTION_BALANCE_THRESHOLD_S", "0.005")

    class FakeService:
        def __init__(self):
            self.observation = _observation()
            self.slot = _slot(occupancy=0.2, max_balance=0.01)
            self.slot["active_sessions"] = 2

        async def slot_observation(self):
            return self.slot

        async def rank_stats(self):
            return {
                "capacity_observation": self.observation,
                "slot_observation": self.slot,
            }

        async def set_eviction_hints(self, hints):
            return {"hints": dict(hints), "ranks": {0: {}}, "errors": None}

    async def scenario():
        service = FakeService()
        service.observations = SimpleNamespace(
            snapshot=lambda: service.observation
        )
        controller = AdaptiveEvictionController(service)
        action = await controller.tick()
        assert action["reason"] == "tenant_balance"
        assert controller.hints["fairness_scale"] == pytest.approx(1.25)
        for _ in range(4):
            await controller.tick()
        assert controller.hints["fairness_scale"] == pytest.approx(1.5)
        assert controller.actions == 2

    asyncio.run(scenario())


def test_controller_records_failed_broadcast_without_changing_hints(monkeypatch):
    _enable_controller(monkeypatch)

    class FakeService:
        def __init__(self):
            self.observation = _observation(timeouts=1)
            self.slot = _slot(occupancy=0.9)

        async def slot_observation(self):
            return self.slot

        async def rank_stats(self):
            return {
                "capacity_observation": self.observation,
                "slot_observation": self.slot,
            }

        async def set_eviction_hints(self, hints):
            raise RuntimeError("broadcast failed")

    async def scenario():
        service = FakeService()
        service.observations = SimpleNamespace(
            snapshot=lambda: service.observation
        )
        controller = AdaptiveEvictionController(service)
        assert await controller.tick() is None
        assert controller.failures == 1
        assert controller.hints == AdaptiveEvictionController.BASELINE
        assert "broadcast failed" in controller.last_error
        snap = controller.snapshot()
        assert snap["enabled"] is True
        assert snap["failures"] == 1
        assert snap["broadcast_attempts"] == 1
        assert snap["last_broadcast_ms"] is not None
        assert snap["last_change_at"] is None
        assert all(value == 0 for value in snap["hint_changes"].values())

    asyncio.run(scenario())