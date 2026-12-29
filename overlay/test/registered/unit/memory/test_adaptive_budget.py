"""Adaptive published-budget control driven by capacity observations."""

import asyncio

import pytest

from sglang.srt.memory.protocol import PublishedCapacityError
from sglang.srt.memory.runtime.adaptive_budget import AdaptiveBudgetController
from sglang.srt.memory.runtime.config import Config
adaptive_budget_enabled = Config.adaptive_budget_enabled
adaptive_budget_initial_slots = Config.adaptive_budget_initial_slots
adaptive_budget_interval_ms = Config.adaptive_budget_interval_ms
adaptive_budget_min_slots = Config.adaptive_budget_min_slots
adaptive_initial_published_budget = Config.adaptive_initial_published_budget
from sglang.srt.memory.runtime.state import StatePool


def _slot_observation(*, capacity, budget, published, occupancy):
    return {
        "published_capacity_slots": capacity,
        "published_budget_slots": budget,
        "published_slots": published,
        "published_budget_occupancy": occupancy,
    }


def _observation(*, refusals=0, retries=0, timeouts=0, admission_count=0, wait_ms=0.0):
    return {
        "admission_wait": {
            "query": {"count": admission_count, "total_ms": wait_ms}
        },
        "capacity_refusals": {"no_idle_victim": refusals} if refusals else {},
        "capacity_retries": retries,
        "capacity_timeouts": timeouts,
    }


def _enable_adaptive(monkeypatch, *, initial="1", cooldown="2"):
    monkeypatch.setenv("MEMT_SLOT_POLICY", "lazy")
    monkeypatch.setenv("MEMT_ADAPTIVE_BUDGET", "1")
    monkeypatch.setenv("MEMT_ADAPTIVE_BUDGET_INITIAL_SLOTS", initial)
    monkeypatch.setenv("MEMT_ADAPTIVE_BUDGET_MIN_SLOTS", "1")
    monkeypatch.setenv("MEMT_ADAPTIVE_BUDGET_STEP_SLOTS", "1")
    monkeypatch.setenv("MEMT_ADAPTIVE_BUDGET_COOLDOWN_TICKS", cooldown)
    monkeypatch.setenv("MEMT_ADAPTIVE_BUDGET_LOW_TICKS", "2")
    monkeypatch.setenv("MEMT_ADAPTIVE_BUDGET_HIGH_WAIT_MS", "50")
    monkeypatch.setenv("MEMT_ADAPTIVE_BUDGET_HIGH_OCCUPANCY", "0.8")
    monkeypatch.setenv("MEMT_ADAPTIVE_BUDGET_LOW_OCCUPANCY", "0.3")


def test_adaptive_budget_defaults_to_the_24_slot_baseline(monkeypatch):
    for name in (
        "MEMT_ADAPTIVE_BUDGET",
        "MEMT_ADAPTIVE_BUDGET_INTERVAL_MS",
        "MEMT_ADAPTIVE_BUDGET_MIN_SLOTS",
        "MEMT_ADAPTIVE_BUDGET_INITIAL_SLOTS",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("MEMT_SLOT_POLICY", raising=False)
    assert adaptive_budget_enabled() is True
    assert adaptive_budget_interval_ms() == 200
    assert adaptive_budget_min_slots() == 8
    assert adaptive_budget_initial_slots() == 8
    assert adaptive_initial_published_budget(24) == 8
    assert adaptive_initial_published_budget(6) == 6


def test_adaptive_budget_config_requires_lazy_and_clamps_initial(monkeypatch):
    monkeypatch.setenv("MEMT_SLOT_POLICY", "baseline")
    monkeypatch.setenv("MEMT_ADAPTIVE_BUDGET", "1")
    with pytest.raises(ValueError, match="MEMT_ADAPTIVE_BUDGET"):
        adaptive_budget_enabled()

    monkeypatch.setenv("MEMT_SLOT_POLICY", "lazy")
    monkeypatch.setenv("MEMT_ADAPTIVE_BUDGET", "1")
    monkeypatch.setenv("MEMT_ADAPTIVE_BUDGET_MIN_SLOTS", "2")
    monkeypatch.setenv("MEMT_ADAPTIVE_BUDGET_INITIAL_SLOTS", "1")
    assert adaptive_initial_published_budget(8) == 2


def test_state_pool_published_budget_limits_new_sessions():
    pool = StatePool(
        {0: (2,)},
        max_sessions_per_rank=4,
        max_inflight_commits_per_rank=1,
        device="cpu",
        max_gpu_published_slots=3,
        published_budget=1,
    )
    pool.ensure("a")
    with pytest.raises(PublishedCapacityError):
        pool.ensure("b")
    result = pool.set_published_budget(2)
    assert result == {
        "old_budget_slots": 1,
        "budget_slots": 2,
        "provisioned_slots": 3,
    }
    pool.ensure("b")
    snap = pool.observation_snapshot()
    assert snap["published_capacity_slots"] == 3
    assert snap["published_budget_slots"] == 2
    assert snap["published_slots"] == 2
    assert snap["published_budget_occupancy"] == pytest.approx(1.0)


def test_audit_set_budget_action_updates_worker_pool():
    from types import SimpleNamespace

    from sglang.srt.memory.control import Control
    _run_audit = Control._run_audit

    pool = StatePool(
        {0: (2,)},
        max_sessions_per_rank=4,
        max_inflight_commits_per_rank=1,
        device="cpu",
        max_gpu_published_slots=4,
        published_budget=1,
    )
    scheduler = SimpleNamespace(
        memory=SimpleNamespace(
            runtime=SimpleNamespace(
                worker_sessions=SimpleNamespace(pool=pool)
            )
        )
    )
    result = _run_audit(scheduler, {"action": "set_budget", "slots": 3})
    assert result == {
        "old_budget_slots": 1,
        "budget_slots": 3,
        "provisioned_slots": 4,
    }
    assert pool.published_budget == 3


def test_adaptive_controller_grows_on_pressure_and_shrinks_on_low_load(monkeypatch):
    _enable_adaptive(monkeypatch)

    class FakeService:
        def __init__(self):
            self.calls = []
            self.stats = {
                "capacity_observation": _observation(),
                "slot_observation": _slot_observation(
                    capacity=4, budget=1, published=0, occupancy=0.0
                ),
            }

        async def rank_stats(self):
            return self.stats

        async def set_published_budget(self, slots):
            self.calls.append(slots)
            return {"slots": slots, "ranks": {0: {"budget_slots": slots}}, "errors": None}

        async def _effective_capacity(self):
            return {"resident_slots": 4}

    async def scenario():
        service = FakeService()
        controller = AdaptiveBudgetController(service)

        # First observation establishes baseline at the reported worker budget.
        assert await controller.tick() is None
        assert controller.current_slots == 1

        # Refusals/retries/high occupancy -> raise immediately to the ceiling.
        service.stats = {
            "capacity_observation": _observation(
                refusals=1, retries=1, admission_count=1, wait_ms=100.0
            ),
            "slot_observation": _slot_observation(
                capacity=4, budget=1, published=1, occupancy=1.0
            ),
        }
        action = await controller.tick()
        assert action["action"] == "increase"
        assert controller.current_slots == 4
        assert controller.cooldown == 2

        # Cooldown suppresses another change for the configured ticks.
        await controller.tick()
        await controller.tick()
        assert controller.current_slots == 4

        # Sustained idle low occupancy shrinks after 2 ticks; active sparse
# traffic must not force repeated shrink/grow churn.
        low_stats = {
            "capacity_observation": _observation(),
            "slot_observation": _slot_observation(
                capacity=4, budget=4, published=0, occupancy=0.0
            ),
        }
        service.stats = low_stats
        first = await controller.tick()
        second = await controller.tick()
        assert second["action"] == "decrease"
        # Use first only to document the low-pressure warm-up tick.
        assert first is None
        assert controller.current_slots == 3
        assert service.calls == [4, 3]

    asyncio.run(scenario())


def test_adaptive_controller_initializes_budget_when_worker_does_not_report(monkeypatch):
    _enable_adaptive(monkeypatch, initial="2")

    class FakeService:
        def __init__(self):
            self.calls = []

        async def rank_stats(self):
            return {
                "capacity_observation": _observation(),
                "slot_observation": {"published_capacity_slots": 4},
            }

        async def set_published_budget(self, slots):
            self.calls.append(slots)
            return {"errors": None}

        async def _effective_capacity(self):
            return {"resident_slots": 4}

    async def scenario():
        service = FakeService()
        controller = AdaptiveBudgetController(service)
        assert await controller.tick() is None
        assert controller.current_slots == 2
        assert service.calls == [2]

    asyncio.run(scenario())