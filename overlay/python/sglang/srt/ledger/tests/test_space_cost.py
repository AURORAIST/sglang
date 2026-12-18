import pytest

from sglang.srt.ledger.cost.space import SpaceCostTracker
from sglang.srt.ledger.events.schema import ResourceType


def test_space_cost_accumulation():
    tracker = SpaceCostTracker(rank=0)

    # Initial state
    summary = tracker.get_summary()
    assert summary[ResourceType.HBM_ALLOCATED.value]["byte_s"] == 0.0

    # First update: 100MB at t=1s
    t0 = 1000000000
    tracker.update(ResourceType.HBM_ALLOCATED, 100 * 1024 * 1024, timestamp_ns=t0)

    # Second update: 200MB at t=3s (dt = 2s)
    t1 = 3000000000
    tracker.update(ResourceType.HBM_ALLOCATED, 200 * 1024 * 1024, timestamp_ns=t1)

    summary = tracker.get_summary()
    # Cost = 100MB * 2s = 200 MB.s
    assert summary[ResourceType.HBM_ALLOCATED.value]["mib_s"] == 200.0

    # Third update: 50MB at t=5s (dt = 2s)
    t2 = 5000000000
    tracker.update(ResourceType.HBM_ALLOCATED, 50 * 1024 * 1024, timestamp_ns=t2)

    summary = tracker.get_summary()
    # Previous 200 + 200MB * 2s = 600 MB.s
    assert summary[ResourceType.HBM_ALLOCATED.value]["mib_s"] == 600.0
    assert summary[ResourceType.HBM_ALLOCATED.value]["peak_mib"] == 200.0


def test_space_cost_flush():
    tracker = SpaceCostTracker(rank=0)

    # Update: 100MB at t=1s
    t0 = 1000000000
    tracker.update(ResourceType.HBM_ALLOCATED, 100 * 1024 * 1024, timestamp_ns=t0)

    # Flush at t=4s (dt = 3s)
    t1 = 4000000000
    tracker.flush(timestamp_ns=t1)

    summary = tracker.get_summary()
    # Cost = 100MB * 3s = 300 MB.s
    assert summary[ResourceType.HBM_ALLOCATED.value]["mib_s"] == 300.0

    # Another flush at t=6s (dt = 2s)
    t2 = 6000000000
    tracker.flush(timestamp_ns=t2)
    summary = tracker.get_summary()
    # 300 + 100MB * 2s = 500 MB.s
    assert summary[ResourceType.HBM_ALLOCATED.value]["mib_s"] == 500.0


def test_space_cost_reset():
    tracker = SpaceCostTracker(rank=0)
    tracker.update(ResourceType.HBM_ALLOCATED, 100 * 1024 * 1024, timestamp_ns=1000000000)
    tracker.update(ResourceType.HBM_ALLOCATED, 200 * 1024 * 1024, timestamp_ns=2000000000)

    tracker.reset()
    summary = tracker.get_summary()
    assert summary[ResourceType.HBM_ALLOCATED.value]["byte_s"] == 0.0
    assert summary[ResourceType.HBM_ALLOCATED.value]["peak_bytes"] == 0


def test_space_cost_monotonicity():
    tracker = SpaceCostTracker(rank=0)
    tracker.update(ResourceType.HBM_ALLOCATED, 100 * 1024 * 1024, timestamp_ns=2000000000)
    # Retroactive update should be ignored (CL1-P0)
    tracker.update(ResourceType.HBM_ALLOCATED, 200 * 1024 * 1024, timestamp_ns=1000000000)

    summary = tracker.get_summary()
    assert summary[ResourceType.HBM_ALLOCATED.value]["byte_s"] == 0.0
    # Should stay at the first valid sample's value
    assert summary[ResourceType.HBM_ALLOCATED.value]["last_resident_bytes"] == 100 * 1024 * 1024


def test_scheduler_integration_mock():
    from unittest.mock import MagicMock

    scheduler = MagicMock()
    scheduler.ps.dp_rank = 0
    scheduler.cost_tracker = SpaceCostTracker(rank=0)

    # Mock return values for audit_state to avoid TypeErrors
    scheduler.memory = None
    scheduler.token_to_kv_pool_allocator = None
    scheduler.req_to_token_pool = None

    state = {
        "timestamp_ns": 1000000000,
        "memt_resources": {
            "gpu": {"allocated_bytes": 1024 * 1024},
            "host": {"allocated_bytes": 512 * 1024},
        },
        "kv_resources": {"allocated_tokens": 100, "page_size": 16},
        "mamba_resources": {"allocated_slots": 10, "slot_bytes": 1024},
        "shadow_kv": {"shadow_slots_allocated": 2},
    }

    ts = state["timestamp_ns"]
    # CL1-P0: Use Primary types for tracking
    scheduler.cost_tracker.update(
        ResourceType.HBM_ALLOCATED,
        state["memt_resources"]["gpu"]["allocated_bytes"],
        ts,
    )
    scheduler.cost_tracker.update(
        ResourceType.DRAM_ALLOCATED,
        state["memt_resources"]["host"]["allocated_bytes"],
        ts,
    )

    summary = scheduler.cost_tracker.get_summary()
    assert summary[ResourceType.HBM_ALLOCATED.value]["last_resident_bytes"] == 1024 * 1024
    assert summary[ResourceType.DRAM_ALLOCATED.value]["last_resident_bytes"] == 512 * 1024


if __name__ == "__main__":
    pytest.main([__file__])
