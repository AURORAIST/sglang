"""CPU-only tests for read-only MemT resource snapshots."""

import pytest

from sglang.srt.memory.protocol import SessionError
from sglang.srt.memory.runtime.host_state import HostStatePool
from sglang.srt.memory.runtime.residency import Migration, ResidencyManager
from sglang.srt.memory.runtime.state import StatePool
from sglang.srt.memory.runtime.worker_sessions import WorkerSessions


LAYER_SHAPES = {0: (2,), 1: (3,)}


def make_pool(*, published=4, commits=1, sessions=6):
    return StatePool(
        LAYER_SHAPES,
        max_sessions_per_rank=sessions,
        max_inflight_commits_per_rank=commits,
        device="cpu",
        max_gpu_published_slots=published,
    )


def test_state_pool_snapshot_counts_roles_and_leases_without_mutation():
    pool = make_pool(published=2, commits=1, sessions=2)
    initial = pool.snapshot()
    assert initial["slot_bytes"] == 20
    assert initial["tensor_storage_bytes"] == 60
    assert initial["total_slots"] == 3
    assert initial["free_slots"] == 3

    old = pool.allocate("s1", "published")
    pool.bind_published("s1", old)
    candidate = pool.allocate("s1", "candidate", "tx1")
    pool.pin(old)
    pool.pin(old)

    snapshot = pool.snapshot()
    assert snapshot["published_allocated_slots"] == 1
    assert snapshot["published_bound_sessions"] == 1
    assert snapshot["published_unbound_slots"] == 0
    assert snapshot["candidate_allocated_slots"] == 1
    assert snapshot["leased_handles"] == 1
    assert snapshot["lease_references"] == 2

    pool.unpin(old)
    pool.unpin(old)
    promoted = pool.promote("s1", old, candidate, "tx1")
    promoted_snapshot = pool.snapshot()
    assert promoted.role == "published"
    assert promoted_snapshot["published_allocated_slots"] == 2
    assert promoted_snapshot["published_bound_sessions"] == 1
    assert promoted_snapshot["published_unbound_slots"] == 1
    assert promoted_snapshot["candidate_allocated_slots"] == 0

    pool.return_slot(old)
    final = pool.snapshot()
    assert final["allocated_slots"] + final["free_slots"] == final["total_slots"]
    assert final["published_allocated_slots"] == final["published_bound_sessions"]


def test_host_pool_snapshot_tracks_capacity_borrows_and_chunk_release():
    host = HostStatePool(LAYER_SHAPES, 105, chunk_bytes=40)
    initial = host.snapshot()
    assert initial["budget_bytes"] == 105
    assert initial["effective_budget_bytes"] == 100
    assert initial["budget_slack_bytes"] == 5
    assert initial["max_slots"] == 5
    assert initial["unallocated_budget_slots"] == 5

    first = host.allocate("s1")
    second = host.allocate("s2")
    third = host.allocate("s3")
    allocated = host.snapshot()
    assert allocated["chunk_count"] == 2
    assert allocated["allocated_capacity_slots"] == 4
    assert allocated["allocated_slots"] == 3
    assert allocated["free_allocated_slots"] == 1
    assert allocated["unallocated_budget_slots"] == 1
    assert allocated["allocated_tensor_bytes"] == 80

    before = host.snapshot()
    with host.borrow(first, "s1"):
        with host.borrow(first, "s1"):
            borrowed = host.snapshot()
            assert borrowed["borrowed_slots"] == 1
            assert borrowed["borrow_references"] == 2
            with pytest.raises(SessionError, match="borrowed"):
                host.release(first)
    assert host.snapshot()["borrowed_slots"] == 0
    assert host.snapshot()["allocated_slots"] == before["allocated_slots"]

    for handle in (first, second, third):
        host.release(handle)
    assert host.shrink_empty_chunks() == 80
    released = host.snapshot()
    assert released["chunk_count"] == 0
    assert released["allocated_capacity_slots"] == 0
    assert released["allocated_tensor_bytes"] == 0
    assert released["unallocated_budget_slots"] == 5


def test_host_pool_snapshot_reports_pinned_memory_configuration():
    host = HostStatePool(
        LAYER_SHAPES, 100, chunk_bytes=40, pin_memory=True
    )
    snapshot = host.snapshot()
    assert snapshot["pin_memory"] is True
    assert snapshot["pinned_tensor_bytes"] == 0


def test_residency_snapshot_separates_stable_mappings_and_cleanup_targets():
    sessions = WorkerSessions(make_pool(published=5, commits=1, sessions=6))
    residency = ResidencyManager(sessions, 200)
    sessions.residency = residency

    for session in (
        "gpu",
        "evicting",
        "dram",
        "stable_dram",
        "failed_restore",
        "failed_evict",
    ):
        sessions.create(session)

    gpu_handle = sessions.pool.allocate("gpu", "published")
    sessions.pool.bind_published("gpu", gpu_handle)
    evicting_handle = sessions.pool.allocate("evicting", "published")
    sessions.pool.bind_published("evicting", evicting_handle)
    failed_evict_handle = sessions.pool.allocate("failed_evict", "published")
    sessions.pool.bind_published("failed_evict", failed_evict_handle)

    dram_handle = residency.host.allocate("dram")
    residency.cold["dram"] = dram_handle
    residency.cold["stable_dram"] = residency.host.allocate("stable_dram")
    failed_restore_source = residency.host.allocate("failed_restore")
    residency.cold["failed_restore"] = failed_restore_source

    evict_target = residency.host.allocate("evicting")
    residency.active["evicting"] = Migration(
        "m-evict", "evict", None, 0, evicting_handle, evict_target, phase="copied"
    )
    restore_target = sessions.pool.allocate("dram", "published")
    residency.active["dram"] = Migration(
        "m-restore", "restore", None, 0, dram_handle, restore_target, phase="prepared"
    )
    failed_restore_target = sessions.pool.allocate("failed_restore", "published")
    residency.active["failed_restore"] = Migration(
        "m-failed-restore",
        "restore",
        None,
        0,
        failed_restore_source,
        failed_restore_target,
        phase="failed_pending_cleanup",
    )
    failed_evict_target = residency.host.allocate("failed_evict")
    residency.active["failed_evict"] = Migration(
        "m-failed-evict",
        "evict",
        None,
        0,
        failed_evict_handle,
        failed_evict_target,
        phase="failed_pending_cleanup",
    )
    residency.pending_close.update({"failed_restore", "failed_evict"})

    before = {
        "cold": dict(residency.cold),
        "active": dict(residency.active),
        "pending_close": set(residency.pending_close),
        "gpu_sessions": dict(sessions.pool.sessions),
    }
    snapshot = residency.snapshot(sessions.memory_read)
    assert snapshot == residency.snapshot(sessions.memory_read)
    assert residency.cold == before["cold"]
    assert residency.active == before["active"]
    assert residency.pending_close == before["pending_close"]
    assert sessions.pool.sessions == before["gpu_sessions"]

    assert snapshot["logical_sessions"] == 6
    assert snapshot["gpu_published_mappings"] == 3
    assert snapshot["dram_published_mappings"] == 3
    assert snapshot["gpu_resident_sessions"] == 1
    assert snapshot["dram_resident_sessions"] == 1
    assert snapshot["unallocated_sessions"] == 0
    assert snapshot["active_migrations"] == 4
    assert snapshot["evicting_sessions"] == 2
    assert snapshot["restoring_sessions"] == 2
    assert snapshot["failed_pending_cleanup"] == 2
    assert snapshot["pending_close_sessions"] == 2
    assert snapshot["gpu_targets_inflight"] == 1
    assert snapshot["host_targets_inflight"] == 1
    assert snapshot["gpu_targets_pending_cleanup"] == 1
    assert snapshot["host_targets_pending_cleanup"] == 1
    assert snapshot["migration_phase_counts"] == {
        "copied": 1,
        "prepared": 1,
        "failed_pending_cleanup": 2,
    }


def test_worker_resource_snapshot_aggregates_lifecycle_without_ids():
    sessions = WorkerSessions(make_pool(published=2, commits=1, sessions=2))
    sessions.residency = ResidencyManager(sessions, 100)
    sessions.create("s1")
    sessions.create("s2")
    sessions._ensure_published_slot("s1")
    sessions.begin("s1", "tx1")
    rid = "memt|s2|query|nonce1"
    sessions.prepare(rid)

    snapshot = sessions.resource_snapshot()
    assert snapshot["logical_sessions"] == 2
    assert snapshot["session_capacity"] == 2
    assert snapshot["active_requests"] == 1
    assert snapshot["active_transactions"] == 1
    assert snapshot["gpu"]["candidate_allocated_slots"] == 1
    assert snapshot["gpu"]["published_bound_sessions"] == 2
    assert snapshot["host"]["allocated_slots"] == 0
    assert snapshot["residency"]["gpu_resident_sessions"] == 2
    assert "s1" not in repr(snapshot)
    assert "s2" not in repr(snapshot)
    assert "nonce1" not in repr(snapshot)

    retiring = sessions.fence("s2", rid)
    assert len(retiring) == 1
    snapshot = sessions.resource_snapshot()
    assert snapshot["active_requests"] == 0
    assert snapshot["retiring_requests"] == 1
    sessions.finalize_release(retiring)
    assert sessions.resource_snapshot()["retiring_requests"] == 0


def test_worker_snapshot_without_residency_reports_none_for_host_tier():
    sessions = WorkerSessions(make_pool(published=2, commits=1, sessions=2))
    sessions.create("s1")
    snapshot = sessions.resource_snapshot()
    assert snapshot["host"] is None
    assert snapshot["residency"] is None
    assert snapshot["eviction"] is None
