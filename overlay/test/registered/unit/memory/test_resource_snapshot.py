"""PR5-A1: Resource snapshot accounting for GPU, Host, Residency and WorkerSessions."""

import os
from types import SimpleNamespace
import pytest

torch = pytest.importorskip("torch")
StatePool = pytest.importorskip("sglang.srt.memory.runtime.state").StatePool
HostStatePool = pytest.importorskip("sglang.srt.memory.mem.host").HostStatePool
ResidencyManager = pytest.importorskip("sglang.srt.memory.mem.residency").ResidencyManager
from sglang.srt.memory.scheduler.lru import LRUPolicy
WorkerSessions = pytest.importorskip("sglang.srt.memory.runtime.worker_sessions").WorkerSessions

def _setup_runtime():
    layer_shapes = {0: (3,)}
    pool = StatePool(
        layer_shapes,
        max_sessions_per_rank=4,
        max_inflight_commits_per_rank=2,
        device="cpu",
        max_gpu_published_slots=2,
    )
    sessions = WorkerSessions(pool)
    # ResidencyManager needs host_bytes. Each state is 3 * 4 = 12 bytes.
    # Give it budget for 2 states = 24 bytes.
    residency = ResidencyManager(
        sessions, host_bytes=24, policy_factory=lambda _: LRUPolicy()
    )
    sessions.residency = residency
    return sessions, pool, residency

def test_snapshot_empty_pool():
    sessions, pool, residency = _setup_runtime()
    snapshot = sessions.resource_snapshot()
    
    assert snapshot["gpu"]["total_slots"] == 4 # 2 published + 2 commits
    assert snapshot["gpu"]["free_slots"] == 4
    assert snapshot["gpu"]["published_allocated"] == 0
    assert snapshot["gpu"]["published_bound"] == 0
    assert snapshot["gpu"]["candidate_allocated"] == 0
    
    assert snapshot["host"]["budget_bytes"] == 24
    assert snapshot["host"]["total_slots"] == 0 # No chunks allocated yet
    assert snapshot["host"]["allocated_slots"] == 0
    
    assert snapshot["residency"]["gpu_resident"] == 0
    assert snapshot["residency"]["dram_resident"] == 0
    assert snapshot["residency"]["unallocated"] == 0
    
    assert snapshot["sessions"]["logical"] == 0

def test_snapshot_lazy_session():
    sessions, pool, residency = _setup_runtime()
    sessions.create("a")
    snapshot = sessions.resource_snapshot()
    
    assert snapshot["sessions"]["logical"] == 1
    # Lazy session: no GPU slot allocated yet
    assert snapshot["gpu"]["published_allocated"] == 0
    assert snapshot["residency"]["unallocated"] == 1
    assert snapshot["residency"]["gpu_resident"] == 0

def test_snapshot_candidate_allocation():
    sessions, pool, residency = _setup_runtime()
    sessions.create("a")
    # Need to allocate published slot first because begin() ensure_published_slot
    pool.ensure("a")
    sessions.begin("a", "tx1")
    snapshot = sessions.resource_snapshot()
    
    assert snapshot["gpu"]["candidate_allocated"] == 1
    assert snapshot["sessions"]["transactions"] == 1
    assert snapshot["gpu"]["free_slots"] == 2 # 1 published + 1 candidate

def test_snapshot_publish_and_deferred():
    sessions, pool, residency = _setup_runtime()
    sessions.create("a")
    pool.ensure("a")
    sessions.begin("a", "tx1")
    
    # Simulate a commit to make publish valid (receipts must be APPLIED)
    # We can't easily call advance() without a RID, let's just mock the receipt status
    tx = sessions.transactions["a"]
    from sglang.srt.memory.protocol import ReceiptStatus
    tx.receipts["r1"] = ReceiptStatus.APPLIED
    
    sessions.publish("a", "tx1")
    snapshot = sessions.resource_snapshot()
    
    # Old slot should be in deferred_slots
    assert snapshot["gpu"]["deferred_slots"] == 1
    assert snapshot["gpu"]["published_allocated"] == 2 # 1 bound + 1 deferred
    assert snapshot["gpu"]["published_bound"] == 1

def test_snapshot_lease_pinning():
    sessions, pool, residency = _setup_runtime()
    sessions.create("a")
    # prepare() allocates a published slot if missing
    sessions.prepare("memt|a|query|1")
    snapshot = sessions.resource_snapshot()
    
    assert snapshot["gpu"]["active_lease_refs"] == 1
    assert snapshot["sessions"]["active_leases"] == 1
    assert snapshot["gpu"]["free_slots"] == 3 # 1 published slot taken

def test_snapshot_host_borrow():
    sessions, pool, residency = _setup_runtime()
    sessions.create("a")
    sessions.prepare("memt|a|query|1")
    sessions.fence("a", "memt|a|query|1")
    sessions.finalize_release(["memt|a|query|1"])
    
    # Evict to host
    # We need to simulate a TP-size=1 environment for residency.migrate
    scheduler = SimpleNamespace(
        ps=SimpleNamespace(dp_rank=0, attn_tp_size=1, pp_size=1, attn_cp_size=1),
        forward_stream=None,
        memory=SimpleNamespace(get_published_version=lambda s: 0, can_evict=lambda s: True)
    )
    residency.migrate(scheduler, "a", "evict", "m1")
    
    snapshot = sessions.resource_snapshot()
    assert snapshot["host"]["allocated_slots"] == 1
    assert snapshot["host"]["chunk_count"] == 1
    assert snapshot["residency"]["dram_resident"] == 1
    
    # Borrow from host
    handle = residency.cold["a"]
    with residency.host.borrow(handle, "a"):
        snapshot_inner = sessions.resource_snapshot()
        assert snapshot_inner["host"]["borrowed_slots"] == 1
        assert snapshot_inner["host"]["borrow_refs"] == 1

def test_snapshot_migration_intermediate_states():
    sessions, pool, residency = _setup_runtime()
    sessions.create("a")
    pool.ensure("a")
    
    # Manually set up a migration state to test snapshots without full execution
    from sglang.srt.memory.mem.residency import Migration
    gpu_handle = pool.published("a")
    host_handle = residency.host.allocate("a")
    
    residency.active["a"] = Migration(
        id="m1", action="evict", expected=0, version=0,
        source=gpu_handle, target=host_handle, phase="prepared"
    )
    
    snapshot = sessions.resource_snapshot()
    assert snapshot["residency"]["active_migrations"] == 1
    assert snapshot["residency"]["source_release_pending"] == 0
    
    # Move to committed phase (source release pending)
    residency.active["a"].phase = "committed"
    snapshot = sessions.resource_snapshot()
    assert snapshot["residency"]["source_release_pending"] == 1

def test_snapshot_failure_cleanup():
    sessions, pool, residency = _setup_runtime()
    sessions.create("a")
    pool.ensure("a")
    
    from sglang.srt.memory.mem.residency import Migration
    gpu_handle = pool.published("a")
    host_handle = residency.host.allocate("a")
    
    # Simulate a failed transfer
    residency.active["a"] = Migration(
        id="m1", action="evict", expected=0, version=0,
        source=gpu_handle, target=host_handle, phase="failed_pending_cleanup"
    )
    
    snapshot = sessions.resource_snapshot()
    assert snapshot["residency"]["failed_pending_cleanup"] == 1
    # Failed cleanup target resource must NOT be free
    assert snapshot["host"]["allocated_slots"] == 1
