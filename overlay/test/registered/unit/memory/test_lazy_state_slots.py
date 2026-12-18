"""Exercise the worker control path with real CPU tensors."""

import os
from types import SimpleNamespace

import pytest

from sglang.srt.memory import control
from sglang.srt.memory.mount import SessionMemory
from sglang.srt.memory.protocol import CapacityError, UnknownSessionError
from sglang.srt.memory.runtime import control as worker_control
from sglang.srt.memory.runtime.worker_sessions import WorkerSessions

pytestmark = pytest.mark.skipif(
    os.environ.get("MEMT_SLOT_POLICY", "lazy").strip().lower() != "lazy",
    reason="lazy GPU slot policy is disabled by MEMT_SLOT_POLICY",
)

torch = pytest.importorskip("torch")
StatePool = pytest.importorskip("sglang.srt.memory.runtime.state").StatePool


@pytest.fixture
def runtime():
    pool = StatePool(
        {2: (2, 3), 5: (1,)},
        max_sessions_per_rank=2,
        max_inflight_commits_per_rank=1,
        device="cpu",
    )
    return SimpleNamespace(worker_sessions=WorkerSessions(pool), kv_sessions=set())


@pytest.fixture
def scheduler(runtime):
    return SimpleNamespace(
        tp_worker=SimpleNamespace(
            model_runner=SimpleNamespace(model=SimpleNamespace(memt_runtime=runtime))
        ),
        ps=SimpleNamespace(attn_tp_rank=0),
    )


@pytest.fixture
def call(scheduler):
    def run(action, session="s1", **payload):
        return control.execute_control(
            scheduler, {"action": action, "session": session, **payload}
        )

    return run


def test_create_status_reset_and_close_without_slot(runtime, call):
    pool = runtime.worker_sessions.pool
    free = pool.free_slots
    call("create", memory_read=False)
    call("create", "s2")
    assert call("status")["memory_read"] is False
    with pytest.raises(CapacityError, match="session capacity"):
        call("create", "s3")
    call("reset")
    call("close")
    assert call("close")["status"] == "closed"
    assert pool.sessions == {}
    assert pool.free_slots == free
    with pytest.raises(UnknownSessionError):
        call("status")
    call("create", "s3")
    assert pool.free_slots == free


def test_first_query_allocates_and_close_returns_zeroed_slot(runtime, call):
    sessions = runtime.worker_sessions
    pool = sessions.pool
    free = pool.free_slots
    call("create")
    rid = "memt|s1|query|first"
    call("prepare", request_id=rid)
    slot = sessions.requests[rid].slot
    assert pool.sessions == {"s1": slot}
    assert pool.free_slots == free - 1
    for layer in pool.storage.values():
        assert not torch.count_nonzero(layer[slot])
        layer[slot].fill_(9)
    call("close")
    assert not sessions.requests
    assert pool.free_slots == free
    call("create", "s2")
    call("prepare", "s2", request_id="memt|s2|query|first")
    assert pool.sessions["s2"] == slot
    assert all(not torch.count_nonzero(layer[slot]) for layer in pool.storage.values())


def test_first_begin_allocates_both_slots_and_close_returns_them(runtime, call):
    sessions = runtime.worker_sessions
    pool = sessions.pool
    free = pool.free_slots
    call("create")
    call("begin", transaction="t1")
    published = pool.sessions["s1"]
    candidate = sessions.transactions["s1"].slot
    assert published != candidate
    assert pool.free_slots == free - 2
    for layer in pool.storage.values():
        assert torch.equal(layer[published], layer[candidate])
    call("close")
    assert not sessions.transactions
    assert pool.sessions == {}
    assert pool.free_slots == free


def test_failed_slot_return_can_be_retried(runtime, call, monkeypatch):
    sessions = runtime.worker_sessions
    pool = sessions.pool
    call("create")
    call("prepare", request_id="memt|s1|query|first")
    slot = pool.sessions["s1"]
    return_slot = pool.return_slot

    def fail_return(slot):
        raise RuntimeError("slot release failed")

    monkeypatch.setattr(pool, "return_slot", fail_return)
    with pytest.raises(RuntimeError, match="slot release failed"):
        call("close")
    assert sessions.contains("s1")
    assert pool.sessions == {"s1": slot}

    monkeypatch.setattr(pool, "return_slot", return_slot)
    call("close")
    assert not sessions.contains("s1")
    assert pool.sessions == {}
    assert pool.free_slots == 3


def test_clone_of_empty_session_stays_empty(runtime, call):
    sessions = runtime.worker_sessions
    call("create")
    call("create", "s2", source="s1")
    assert sessions.contains("s2")
    assert sessions.pool.sessions == {}
    assert call("status", "s2")["has_memory"] is False


def test_clone_of_published_session_copies_its_slot(runtime, call):
    sessions = runtime.worker_sessions
    pool = sessions.pool
    call("create")
    call("begin", transaction="t1")
    rid = "memt|s1|commit:1|first"
    call("prepare", transaction="t1", request_id=rid)
    candidate = sessions.requests[rid].slot
    for layer in pool.storage.values():
        layer[candidate].fill_(9)
    sessions.advance(rid, 1)
    sessions.finalize_release(sessions.fence("s1", rid))
    call("publish", transaction="t1")
    call("create", "s2", source="s1")
    assert pool.sessions["s1"] == candidate
    clone = pool.sessions["s2"]
    assert clone != candidate
    assert call("status", "s2")["has_memory"] is True
    assert all(
        torch.equal(layer[clone], layer[candidate]) for layer in pool.storage.values()
    )


def test_empty_snapshot_export_does_not_allocate(runtime, call, monkeypatch, tmp_path):
    pytest.importorskip("safetensors")
    monkeypatch.setenv("MEMT_STATE_DIRECTORY", str(tmp_path))
    monkeypatch.setenv("MEMT_HF_SNAPSHOT_IDENTITY", "test")
    monkeypatch.setenv("MEMT_MEMORY_ENCODING", "test")
    call("create")
    result = call("export", encoding="test", file="empty.safetensors")
    assert result["has_memory"] is False
    assert (tmp_path / result["file"]).is_file()
    assert runtime.worker_sessions.pool.sessions == {}


def test_worker_close_handles_native_close_callback(
    runtime, scheduler, call, monkeypatch
):
    scheduler.memory = SessionMemory(scheduler, runtime)
    call("create")
    call("prepare", request_id="memt|s1|query|first")
    scheduler.memory._adopt("s1")
    runtime.kv_sessions.add("s1")
    monkeypatch.setattr(
        worker_control,
        "close_kv",
        lambda scheduler, session: scheduler.memory.on_native_closed(session),
    )

    assert call("close")["status"] == "closed"
    assert not scheduler.memory.handles("s1")
    assert not runtime.kv_sessions
    assert not runtime.worker_sessions.contains("s1")
    assert runtime.worker_sessions.pool.free_slots == 3


def test_pending_fence_keeps_lease_until_finalize(runtime, call):
    from sglang.srt.memory.protocol import SessionError

    sessions = runtime.worker_sessions
    call("create")
    rid = "memt|s1|query|first"
    call("prepare", request_id=rid)
    record = sessions.requests[rid]
    ids = sessions.fence("s1", rid)
    assert rid not in sessions.requests
    assert record.lease.state == "release_pending"
    with pytest.raises(SessionError, match="request lease"):
        sessions.pool.return_slot(record.lease.handle)
    assert ids == sessions.fence("s1", rid)
    sessions.finalize_release(ids)
    sessions.finalize_release(ids)
    assert record.lease.state == "released"
    call("close")
    assert sessions.pool.free_slots == 3


def test_slot_generation_and_promotion_reject_stale_handles(runtime):
    from sglang.srt.memory.protocol import SessionError

    pool = runtime.worker_sessions.pool
    pool.ensure("s1")
    old = pool.published("s1")
    candidate = pool.allocate("s1", "candidate", "t1")
    with pytest.raises(SessionError, match="mismatched"):
        pool.promote("s1", old, candidate, "different")
    promoted = pool.promote("s1", old, candidate, "t1")
    assert promoted.slot == candidate.slot
    assert promoted.generation == candidate.generation
    with pytest.raises(SessionError, match="mismatched"):
        pool.return_slot(candidate)
    pool.return_slot(old)
    replacement = pool.allocate("s1", "published")
    assert replacement.slot == old.slot
    assert replacement.generation > old.generation
    with pytest.raises(SessionError, match="mismatched"):
        pool.return_slot(old)
    pool.validate(replacement, owner="s1", role="published")


def test_fence_sync_failure_keeps_lease(runtime, scheduler, call):
    from sglang.srt.memory.runtime.control import WorkerControl

    call("create")
    rid = "memt|s1|query|first"
    call("prepare", request_id=rid)

    def synchronize():
        raise RuntimeError("test synchronization failure")

    scheduler.forward_stream = SimpleNamespace(synchronize=synchronize)
    with pytest.raises(RuntimeError, match="synchronization failure"):
        WorkerControl(scheduler)._retire("s1", rid)
    assert rid in runtime.worker_sessions.retiring
    assert rid not in runtime.worker_sessions.requests
    scheduler.forward_stream.synchronize = lambda: None
    WorkerControl(scheduler)._retire("s1", rid)
    assert not runtime.worker_sessions.retiring


def test_manual_round_trip_and_cold_close(runtime, scheduler, call, monkeypatch):
    from sglang.srt.memory.protocol import SessionError

    monkeypatch.setenv("MEMT_MAX_HOST_STATE_BYTES", "64")
    scheduler.memory = SessionMemory(scheduler, runtime)
    sessions = runtime.worker_sessions
    pool = sessions.pool
    call("create")
    rid = "memt|s1|query|first"
    call("prepare", request_id=rid)
    old = pool.published("s1")
    for layer, tensor in pool.storage.items():
        tensor[old.slot].fill_(layer + 3)
    with pytest.raises(SessionError, match="idle"):
        call("evict", migration_id="busy")
    call("fence", request_id=rid)
    scheduler.memory.published["s1"] = 5
    result = call("evict", migration_id="out", expected_version=5)
    assert result == call("evict", migration_id="out", expected_version=5)
    assert result["residency"] == "dram_resident"
    assert not pool.sessions
    assert sessions.residency.host.used_slots() == 1
    with pytest.raises(SessionError, match="restore_required"):
        call("prepare", request_id="memt|s1|query|cold")
    call("create", "s2")
    call("prepare", "s2", request_id="memt|s2|query|first")
    assert pool.published("s2").slot == old.slot
    assert call("restore", migration_id="in")["published_version"] == 5
    restored = pool.published("s1")
    assert restored.slot != old.slot
    for layer, tensor in pool.storage.items():
        assert torch.equal(
            tensor[restored.slot], torch.full_like(tensor[restored.slot], layer + 3)
        )
    assert sessions.residency.host.used_slots() == 0
    call("evict", migration_id="out_again")
    call("close")
    assert sessions.residency.host.used_slots() == 0


def test_host_chunk_budget_and_stale_view():
    from sglang.srt.memory.protocol import SessionError
    from sglang.srt.memory.runtime.host_state import HostStatePool

    host = HostStatePool({2: (2,), 5: (1,)}, 36, chunk_bytes=24)
    first = host.allocate("s1")
    second = host.allocate("s2")
    assert host.allocated_bytes() == 24
    tail = host.allocate("s3")
    assert host.allocated_bytes() == 36
    with pytest.raises(CapacityError):
        host.allocate("s4")
    with host.get_layer(2, first) as layer:
        assert layer.shape == (2,)
        with pytest.raises(SessionError, match="borrowed"):
            host.release(first)
    host.release(first)
    again = host.allocate("s1")
    assert again.slot == first.slot
    with pytest.raises(SessionError, match="mismatched"):
        host.release(first)
    host.release(again)
    host.release(second)
    assert host.shrink_empty_chunks() == 24
    assert host.used_slots() == 1
    host.validate(tail, "s3")


def test_unsettled_copy_keeps_source_and_target(runtime, scheduler, call, monkeypatch):
    from sglang.srt.memory.runtime.residency import MigrationPending
    from sglang.srt.memory.runtime.transfer import TransferError

    monkeypatch.setenv("MEMT_MAX_HOST_STATE_BYTES", "64")
    sessions = runtime.worker_sessions
    call("create")
    call("prepare", request_id="memt|s1|query|first")
    call("fence")
    call("ensure_gpu", migration_id="probe")

    def fail_copy(*args):
        raise TransferError("uncertain", settled=False)

    monkeypatch.setattr(sessions.residency.transfer, "copy_gpu_to_host", fail_copy)
    with pytest.raises(MigrationPending):
        call("evict", migration_id="out")
    assert sessions.residency.state("s1") == "failed_pending_cleanup"
    assert sessions.pool.published("s1") is not None
    assert sessions.residency.host.used_slots() == 1
    with pytest.raises(MigrationPending):
        call("close")


def test_native_close_waits_for_unsettled_transfer(
    runtime, scheduler, call, monkeypatch
):
    from sglang.srt.memory.protocol import UnknownSessionError
    from sglang.srt.memory.runtime.residency import MigrationPending
    from sglang.srt.memory.runtime.transfer import TransferError

    monkeypatch.setenv("MEMT_MAX_HOST_STATE_BYTES", "64")
    scheduler.memory = SessionMemory(scheduler, runtime)
    sessions = runtime.worker_sessions
    call("create")
    scheduler.memory._adopt("s1")
    call("prepare", request_id="memt|s1|query|first")
    call("fence")
    call("ensure_gpu", migration_id="probe")

    def fail_copy(*args):
        raise TransferError("uncertain", settled=False)

    monkeypatch.setattr(sessions.residency.transfer, "copy_gpu_to_host", fail_copy)
    with pytest.raises(MigrationPending):
        call("evict", migration_id="out")
    scheduler.memory.on_native_closed("s1")
    assert sessions.contains("s1")
    assert "s1" in sessions.residency.pending_close
    with pytest.raises(UnknownSessionError, match="closed during"):
        call("evict", migration_id="out")
    assert not sessions.contains("s1")
    assert not scheduler.memory.handles("s1")
    assert not sessions.residency.active
    assert sessions.residency.host.used_slots() == 0
    assert sessions.pool.free_slots == 3


def test_gpu_capacity_is_independent_of_logical_sessions(monkeypatch):
    from sglang.srt.memory.runtime.residency import ResidencyManager

    pool = StatePool(
        {2: (1,)},
        max_sessions_per_rank=2,
        max_inflight_commits_per_rank=1,
        device="cpu",
        max_gpu_published_slots=1,
    )
    sessions = WorkerSessions(pool)
    residency = ResidencyManager(sessions, 16)
    sessions.residency = residency
    scheduler = SimpleNamespace()
    sessions.create("s1")
    sessions.create("s2")
    sessions.begin("s1", "t1")
    sessions.abort("s1", "t1")
    with pytest.raises(CapacityError):
        sessions.begin("s2", "t2")
    residency.migrate(scheduler, "s1", "evict", "out")
    sessions.begin("s2", "t2")
    with pytest.raises(CapacityError):
        residency.migrate(scheduler, "s1", "restore", "in")
    assert residency.state("s1") == "dram_resident"
    assert residency.host.used_slots() == 1


def test_late_control_cannot_close_a_recreated_session(runtime, call):
    call("create", instance="old")
    call("close", instance="old")
    call("create", instance="new")
    with pytest.raises(UnknownSessionError):
        call("close", instance="old")
    assert runtime.worker_sessions.contains("s1")


def test_new_instance_does_not_inherit_published_version(runtime, scheduler, call):
    scheduler.memory = SessionMemory(scheduler, runtime)
    call("create", instance="old")
    call("begin", instance="old", transaction="t1")
    call("publish", instance="old", transaction="t1")
    assert call("status", instance="old")["published_version"] == 1
    call("close", instance="old")
    call("create", instance="new")
    assert call("status", instance="new")["published_version"] == 0


def test_cold_reset_and_clone_require_restore(runtime, call, monkeypatch):
    from sglang.srt.memory.protocol import RestoreRequired, SessionError

    monkeypatch.setenv("MEMT_MAX_HOST_STATE_BYTES", "64")
    sessions = runtime.worker_sessions
    call("create")
    call("begin", transaction="candidate")
    with pytest.raises(SessionError, match="idle"):
        call("evict", migration_id="candidate")
    call("abort", transaction="candidate")
    call("evict", migration_id="out")
    before = sessions.audit_slots()
    with pytest.raises(RestoreRequired):
        call("reset")
    with pytest.raises(RestoreRequired):
        call("create", "clone", source="s1")
    assert not sessions.contains("clone")
    assert sessions.audit_slots() == before
    call("restore", migration_id="back")
    call("create", "clone", source="s1")
    assert sessions.contains("clone")
    call("reset")
