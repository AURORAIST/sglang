"""Exercise the worker control path with real CPU tensors."""

from types import SimpleNamespace

import pytest

from sglang.srt.memory import control
from sglang.srt.memory.mount import SessionMemory
from sglang.srt.memory.protocol import CapacityError, UnknownSessionError
from sglang.srt.memory.runtime import control as worker_control
from sglang.srt.memory.runtime.worker_sessions import WorkerSessions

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
    sessions.fence("s1", rid)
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
