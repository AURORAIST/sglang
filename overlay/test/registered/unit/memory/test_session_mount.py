"""Session lifecycle: the native session exists first, memory attaches to it."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from sglang.srt.memory.mount import SessionMemory, Mount
_install_commit_write_window = Mount._install_commit_write_window


class FakePool:
    def __init__(self) -> None:
        self.sessions: dict[str, int] = {}


class FakeWorkerSessions:
    def __init__(self) -> None:
        self.pool = FakePool()
        self.registered: set[str] = set()
        self.requests: dict[str, object] = {}

    def contains(self, session: str) -> bool:
        return session in self.registered


class FakeRuntime:
    def __init__(self) -> None:
        self.worker_sessions = FakeWorkerSessions()
        self.kv_sessions: set[str] = set()


class FakeStreamingCache:
    def __init__(self) -> None:
        self.stamps: dict[str, int] = {}

    def set_memory_version(self, session_id: str, version: int | None) -> None:
        if version is None:
            self.stamps.pop(session_id, None)
        else:
            self.stamps[session_id] = version


class FakeController:
    """Stands in for ``SessionController``: the native side of the pair."""

    def __init__(self) -> None:
        self.sessions: dict[str, object] = {}
        self.opened: list[str] = []
        self.closed: list[str] = []
        self.on_session_closed = None

    def __contains__(self, session_id: str) -> bool:
        return session_id in self.sessions

    def get(self, session_id: str):
        return self.sessions.get(session_id)

    def open(self, recv_req):
        self.opened.append(recv_req.session_id)
        # The native session before its first request: no req nodes, so the
        # shadow warm-up sees a zero-length prefix instead of reading KV state.
        self.sessions[recv_req.session_id] = SimpleNamespace(
            req_nodes={},
            committed_origin_len=0,
            _inflight=False,
            last_active_time=0.0,
            prefix_token_ids=None,
        )
        return SimpleNamespace(session_id=recv_req.session_id, success=True)

    def close(self, recv_req):
        self.closed.append(recv_req.session_id)
        self.sessions.pop(recv_req.session_id, None)
        if self.on_session_closed is not None:
            self.on_session_closed(recv_req.session_id)


class FakeScheduler:
    def __init__(self, *, streaming: bool = True) -> None:
        self.server_args = SimpleNamespace(enable_streaming_session=streaming)
        self.tree_cache = FakeStreamingCache()
        self.session_controller = FakeController()
        self.chunked_prefill_size = -1
        self.memory = None


@pytest.fixture()
def mount(monkeypatch) -> tuple[SessionMemory, FakeRuntime, FakeScheduler, list]:
    runtime = FakeRuntime()
    scheduler = FakeScheduler()
    memory = SessionMemory(scheduler, runtime)
    scheduler.memory = memory
    scheduler.session_controller.on_session_closed = memory.on_native_closed
    calls: list[dict] = []

    def control(envelope: dict):
        calls.append(dict(envelope))
        session = envelope["session"]
        if envelope["action"] == "create":
            runtime.worker_sessions.registered.add(session)
            return {"status": "new"}
        if envelope["action"] == "close":
            runtime.worker_sessions.registered.discard(session)
            runtime.kv_sessions.discard(session)
            return {"status": "closed"}
        if envelope["action"] == "fence":
            runtime.worker_sessions.requests.pop(envelope["request_id"], None)
            return {"status": "idle"}
        raise AssertionError(f"unexpected control action {envelope['action']}")

    monkeypatch.setattr(memory, "_control", control)
    return memory, runtime, scheduler, calls


def test_open_creates_the_native_session_before_memory(mount):
    memory, runtime, scheduler, calls = mount

    output = memory.open(SimpleNamespace(session_id="s1"))

    assert output.success is True
    # The native session exists first, with the caller's own parameters, and
    # memory only attaches to it.
    assert scheduler.session_controller.opened == ["s1"]
    assert calls == [{"action": "create", "session": "s1", "retain_kv": False}]
    assert runtime.worker_sessions.contains("s1")
    assert runtime.worker_sessions.pool.sessions == {}
    # SGLang owns the native KV, so it registers the session with MemT.
    assert runtime.kv_sessions == {"s1"}
    assert memory.version("s1") == 0
    assert scheduler.tree_cache.stamps == {"s1": 0}


def test_open_is_idempotent(mount):
    memory, _, _, calls = mount
    memory.open(SimpleNamespace(session_id="s1"))
    memory.open(SimpleNamespace(session_id="s1"))

    assert [call["action"] for call in calls] == ["create"]


def test_open_adopts_a_session_the_client_already_created(mount):
    memory, runtime, scheduler, calls = mount
    runtime.worker_sessions.registered.add("s1")

    output = memory.open(SimpleNamespace(session_id="s1"))

    assert output.success is True
    assert calls == []
    assert memory.handles("s1")
    assert runtime.worker_sessions.pool.sessions == {}
    assert scheduler.tree_cache.stamps == {"s1": 0}


def test_open_without_kv_retention_does_not_claim_the_native_session(mount):
    memory, runtime, _, calls = mount
    memory.scheduler.server_args.enable_streaming_session = False

    memory.open(SimpleNamespace(session_id="s1"))

    assert calls == [{"action": "create", "session": "s1", "retain_kv": False}]
    assert runtime.kv_sessions == set()


def test_open_reports_failure_when_memory_rejects_it(mount, monkeypatch):
    memory, _, scheduler, _ = mount

    def control(envelope):
        raise RuntimeError("session capacity exhausted")

    monkeypatch.setattr(memory, "_control", control)

    output = memory.open(SimpleNamespace(session_id="s1"))

    assert output.success is False
    assert not memory.handles("s1")
    # The native session SGLang just opened is not left behind.
    assert scheduler.session_controller.closed == ["s1"]


def test_publish_bumps_the_version_that_invalidates_kv(mount):
    memory, _, scheduler, _ = mount
    memory.open(SimpleNamespace(session_id="s1"))

    assert memory.note_publish("s1") == 1

    assert memory.version("s1") == 1
    assert scheduler.tree_cache.stamps == {"s1": 1}


def test_close_releases_memory_after_the_native_release(mount):
    memory, runtime, scheduler, calls = mount
    memory.open(SimpleNamespace(session_id="s1"))

    memory.on_native_closed("s1")

    assert [call["action"] for call in calls] == ["create", "close"]
    assert memory.handles("s1") is False
    assert "s1" not in runtime.kv_sessions
    assert scheduler.tree_cache.stamps == {}


def test_close_is_idempotent(mount):
    memory, _, _, calls = mount
    memory.open(SimpleNamespace(session_id="s1"))
    memory.on_native_closed("s1")
    memory.on_native_closed("s1")

    assert [call["action"] for call in calls] == ["create", "close"]


def test_native_close_keeps_registration_for_retry_on_worker_failure(
    mount, monkeypatch
):
    memory, runtime, _, _ = mount
    memory.open(SimpleNamespace(session_id="s1"))
    control = memory._control

    def fail_close(envelope):
        raise RuntimeError("slot release failed")

    monkeypatch.setattr(memory, "_control", fail_close)
    memory.on_native_closed("s1")
    assert memory.handles("s1")
    assert runtime.worker_sessions.contains("s1")

    monkeypatch.setattr(memory, "_control", control)
    memory.on_native_closed("s1")
    assert not memory.handles("s1")
    assert not runtime.worker_sessions.contains("s1")


def test_close_keeps_memt_register_truthful_when_native_kv_is_gone(mount):
    memory, runtime, _, _ = mount
    memory.open(SimpleNamespace(session_id="s1"))
    assert runtime.kv_sessions == {"s1"}

    memory.close("s1", native_released=True)

    # MemT's own close must not look for a native session that no longer exists.
    assert runtime.kv_sessions == set()


# -- turn gate: a finished commit is not a completed turn --


def memory_request(operation: str, *, session: str = "s1", length: int = 4):
    return SimpleNamespace(
        request=SimpleNamespace(
            session=session, operation=operation, length=length, rid="memt-r1"
        ),
        complete=False,
        receipt="r1",
    )


def generate(rid: str = "memt-r1") -> SimpleNamespace:
    return SimpleNamespace(
        rid=rid,
        session_id=None,
        session_params=None,
        input_ids=[1, 2, 3, 4],
    )


def test_a_finished_commit_keeps_the_next_turn_out_until_publish(mount):
    memory, runtime, _, _ = mount
    memory.open(SimpleNamespace(session_id="s1"))
    runtime.worker_sessions.requests["memt-r1"] = memory_request("commit")
    runtime.worker_sessions.requests["memt-r2"] = memory_request("query")

    memory.retire("memt-r1", succeeded=True)

    rejection = memory.check_admission(generate("memt-r2"))
    assert rejection is not None
    assert "not published" in rejection.abort_message


def test_publish_reopens_the_session_for_the_next_turn(mount):
    memory, runtime, _, _ = mount
    memory.open(SimpleNamespace(session_id="s1"))
    runtime.worker_sessions.requests["memt-r1"] = memory_request("commit")
    runtime.worker_sessions.requests["memt-r2"] = memory_request("query")
    memory.retire("memt-r1", succeeded=True)

    memory.before_control({"action": "publish", "session": "s1"})
    memory.after_control({"action": "publish", "session": "s1"}, True)

    # Published, but not confirmed by the other ranks yet.
    assert memory.check_admission(generate("memt-r2")) is not None
    memory.confirm_invalidation("s1")

    assert memory.check_admission(generate("memt-r2")) is None


def test_an_aborted_commit_does_not_block_the_next_turn(mount):
    memory, runtime, _, _ = mount
    memory.open(SimpleNamespace(session_id="s1"))
    runtime.worker_sessions.requests["memt-r1"] = memory_request("commit")
    runtime.worker_sessions.requests["memt-r2"] = memory_request("query")

    memory.retire("memt-r1", succeeded=False)

    # Abort keeps the published state, so nothing has to be published.
    assert memory.check_admission(generate("memt-r2")) is None


def test_admission_records_the_version_it_reads(mount, monkeypatch):
    """The version a request reads is what its finished rows are judged against."""
    memory, runtime, scheduler, _ = mount
    memory.open(SimpleNamespace(session_id="s1"))

    class Cache:
        def __init__(self):
            self.admission_versions = {}
            self.stamps = {}

        def set_memory_version(self, session_id, version):
            self.stamps[session_id] = version

    cache = Cache()
    monkeypatch.setattr(scheduler, "tree_cache", cache)

    runtime.worker_sessions.requests["memt-q"] = memory_request("query")
    assert memory.check_admission(generate("memt-q")) is None
    assert cache.admission_versions == {"memt-q": 0}

    # A terminal request that never reaches the save path must not linger.
    memory.retire("memt-q")
    assert cache.admission_versions == {}


def test_a_publish_stays_blocked_until_the_invalidation_is_confirmed(mount):
    """Publish is not readable until every rank confirmed its invalidation."""
    memory, runtime, _, _ = mount
    memory.open(SimpleNamespace(session_id="s1"))
    memory.before_control({"action": "publish", "session": "s1"})
    memory.after_control({"action": "publish", "session": "s1"}, True)

    assert memory.audit()["invalidation_pending"] == ["s1"]

    runtime.worker_sessions.requests["memt-q"] = memory_request("query")
    rejection = memory.check_admission(generate("memt-q"))
    assert rejection is not None
    assert "invalidation" in rejection.abort_message

    assert memory.confirm_invalidation("s1") == 1
    assert memory.audit()["invalidation_pending"] == []
    assert memory.check_admission(generate("memt-q")) is None


def test_a_failed_fence_keeps_the_session_closed(mount, monkeypatch):
    """Fail closed: an unproven commit must not become readable."""
    memory, runtime, _, _ = mount
    memory.open(SimpleNamespace(session_id="s1"))
    runtime.worker_sessions.requests["memt-r1"] = memory_request("commit")
    runtime.worker_sessions.requests["memt-r2"] = memory_request("query")

    def control(envelope):
        raise RuntimeError("scheduler is gone")

    monkeypatch.setattr(memory, "_control", control)

    memory.retire("memt-r1", succeeded=True)

    rejection = memory.check_admission(generate("memt-r2"))
    assert rejection is not None
    assert "not published" in rejection.abort_message


def test_a_session_opened_by_the_control_plane_gets_memory(mount):
    """MemT's own client opens KV from the control plane, not /open_session."""
    memory, runtime, scheduler, calls = mount
    scheduler.session_controller.open(SimpleNamespace(session_id="s1", timeout=None))
    # The hook is what the SessionController calls; drive it directly here.
    memory.on_native_opened("s1")

    assert memory.handles("s1")
    assert calls == [{"action": "create", "session": "s1", "retain_kv": False}]
    assert runtime.kv_sessions == {"s1"}
    assert scheduler.tree_cache.stamps == {"s1": 0}


def test_echo_publish_invalidates_kv_on_a_rank_without_memory(mount):
    """A rank that only served KV must still drop it after a publish."""
    memory, _, scheduler, _ = mount

    assert memory.echo_publish("s-elsewhere") == 1
    # The owner's version is authoritative: every rank converges on it, so a
    # later turn cannot be served from rows built before that publish.
    assert memory.echo_publish("s-elsewhere", 4) == 4
    assert memory.echo_publish("s-elsewhere", 2) == 4  # never goes backwards

    # The rank holds no memory session here, only stale KV to invalidate.
    assert memory.handles("s-elsewhere") is False
    assert scheduler.tree_cache.stamps == {"s-elsewhere": 4}


def test_audit_reports_holders_and_the_gate(mount):
    memory, runtime, _, _ = mount
    memory.open(SimpleNamespace(session_id="s1"))
    runtime.worker_sessions.requests["memt-r1"] = memory_request("commit")
    memory.retire("memt-r1", succeeded=True)

    state = memory.audit()

    assert state["attached"] == ["s1"]
    assert state["published"] == {"s1": 0}
    assert state["pending_commit"] == ["s1"]


def test_attach_failure_propagates_so_the_open_can_roll_back(mount, monkeypatch):
    """A session without memory state must not stay open."""
    memory, _, scheduler, _ = mount
    scheduler.session_controller.open(SimpleNamespace(session_id="s1", timeout=None))

    def control(envelope):
        raise RuntimeError("session capacity exhausted")

    monkeypatch.setattr(memory, "_control", control)

    with pytest.raises(RuntimeError):
        memory.on_native_opened("s1")

    # Nothing half-built is left behind on the memory side either.
    assert memory.handles("s1") is False
    assert scheduler.tree_cache.stamps == {}


def test_publish_reset_does_not_end_the_session(monkeypatch):
    """MemT's publish closes the native KV; that is not a session close."""
    memory_control = sys.modules["sglang.srt.memory.control"]

    runtime = FakeRuntime()
    scheduler = FakeScheduler()
    memory = SessionMemory(scheduler, runtime)
    scheduler.memory = memory
    scheduler.session_controller.on_session_closed = memory.on_native_closed
    monkeypatch.setattr(memory, "_control", lambda envelope: {"status": "ok"})
    memory.open(SimpleNamespace(session_id="s1"))

    import sglang.srt.memory.runtime.control as memt_control

    def worker_control(sched, envelope):
        if envelope["action"] == "publish":
            # reset_kv -> SessionController.close -> session closed event
            sched.session_controller.on_session_closed(envelope["session"])
        return {"status": "ok"}

    monkeypatch.setattr(memt_control, "worker_control", worker_control)
    result: dict = {"rank": 0, "ok": True, "result": None}

    memory_control._run_control(
        scheduler,
        {"rank": 0, "action": "publish", "session": "s1", "transaction": "t1"},
        result,
    )

    assert result["ok"] is True
    assert memory.handles("s1") is True
    assert memory.version("s1") == 1


def test_commit_chunk_yields_one_turn_to_decode(monkeypatch):
    """A continuing write alternates with decode, then resumes next turn."""

    class FakeScheduler:
        def get_new_batch_prefill(self, running_batch):
            return "native-prefill"

    scheduler = FakeScheduler()
    commit = SimpleNamespace(rid="memt|s1|commit:4000|nonce")
    extend = SimpleNamespace(is_extend=lambda: True)
    decode = SimpleNamespace(is_extend=lambda: False)
    running = SimpleNamespace(
        is_empty=lambda: False,
        is_prefill_only=False,
    )
    scheduler.last_batch = SimpleNamespace(
        forward_mode=extend,
        chunked_req=commit,
        # Native has already removed the paused write from this list.
        reqs=[],
    )

    _install_commit_write_window(scheduler)
    plan = scheduler.get_new_batch_prefill(running)
    assert plan.batch_to_run is None
    assert plan.running_batch is running

    scheduler.last_batch = SimpleNamespace(forward_mode=decode, chunked_req=None)
    assert scheduler.get_new_batch_prefill(running) == "native-prefill"

    scheduler.last_batch = SimpleNamespace(forward_mode=extend, chunked_req=None)
    assert scheduler.get_new_batch_prefill(running) == "native-prefill"

    idle = SimpleNamespace(is_empty=lambda: True, is_prefill_only=False)
    scheduler.last_batch = SimpleNamespace(forward_mode=extend, chunked_req=commit)
    assert scheduler.get_new_batch_prefill(idle) == "native-prefill"

    query = SimpleNamespace(rid="memt|s1|query:4000|nonce")
    scheduler.last_batch = SimpleNamespace(
        forward_mode=extend, chunked_req=query, reqs=[]
    )
    plan = scheduler.get_new_batch_prefill(running)
    assert plan.batch_to_run is None
    assert plan.running_batch is running

    # A small query that finished in one prefill step still yields once before
    # the scheduler admits the next waiting prefill.
    finished = SimpleNamespace(
        forward_mode=extend,
        chunked_req=None,
        reqs=[SimpleNamespace(rid="memt|s1|query:39|nonce")],
        _memt_prefill=True,
    )
    scheduler.last_batch = finished
    plan = scheduler.get_new_batch_prefill(running)
    assert plan.batch_to_run is None
    assert plan.running_batch is running

    # Scheduler-level marker also survives native batch copies.
    copied = SimpleNamespace(forward_mode=extend, chunked_req=None, reqs=[])
    scheduler.last_batch = copied
    scheduler._memt_prefill_pending = True
    plan = scheduler.get_new_batch_prefill(running)
    assert plan.batch_to_run is None
    assert scheduler._memt_prefill_pending is False

