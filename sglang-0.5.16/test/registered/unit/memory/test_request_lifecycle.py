"""Request lifecycle: admission checks, retirement, and preemption policy."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from sglang.srt.memory.protocol import MemoryRequest

from sglang.srt.memory.mount import SessionMemory

QUERY = "memt|s1|query|n1"
COMMIT = "memt|s1|commit:4|n1"


class FakePool:
    def __init__(self) -> None:
        self.sessions: dict[str, int] = {}


class FakeWorkerSessions:
    def __init__(self) -> None:
        self.pool = FakePool()
        self.requests: dict[str, object] = {}


class FakeRuntime:
    def __init__(self) -> None:
        self.worker_sessions = FakeWorkerSessions()
        self.kv_sessions: set[str] = set()


class FakeTreeCache:
    def set_memory_version(self, session_id, version) -> None:
        pass


def make_mount(monkeypatch, *, chunked_prefill=None):
    runtime = FakeRuntime()
    scheduler = SimpleNamespace(
        server_args=SimpleNamespace(enable_streaming_session=False),
        tree_cache=FakeTreeCache(),
        session_controller={},
        chunked_prefill_size=chunked_prefill,
    )
    memory = SessionMemory(scheduler, runtime)
    calls: list[dict] = []

    def control(envelope):
        calls.append(dict(envelope))
        runtime.worker_sessions.requests.pop(envelope["request_id"], None)
        return {"status": "idle"}

    monkeypatch.setattr(memory, "_control", control)
    runtime.calls = calls
    return memory, runtime


def add_record(runtime, rid, *, complete=False):
    request = MemoryRequest.from_rid(rid)
    record = SimpleNamespace(request=request, complete=complete, slot=0)
    runtime.worker_sessions.requests[rid] = record
    return record


def gen(rid, *, session_id=None, session_params=None, tokens=4):
    return SimpleNamespace(
        rid=rid,
        session_id=session_id,
        session_params=session_params,
        input_ids=[0] * tokens,
    )


def test_non_memory_request_is_never_touched(monkeypatch):
    memory, _ = make_mount(monkeypatch)

    assert memory.check_admission(gen("plain-rid")) is None


def test_absent_or_retired_record_is_rejected(monkeypatch):
    memory, runtime = make_mount(monkeypatch)

    assert memory.check_admission(gen(QUERY)).rid == QUERY

    add_record(runtime, QUERY, complete=True)
    assert memory.check_admission(gen(QUERY)).abort_message.startswith(
        "Memory request is absent"
    )


def test_top_level_session_id_is_reserved_for_the_request_id(monkeypatch):
    memory, runtime = make_mount(monkeypatch)
    add_record(runtime, QUERY)

    rejection = memory.check_admission(gen(QUERY, session_id="s1"))

    assert "session in the request ID" in rejection.abort_message


def test_commit_must_not_continue_a_native_session(monkeypatch):
    memory, runtime = make_mount(monkeypatch)
    add_record(runtime, COMMIT)

    rejection = memory.check_admission(
        gen(COMMIT, session_params=SimpleNamespace(id="s1"))
    )

    assert "must not continue" in rejection.abort_message


def test_commit_must_be_one_complete_prefill(monkeypatch):
    memory, runtime = make_mount(monkeypatch)
    add_record(runtime, COMMIT)

    assert memory.check_admission(gen(COMMIT, tokens=4)) is None

    rejection = memory.check_admission(gen(COMMIT, tokens=3))
    assert "complete prefill" in rejection.abort_message


def test_commit_cannot_be_split_by_chunked_prefill(monkeypatch):
    memory, runtime = make_mount(monkeypatch, chunked_prefill=8192)
    add_record(runtime, COMMIT)

    rejection = memory.check_admission(gen(COMMIT))

    assert "chunked prefill" in rejection.abort_message


def test_query_session_must_match_its_prepared_record(monkeypatch):
    memory, runtime = make_mount(monkeypatch)
    add_record(runtime, QUERY)

    assert memory.check_admission(gen(QUERY)) is None
    assert (
        memory.check_admission(gen(QUERY, session_params=SimpleNamespace(id="s1")))
        is None
    )

    rejection = memory.check_admission(
        gen(QUERY, session_params=SimpleNamespace(id="other"))
    )
    assert "session mismatch" in rejection.abort_message


def test_retiring_a_request_fences_it_once(monkeypatch):
    memory, runtime = make_mount(monkeypatch)
    add_record(runtime, QUERY)

    memory.retire(QUERY)
    memory.retire(QUERY)

    assert runtime.calls == [
        {"action": "fence", "session": "s1", "request_id": QUERY}
    ]
    assert runtime.worker_sessions.requests == {}


def test_retirement_survives_a_reentrant_abort(monkeypatch):
    memory, runtime = make_mount(monkeypatch)
    add_record(runtime, QUERY)
    seen: list[str] = []

    def control(envelope):
        runtime.calls.append(dict(envelope))
        # MemT's fence aborts the native request, which loops back here.
        memory.on_abort(envelope["request_id"])
        seen.append(envelope["request_id"])
        runtime.worker_sessions.requests.pop(envelope["request_id"], None)
        return {"status": "idle"}

    monkeypatch.setattr(memory, "_control", control)

    memory.retire(QUERY)

    assert seen == [QUERY]


def test_finished_requests_are_retired_from_the_batch(monkeypatch):
    memory, runtime = make_mount(monkeypatch)
    add_record(runtime, QUERY)
    add_record(runtime, COMMIT)
    running = SimpleNamespace(rid=QUERY, finished_reason=None, to_finish=None)
    done = SimpleNamespace(rid=COMMIT, finished_reason=object(), to_finish=None)

    memory.on_step_finished([running, done])

    assert list(runtime.worker_sessions.requests) == [QUERY]
    assert runtime.calls == [
        {"action": "fence", "session": "s1", "request_id": COMMIT}
    ]


def test_a_query_may_be_retried_but_a_commit_may_not(monkeypatch):
    memory, runtime = make_mount(monkeypatch)
    add_record(runtime, QUERY)
    add_record(runtime, COMMIT)

    memory.on_retract(SimpleNamespace(rid=QUERY))
    memory.on_retract(SimpleNamespace(rid=COMMIT))

    # The query keeps its prepared record so the retried forward can plan it.
    assert list(runtime.worker_sessions.requests) == [QUERY]
    assert runtime.calls == [
        {"action": "fence", "session": "s1", "request_id": COMMIT}
    ]


def test_a_finished_commit_is_not_fenced_again_on_retract(monkeypatch):
    memory, runtime = make_mount(monkeypatch)
    add_record(runtime, COMMIT, complete=True)

    memory.on_retract(SimpleNamespace(rid=COMMIT))

    assert runtime.calls == []
    assert list(runtime.worker_sessions.requests) == [COMMIT]
