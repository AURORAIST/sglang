import pytest
from test_transaction_version import _sessions, SessionError


def test_promotion_does_not_return_old_slot():
    s = _sessions()
    assert s.lifecycle_trace is None
    trace = s.configure_lifecycle_trace(run_id="cpu")
    s.create("a")
    s.begin("a", "tx1", base_version=0)
    with pytest.raises(SessionError):
        s.publish("a", "tx1", current_version=1)
    assert trace.drain() == []
    s.publish("a", "tx1", current_version=0)
    promoted, = trace.drain()
    assert promoted["kind"] == "promote"
    s.release_deferred("a")
    s.release_deferred("a")
    released, = trace.drain()
    assert released["kind"] == "return_slot"
    assert released["generation"] == promoted["old_generation"]
    assert released["slot"] == promoted["old_slot"]


def test_handoff_keeps_only_length_and_abort_is_separate():
    s = _sessions()
    trace = s.configure_lifecycle_trace(run_id="cpu")
    s.create("a")
    s.begin("a", "tx1")
    s.transactions["a"].payload.extend([11, 22])
    assert s.take_payload("a", "tx1") == [11, 22]
    s.abort("a", "tx1")
    handoff, abort = trace.drain()
    assert handoff["tokens"] == 2 and "payload" not in handoff
    assert abort["kind"] == "abort_return"


def test_rewind_starts_new_write_interval():
    s = _sessions()
    trace = s.configure_lifecycle_trace(run_id="cpu")
    s.create("a")
    s.begin("a", "tx1")
    rid = "memt|a|commit:4|n1"
    s.prepare(rid, "tx1")
    s.advance(rid, 1)
    s.rewind(rid)
    s.advance(rid, 4)
    rows = trace.drain()
    assert [r["kind"] for r in rows] == ["write", "rewind", "write"]
    assert rows[-1]["start"] == 0 and rows[-1]["end"] == 4
