from unittest.mock import MagicMock

import pytest

from sglang.srt.managers.io_struct import CloseSessionReqInput, OpenSessionReqInput
from sglang.srt.session.session_controller import SessionController


class _Observer:
    def __init__(self):
        self.events = []

    def on_session_open(self, session, context):
        self.events.append(("open", session.session_id, context))

    def on_session_close(self, session, context):
        self.events.append(("close", session.session_id, context))


def _controller():
    return SessionController(tree_cache=MagicMock())


def _open(session_id="memt-session", **kwargs):
    return OpenSessionReqInput(
        session_id=session_id,
        capacity_of_str_len=0,
        streaming=kwargs.pop("streaming", False),
        timeout=None,
    )


def test_unmanaged_native_sessions_do_not_notify_observers():
    controller = _controller()
    observer = _Observer()
    controller.register_lifecycle_observer(observer)

    result = controller.open(_open())

    assert result.success
    assert observer.events == []


def test_managed_session_notifies_open_and_close_once():
    controller = _controller()
    observer = _Observer()
    controller.register_lifecycle_observer(observer)
    context = {"owner": "memt", "memory_read": True}

    result = controller.open(_open(), lifecycle_context=context)
    session = controller.get(result.session_id)
    controller.close(CloseSessionReqInput(session_id=result.session_id))
    controller.close(CloseSessionReqInput(session_id=result.session_id))

    assert result.success
    assert observer.events == [
        ("open", "memt-session", context),
        ("close", "memt-session", context),
    ]
    assert controller.get("memt-session") is None
    assert session.lifecycle_closed


def test_deferred_close_notifies_only_after_last_reader_retires():
    controller = _controller()
    observer = _Observer()
    controller.register_lifecycle_observer(observer)
    context = {"owner": "memt"}

    controller.open(_open(), lifecycle_context=context)
    session = controller.get("memt-session")
    session._inflight = True

    controller.close(CloseSessionReqInput(session_id="memt-session"))
    assert observer.events == [("open", "memt-session", context)]
    assert controller.get("memt-session") is session
    assert session.close_on_finish

    session._inflight = False
    controller.maybe_reap(now=2.0)

    assert observer.events == [
        ("open", "memt-session", context),
        ("close", "memt-session", context),
    ]
    assert controller.get("memt-session") is None


def test_failed_open_observer_rolls_back_and_removes_native_session():
    controller = _controller()
    events = []

    class FailingObserver:
        def on_session_open(self, session, context):
            events.append("open")
            raise RuntimeError("memory allocation failed")

        def on_session_open_rollback(self, session, context):
            events.append("rollback")

    controller.register_lifecycle_observer(FailingObserver())

    with pytest.raises(RuntimeError, match="memory allocation failed"):
        controller.open(_open(), lifecycle_context={"owner": "memt"})

    assert events == ["open", "rollback"]
    assert controller.get("memt-session") is None
