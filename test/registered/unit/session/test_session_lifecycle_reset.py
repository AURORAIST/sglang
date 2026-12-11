from unittest.mock import MagicMock

import pytest

from sglang.srt.managers.io_struct import OpenSessionReqInput
from sglang.srt.session.session_controller import SessionController


def _controller():
    return SessionController(tree_cache=MagicMock())


def _open(session_id="session-a", streaming=False):
    return OpenSessionReqInput(
        session_id=session_id,
        capacity_of_str_len=0,
        streaming=streaming,
        timeout=None,
    )


def test_reset_state_preserves_native_session_identity_and_lifecycle_context():
    controller = _controller()
    events = []

    class Observer:
        def on_session_open(self, session, context):
            events.append(("open", session, context))

        def on_session_close(self, session, context):
            events.append(("close", session, context))

    controller.register_lifecycle_observer(Observer())
    context = {"owner": "memt"}
    assert controller.open(_open(streaming=True), lifecycle_context=context).success
    session = controller.get("session-a")

    # Populate fields that a reset must retire, without creating a live reader.
    session._turn_outputs["old-turn"] = (0, 1)
    session.committed_origin_len = 4
    session.committed_unpadded_len = 4
    session.committed_fill_len = 4

    controller.reset_state("session-a")

    assert controller.get("session-a") is session
    assert session.lifecycle_context is context
    assert not session.lifecycle_closed
    assert session.turns == {}
    assert session._turn_outputs == {}
    assert session.committed_origin_len is None
    assert session.committed_unpadded_len is None
    assert session.committed_fill_len is None
    assert events == [("open", session, context)]
    controller.tree_cache.release_radix_session.assert_called_once_with("session-a")
    controller.tree_cache.release_session.assert_called_once_with("session-a")


def test_reset_state_rejects_active_streaming_request():
    controller = _controller()
    controller.open(_open(streaming=True))
    session = controller.get("session-a")
    session._inflight = True

    with pytest.raises(RuntimeError, match="requests still read it"):
        controller.reset_state("session-a")

    assert controller.get("session-a") is session
    assert session._inflight
    controller.tree_cache.release_session.assert_not_called()
