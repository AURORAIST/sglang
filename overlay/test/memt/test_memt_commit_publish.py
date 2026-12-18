"""T2/T3/T5: a finished commit is not a published turn.

These drive ``begin``/``commit``/``publish``/``recover`` explicitly instead of
using a convenience wrapper, because the gate between "commit finished" and
"publish done" is exactly what has to be observed.
"""

from __future__ import annotations

import pytest

from conftest import begin, publish_turn, status

TURN_A = "Remember this fact: the access code is 4417."
TURN_B = "Remember this fact instead: the access code is 9021."
QUERY = "What is the access code?"


def question(codec, text=QUERY):
    return list(codec.prompt([{"role": "user", "content": text}]))


def finished(result) -> None:
    assert result["meta_info"]["finish_reason"]["type"] in ("stop", "length")


def test_t2_the_next_turn_waits_for_publish(client, codec, session):
    """T2: commit → publish → only then does the next turn read the new state."""
    lease, transaction = begin(client, session, codec.turn(TURN_A, "Noted."))

    pending = status(client, session, lease=lease)
    assert pending["status"] == "open"
    assert pending["has_memory"] is False

    with pytest.raises(Exception) as blocked:
        # Request finish is not turn completion: nothing is readable yet.
        client.query(session, question(codec), lease=lease, max_new_tokens=8)
    assert "not published" in str(blocked.value)

    client.control(session, "publish", lease=lease, transaction=transaction)
    client.control(session, "release", lease=lease)

    published = status(client, session)
    assert published["status"] == "published"
    assert published["has_memory"] is True
    finished(client.query(session, question(codec), max_new_tokens=8))


def test_t3_an_aborted_commit_keeps_the_published_state(client, codec, session):
    """T3: abort rolls the candidate back and leaves the published state."""
    publish_turn(client, codec, session, TURN_A, "Noted.")
    before = status(client, session)
    assert before["status"] == "published"
    assert before["has_memory"] is True

    lease, _ = begin(client, session, codec.turn(TURN_B, "Noted."))
    assert status(client, session, lease=lease)["status"] == "open"
    client.control(session, "recover", lease=lease)
    client.control(session, "release", lease=lease)

    after = status(client, session)
    assert after["status"] == "aborted"
    # Abort keeps the published state, so the session is readable again
    # without publishing anything.
    assert after["has_memory"] is True
    assert after["published_version"] == before["published_version"]
    finished(client.query(session, question(codec), max_new_tokens=8))


def test_t5_publish_drops_the_kv_built_from_the_previous_state(
    client, codec, kv_session
):
    """T5: after publish the old KV rows are not resumable."""
    publish_turn(client, codec, kv_session, TURN_A, "Noted.")

    first = client.query(kv_session, question(codec), max_new_tokens=8)
    assert first["memt_kv"]["resident"] is True
    assert first["memt_kv"]["cached_tokens"] > 0

    publish_turn(client, codec, kv_session, TURN_B, "Noted.")
    dropped = status(client, kv_session)["kv"]
    assert dropped["resident"] is False and dropped["cached_tokens"] == 0, (
        "publishing must drop the KV rows computed against the old state"
    )

    rebuilt = client.query(kv_session, question(codec), max_new_tokens=8)["memt_kv"]
    assert rebuilt["resident"] is True and rebuilt["cached_tokens"] > 0
