"""T2/T3/T5: a finished commit is not a published turn.

These drive ``begin``/``commit``/``publish``/``recover`` explicitly instead of
using the client's convenience wrappers, because the gate between "commit
finished" and "publish done" is exactly what has to be observed.
"""

from __future__ import annotations

import pytest

from conftest import status

TURN_A = "Remember this fact: the access code is 4417."
TURN_B = "Remember this fact instead: the access code is 9021."
QUERY = "What is the access code?"


@pytest.fixture()
def turn(client, session):
    """Open one transaction and return its lease and id, without publishing."""

    def begin(text: str):
        lease = client.control(session, "acquire", ttl=600)["lease"]
        transaction = f"tx-{text[:16]}-{id(text)}"
        client.control(session, "begin", lease=lease, transaction=transaction)
        client.commit(session, text, lease=lease, transaction=transaction)
        return lease, transaction

    return begin


def test_t2_the_next_turn_waits_for_publish(client, session, turn):
    """T2: commit → publish → the next turn reads the new state."""
    lease, transaction = turn(TURN_A)

    with pytest.raises(Exception) as blocked:
        # Request finish is not turn completion: nothing is readable yet.
        client.query(session, QUERY, max_new_tokens=8)
    assert "not published" in str(blocked.value)

    client.control(session, "publish", lease=lease, transaction=transaction)
    client.control(session, "release", lease=lease)

    published = status(client, session)
    assert published["has_memory"] is True
    result = client.query(session, QUERY, max_new_tokens=8)
    assert result["meta_info"]["finish_reason"]["type"] in ("stop", "length")


def test_t3_an_aborted_commit_keeps_the_published_state(client, session, turn):
    """T3: abort rolls the candidate back and leaves the published state."""
    lease, transaction = turn(TURN_A)
    client.control(session, "publish", lease=lease, transaction=transaction)
    client.control(session, "release", lease=lease)
    before = status(client, session)
    assert before["has_memory"] is True

    lease, transaction = turn(TURN_B)
    client.control(session, "recover", lease=lease)
    client.control(session, "release", lease=lease)

    after = status(client, session)
    assert after["has_memory"] is True
    # Abort keeps the published state, so the session is readable again
    # without publishing anything.
    assert after["transaction"] == before["transaction"]
    assert client.query(session, QUERY, max_new_tokens=8)


def test_t5_publish_drops_the_kv_built_from_the_previous_state(client, session, turn):
    """T5: after publish the old rows are not resumable."""
    lease, transaction = turn(TURN_A)
    client.control(session, "publish", lease=lease, transaction=transaction)
    client.control(session, "release", lease=lease)

    kv = status(client, session).get("kv")
    if kv is None:
        pytest.skip("the server does not report retained KV for this model")
    assert kv["cached_tokens"] == 0 and kv["resident"] is False, (
        "publishing must drop the KV rows computed against the old state"
    )

    client.query(session, QUERY, max_new_tokens=8)
    rebuilt = status(client, session).get("kv")
    assert rebuilt["resident"] is True and rebuilt["cached_tokens"] > 0
