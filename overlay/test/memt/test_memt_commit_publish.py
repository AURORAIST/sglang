"""T2/T3/T5: a finished commit is not a published turn.

These drive ``begin``/``commit``/``publish``/``recover`` explicitly instead of
using a convenience wrapper, because the gate between "commit finished" and
"publish done" is exactly what has to be observed.
"""

from __future__ import annotations

from conftest import begin, publish_turn, status

TURN_A = "Remember this fact: the access code is 4417."
TURN_B = "Remember this fact instead: the access code is 9021."
QUERY = "What is the access code?"


def question(codec, text=QUERY):
    return list(codec.prompt([{"role": "user", "content": text}]))


def finished(result) -> None:
    assert result["meta_info"]["finish_reason"]["type"] in ("stop", "length")


def test_t2_the_payload_runs_once_at_publish(client, codec, session):
    """T2: segments buffer, and the published version moves exactly once."""
    publish_turn(client, codec, session, TURN_A, "Noted.")
    before = status(client, session)

    lease, transaction = begin(client, session, codec.turn(TURN_B, "Noted."))
    mid = status(client, session, lease=lease)
    assert mid["status"] == "open"
    # A buffered segment is not a commit: the readable state is still the old one.
    assert mid["published_version"] == before["published_version"]

    client.control(session, "publish", lease=lease, transaction=transaction)
    client.control(session, "release", lease=lease)

    published = status(client, session)
    assert published["status"] == "published"
    assert published["published_version"] == before["published_version"] + 1
    finished(client.query(session, question(codec), max_new_tokens=8))
    print(
        "T2 evidence:",
        {
            "before": before["published_version"],
            "buffered": mid["published_version"],
            "published": published["published_version"],
            "status": published["status"],
        },
    )


def test_t2b_a_read_while_segments_are_buffered_serves_the_published_state(
    client, codec, session
):
    """T2b: a segmented turn in flight does not block reads of the session."""
    publish_turn(client, codec, session, TURN_A, "Noted.")
    before = status(client, session)

    lease, transaction = begin(client, session, codec.turn(TURN_B, "Noted."))
    client.commit(
        session,
        codec.turn("Also remember: the door code is 1188.", "Noted."),
        lease=lease,
        transaction=transaction,
    )

    # Two segments in, the session is still readable and still on the old version.
    finished(client.query(session, question(codec), lease=lease, max_new_tokens=8))
    mid = status(client, session, lease=lease)
    assert mid["published_version"] == before["published_version"]

    client.control(session, "recover", lease=lease)
    client.control(session, "release", lease=lease)
    recovered = status(client, session)
    assert recovered["status"] == "aborted"
    assert recovered["published_version"] == before["published_version"]
    print(
        "T2b evidence:",
        {
            "segments": 2,
            "before": before["published_version"],
            "buffered": mid["published_version"],
            "recovered_status": recovered["status"],
        },
    )


def test_t3_an_aborted_commit_keeps_the_published_state(client, codec, kv_session):
    """T3: abort rolls the candidate back and leaves the published state."""
    publish_turn(client, codec, kv_session, TURN_A, "Noted.")
    before = status(client, kv_session)
    assert before["status"] == "published"
    assert before["has_memory"] is True

    lease, transaction = begin(client, kv_session, codec.turn(TURN_B, "Noted."))
    assert status(client, kv_session, lease=lease)["status"] == "open"
    client.control(kv_session, "recover", lease=lease)
    client.control(kv_session, "release", lease=lease)

    after = status(client, kv_session)
    assert after["status"] == "aborted"
    # Abort keeps the published state, so the session is readable again
    # without publishing anything.
    assert after["has_memory"] is True
    # The receipt names the aborted transaction; the published version is what
    # proves that its candidate never replaced the published state.
    assert after["transaction"] == transaction
    assert after["published_version"] == before["published_version"]
    # The buffered segment never ran, so it left no KV behind either.
    assert after["kv"]["cached_tokens"] == 0
    finished(client.query(kv_session, question(codec), max_new_tokens=8))
    print(
        "T3 evidence:",
        {
            "before_version": before["published_version"],
            "after_version": after["published_version"],
            "status": after["status"],
            "cached_tokens": after["kv"]["cached_tokens"],
            "transaction_preserved_as_receipt": after["transaction"] == transaction,
        },
    )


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
    print(
        "T5 evidence:",
        {
            "before_publish": first["memt_kv"],
            "dropped": dropped,
            "rebuilt": rebuilt,
        },
    )
