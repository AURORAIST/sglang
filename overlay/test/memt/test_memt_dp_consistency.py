"""T8: every data-parallel rank publishes the same turn.

Requires a multi-GPU host (``MEMT_ACCEPTANCE_DP=1``); each rank owns its own
memory pool and its own copy of the gate, so a rank that publishes late would
serve a turn from the previous state.
"""

from __future__ import annotations

import pytest

from conftest import audit_ranks, begin, close_session, open_session, status

TURN = "Remember this fact: the access code is 4417."
QUERY = "What is the access code?"


def question(codec):
    return list(codec.prompt([{"role": "user", "content": QUERY}]))


def test_t8_publish_is_visible_on_every_rank(dp_client, codec, dp_server):
    session = open_session(dp_client)
    try:
        lease, transaction = begin(dp_client, session, codec.turn(TURN, "Noted."))
        dp_client.control(session, "publish", lease=lease, transaction=transaction)
        dp_client.control(session, "release", lease=lease)

        published = status(dp_client, session)
        assert published["has_memory"] is True

        ranks = audit_ranks(dp_server)
        owners = [rank for rank in ranks if session in rank["sessions"]["attached"]]
        assert len(owners) == 1, "memory state must live on exactly one rank"
        expected = owners[0]["sessions"]["published"][session]
        assert expected >= 1
        # The publish echo must converge every rank on the owner's version: a
        # rank behind by any amount still holds rows built before the publish,
        # and the client would already have been told the publish succeeded.
        for rank in ranks:
            applied = rank["sessions"]["published"].get(session, 0)
            assert applied == expected, (
                f"rank {rank['rank']} applied version {applied}, expected {expected}"
            )

        # The HTTP layer may route each request to a different rank; every one
        # of them must answer from the published state.
        for _ in range(6):
            result = dp_client.query(session, question(codec), max_new_tokens=8)
            assert result["meta_info"]["finish_reason"]["type"] in ("stop", "length")
            assert status(dp_client, session)["has_memory"] is True
    finally:
        close_session(dp_client, session)


def test_t8_no_rank_keeps_an_unpublished_commit(dp_client, codec):
    """A commit that was not published keeps every rank unreadable."""
    session = open_session(dp_client)
    try:
        lease, _ = begin(dp_client, session, codec.turn(TURN, "Noted."))

        blocked = 0
        for _ in range(4):
            with pytest.raises(Exception) as error:
                dp_client.query(session, question(codec), lease=lease, max_new_tokens=4)
            if "not published" in str(error.value):
                blocked += 1
        assert blocked == 4, "some rank admitted a turn before publish"

        dp_client.control(session, "recover", lease=lease)
        dp_client.control(session, "release", lease=lease)
    finally:
        close_session(dp_client, session)
