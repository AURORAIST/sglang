"""T8: every data-parallel rank publishes the same turn.

Requires a multi-GPU host (``MEMT_ACCEPTANCE_DP=1``); each rank owns its own
memory pool and its own copy of the gate, so a rank that publishes late would
serve a turn from the previous state.
"""

from __future__ import annotations

from conftest import (
    audit_ranks,
    begin,
    close_session,
    open_session,
    publish_turn,
    status,
)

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
        print(
            "T8 publish evidence:",
            {
                "status": published,
                "ranks": [
                    {
                        "rank": rank["rank"],
                        "attached": rank["sessions"]["attached"],
                        "published": rank["sessions"]["published"],
                    }
                    for rank in ranks
                ],
            },
        )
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


def test_t8_unpublished_segments_read_the_old_version_on_every_rank(
    dp_client, codec, dp_server
):
    """Buffered segments never change the version read on any DP rank."""
    session = open_session(dp_client)
    try:
        publish_turn(dp_client, codec, session, TURN, "Noted.")
        before = status(dp_client, session)
        lease, _ = begin(
            dp_client,
            session,
            codec.turn("Remember instead: the access code is 9021.", "Noted."),
        )

        for _ in range(4):
            result = dp_client.query(
                session, question(codec), lease=lease, max_new_tokens=4
            )
            assert result["meta_info"]["finish_reason"]["type"] in ("stop", "length")
            current = status(dp_client, session, lease=lease)
            assert current["has_memory"] is True
            assert current["published_version"] == before["published_version"]

        ranks = audit_ranks(dp_server)
        for rank in ranks:
            applied = rank["sessions"]["published"].get(session, 0)
            assert applied == before["published_version"]
        print(
            "T8 buffered-read evidence:",
            {
                "successful_reads": 4,
                "version": before["published_version"],
                "rank_versions": [
                    rank["sessions"]["published"].get(session, 0) for rank in ranks
                ],
            },
        )

        dp_client.control(session, "recover", lease=lease)
        dp_client.control(session, "release", lease=lease)
    finally:
        close_session(dp_client, session)
