"""T4/T7: nothing leaks across aborts, and sessions do not share state.

Resource state comes from ``/memt/audit``: the allocator's own view (total,
available, in use) plus who holds the slots (session slots vs requests). A
leak shows up as ``in_use > session_slots + req_slots`` or as free capacity that
never comes back after the owner is gone.
"""

from __future__ import annotations

import pytest

from conftest import audit, status

TURN_A = "Remember this fact: the access code is 4417."
TURN_B = "Remember this fact instead: the access code is 9021."
QUERY = "What is the access code?"


@pytest.fixture()
def begin(client):
    def start(session_id: str, text: str):
        lease = client.control(session_id, "acquire", ttl=600)["lease"]
        transaction = f"tx-{abs(hash(text)) % 10**10}"
        client.control(session_id, "begin", lease=lease, transaction=transaction)
        client.commit(session_id, text, lease=lease, transaction=transaction)
        return lease, transaction

    return start


def assert_conserved(state: dict) -> None:
    mamba = state.get("mamba")
    if mamba is None:
        pytest.skip("this model has no mamba pools")
    assert mamba["in_use"] == mamba["session_slots"] + mamba["req_slots"], (
        "mamba slots are held by nobody: "
        f"in_use={mamba['in_use']} session={mamba['session_slots']} "
        f"req={mamba['req_slots']}"
    )


def test_t4_aborted_commits_do_not_accumulate_state(server, client, session, begin):
    """T4: abort returns the candidate's slots, cycle after cycle."""
    before = audit(server)
    assert_conserved(before)

    for cycle in range(5):
        snapshot = audit(server)["mamba"]
        lease, _ = begin(session, f"{TURN_B} cycle {cycle}")
        client.control(session, "recover", lease=lease)
        client.control(session, "release", lease=lease)

        from sglang.srt.memory.protocol import TransactionStatus

        current = status(client, session)
        assert current["status"] == TransactionStatus.IDLE, "abort left the transaction open"
        assert client.query(session, QUERY, max_new_tokens=4)

        state = audit(server)
        assert_conserved(state)
        # Conservation alone would also hold if a stale slot stayed parked in
        # the session, so the counts themselves must come back unchanged.
        assert state["mamba"]["session_slots"] == snapshot["session_slots"], (
            f"cycle {cycle} leaked a session slot"
        )
        assert state["mamba"]["req_slots"] == 0
        assert state["mamba"]["in_use"] == state["mamba"]["session_slots"]
        assert session not in state["sessions"]["pending_commit"]
        assert session not in state["sessions"]["publishing"]


def test_t7_two_sessions_never_share_state(client, session, begin):
    """T7: interleaved sessions keep their own KV, transaction and memory."""
    other = client.create_session()
    try:
        lease_a, tx_a = begin(session, TURN_A)
        client.control(session, "publish", lease=lease_a, transaction=tx_a)
        client.control(session, "release", lease=lease_a)

        lease_b, tx_b = begin(other, TURN_B)
        client.control(other, "publish", lease=lease_b, transaction=tx_b)
        client.control(other, "release", lease=lease_b)

        state_a, state_b = status(client, session), status(client, other)
        assert state_a["transaction"] != state_b["transaction"]
        assert state_a["has_memory"] and state_b["has_memory"]
        if state_a.get("kv") and state_b.get("kv"):
            assert state_a["kv"]["req_pool_idx"] != state_b["kv"]["req_pool_idx"], (
                "two sessions must not share a request pool row"
            )

        assert client.query(session, QUERY, max_new_tokens=8)
        assert client.query(other, QUERY, max_new_tokens=8)
        assert status(client, session)["transaction"] == state_a["transaction"]
        assert status(client, other)["transaction"] == state_b["transaction"]
    finally:
        try:
            client.close(other)
        except Exception:
            pass
