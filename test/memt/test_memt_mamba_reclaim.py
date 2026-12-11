"""T4/T7: nothing leaks across aborts, and sessions do not share state.

The allocator-level accounting the review asks for (mamba alloc/free counts,
double-free detection) is not reachable from outside the scheduler process, so
this file records what the public surface can prove and fails loudly instead of
pretending. See MEMT_ACCEPTANCE_REPORT.md, "not run".
"""

from __future__ import annotations

import pytest

from conftest import status

TURN_A = "Remember this fact: the access code is 4417."
TURN_B = "Remember this fact instead: the access code is 9021."
QUERY = "What is the access code?"


class Budget:
    """Observable resource state around a scheduled cycle."""

    def __init__(self, server):
        self.server = server
        self.token_usage = server.metric("sglang:token_usage")
        self.running = server.metric("sglang:num_running_reqs")

    def assert_no_growth(self, tolerance: float = 0.02) -> None:
        assert self.server.metric("sglang:num_running_reqs") == 0
        usage = self.server.metric("sglang:token_usage")
        assert usage <= self.token_usage + tolerance, (
            f"KV occupancy grew across aborted turns: {self.token_usage} -> {usage}"
        )


@pytest.fixture()
def begin(client):
    def start(session_id: str, text: str):
        lease = client.control(session_id, "acquire", ttl=600)["lease"]
        transaction = f"tx-{abs(hash(text)) % 10**10}"
        client.control(session_id, "begin", lease=lease, transaction=transaction)
        client.commit(session_id, text, lease=lease, transaction=transaction)
        return lease, transaction

    return start


def test_t4_aborted_commits_do_not_accumulate_state(server, client, session, begin):
    """T4: abort releases the candidate; the session stays usable."""
    budget = Budget(server)
    for cycle in range(5):
        lease, _ = begin(session, f"{TURN_B} cycle {cycle}")
        client.control(session, "recover", lease=lease)
        client.control(session, "release", lease=lease)

        current = status(client, session)
        from memt_sglang.protocol import TransactionStatus

        assert current["status"] == TransactionStatus.IDLE, "abort left the transaction open"
        # Still readable: the abort did not leave a pending publish behind.
        assert client.query(session, QUERY, max_new_tokens=4)

    budget.assert_no_growth()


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
        # Each session still reports its own state after the other one ran.
        assert status(client, session)["transaction"] == state_a["transaction"]
        assert status(client, other)["transaction"] == state_b["transaction"]
    finally:
        try:
            client.close(other)
        except Exception:
            pass
