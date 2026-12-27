"""T4/T7: nothing leaks across aborts, and sessions do not share state.

Resource state comes from ``/memt/audit``: the allocator's own view (total,
available, in use) plus who holds the slots (session slots vs requests). A leak
shows up as ``in_use > session_slots + req_slots`` or as free capacity that never
comes back after the owner is gone.
"""

from __future__ import annotations

import time

from conftest import audit, begin, close_session, open_session, publish_turn, status

TURN_A = "Remember this fact: the access code is 4417."
TURN_B = "Remember this fact instead: the access code is 9021."
QUERY = "What is the access code?"


def usage(state: dict) -> dict:
    """The counters an aborted commit must return to their previous values."""
    return {
        "kv_in_use": state["kv"]["in_use"],
        "gpu_slots": state["memt_slots"]["gpu_used"],
        "mamba_available": state.get("mamba", {}).get("available"),
        "mamba_session_slots": state.get("mamba", {}).get("session_slots"),
        "mamba_req_slots": state.get("mamba", {}).get("req_slots"),
    }


def assert_conserved(state: dict) -> None:
    mamba = state.get("mamba")
    if mamba is not None:
        assert mamba["in_use"] == mamba["session_slots"] + mamba["req_slots"], (
            "mamba slots are held by nobody: "
            f"in_use={mamba['in_use']} session={mamba['session_slots']} "
            f"req={mamba['req_slots']}"
        )
    assert state["memt_slots"]["active_leases"] == 0, "a lease outlived its client"


def wait_for(server, expected: dict, timeout: float = 30.0) -> dict:
    """Reclamation may trail the abort by a scheduler step; poll, don't sleep."""
    deadline = time.time() + timeout
    while True:
        state = audit(server)
        if usage(state) == expected:
            return state
        if time.time() >= deadline:
            return state
        time.sleep(0.5)


def abort_cycle(client, codec, session, label: str) -> None:
    lease, _ = begin(client, session, codec.turn(f"{TURN_B} {label}", "Noted."))
    client.control(session, "recover", lease=lease)
    client.control(session, "release", lease=lease)


def test_t4_aborted_commits_do_not_accumulate_state(
    server, client, codec, session
):
    """T4: abort returns the candidate's slots, cycle after cycle."""
    # Slots are allocated lazily, so the first write is what settles the
    # steady state this test then requires every later cycle to reproduce.
    abort_cycle(client, codec, session, "warm-up")
    assert_conserved(audit(server))
    baseline = usage(audit(server))

    for cycle in range(5):
        abort_cycle(client, codec, session, f"cycle {cycle}")

        assert status(client, session)["status"] == "aborted"

        state = wait_for(server, baseline)
        assert_conserved(state)
        # Conservation alone would also hold if a stale slot stayed parked in
        # the session, so the counters themselves must come back unchanged.
        assert usage(state) == baseline, f"cycle {cycle} leaked a slot"
        assert session not in state["sessions"]["pending_commit"]
        assert session not in state["sessions"]["publishing"]
        assert client.query(
            session,
            list(codec.prompt([{"role": "user", "content": QUERY}])),
            max_new_tokens=4,
        )
        state = wait_for(server, baseline)
        assert_conserved(state)
        assert usage(state) == baseline, f"cycle {cycle} query leaked a slot"
        print(f"T4 cycle {cycle} evidence:", usage(state))


def test_t7_two_sessions_never_share_state(client, codec, kv_session):
    """T7: interleaved sessions keep their own KV, transaction and memory."""
    other = open_session(client, retain_kv=True)
    question = list(codec.prompt([{"role": "user", "content": QUERY}]))
    try:
        transaction_a = publish_turn(client, codec, kv_session, TURN_A, "Noted.")
        transaction_b = publish_turn(client, codec, other, TURN_B, "Noted.")
        assert transaction_a != transaction_b

        state_a, state_b = status(client, kv_session), status(client, other)
        assert state_a["transaction"] == transaction_a
        assert state_b["transaction"] == transaction_b
        assert state_a["has_memory"] and state_b["has_memory"]

        row_a = client.query(kv_session, question, max_new_tokens=8)["memt_kv"]
        row_b = client.query(other, question, max_new_tokens=8)["memt_kv"]
        assert row_a["resident"] is True and row_b["resident"] is True
        assert row_a["req_pool_idx"] != row_b["req_pool_idx"], (
            "two sessions must not share a request pool row"
        )

        final_a, final_b = status(client, kv_session), status(client, other)
        assert final_a["transaction"] == transaction_a
        assert final_b["transaction"] == transaction_b
        print(
            "T7 evidence:",
            {
                "distinct_transactions": transaction_a != transaction_b,
                "session_a": {"kv": row_a, "version": final_a["published_version"]},
                "session_b": {"kv": row_b, "version": final_b["published_version"]},
            },
        )
    finally:
        close_session(client, other)
