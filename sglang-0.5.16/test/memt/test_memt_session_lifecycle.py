"""T1/T6: a session survives turns, and its resources die with the session.

Black box: only what the protocol reports. Nothing here is a mock.
"""

from __future__ import annotations

import json
import time
import urllib.request

import pytest

from conftest import audit, status

QUERY = "Answer with one word: what is the capital of France?"
TURN = "Remember this fact: the access code is 4417."


def _post(base_url: str, path: str, payload: dict) -> dict:
    request = urllib.request.Request(
        base_url + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=60) as reply:
        return json.load(reply)


def test_t1_query_turns_inherit_kv_and_memory(client, session):
    """T1: consecutive queries keep KV and published memory."""
    first = client.query(session, TURN, max_new_tokens=16)
    assert first["meta_info"]["finish_reason"]["type"] in ("stop", "length")

    assert status(client, session)["has_memory"] is True

    second = client.query(session, QUERY, max_new_tokens=16)
    assert second["meta_info"]["finish_reason"]["type"] in ("stop", "length")

    kv = status(client, session).get("kv")
    if kv is not None:
        # Retained KV is what lets a turn extend the acknowledged prefix
        # instead of recomputing from scratch.
        assert kv["resident"] is True
        assert kv["cached_tokens"] > 0


def test_t6_close_and_ttl_release_everything(server, client, session):
    """T6: an explicit close and a native TTL reap both release the session."""
    before = audit(server)
    client.query(session, TURN, max_new_tokens=16)
    client.close(session)

    after = audit(server)
    assert session not in after["sessions"]["attached"], "memory state survived the close"
    if before.get("mamba") and after.get("mamba"):
        # Every slot the closed session held went back to the allocator.
        assert after["mamba"]["available"] >= before["mamba"]["available"]
        assert after["mamba"]["in_use"] == (
            after["mamba"]["session_slots"] + after["mamba"]["req_slots"]
        )

    with pytest.raises(Exception):
        # Gone, not idle: MemT no longer knows the session.
        status(client, session)

    # A native session opened with a short timeout must be reaped, and the
    # memory attached to it must be released with it.
    reaped = f"ttl-{time.time_ns()}"
    opened = _post(
        server.base_url,
        "/open_session",
        {"session_id": reaped, "capacity_of_str_len": 0, "timeout": 3},
    )
    assert opened["success"] is True

    deadline = time.time() + 60
    while time.time() < deadline:
        try:
            status(client, reaped)
        except Exception:
            break
        time.sleep(2)
    else:
        pytest.fail("the reaped session still has memory state")

    reaped_audit = audit(server)
    assert reaped not in reaped_audit["sessions"]["attached"]
    assert reaped not in reaped_audit["sessions"]["published"]
    if reaped_audit.get("mamba"):
        assert reaped_audit["mamba"]["in_use"] == (
            reaped_audit["mamba"]["session_slots"] + reaped_audit["mamba"]["req_slots"]
        )

    with pytest.raises(Exception):
        # The native session is gone too, so it cannot be resumed.
        _post(
            server.base_url,
            "/generate",
            {
                "input_ids": [1, 2, 3],
                "session_params": {"id": reaped},
                "sampling_params": {"max_new_tokens": 1},
            },
        )
