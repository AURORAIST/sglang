"""T1/T6: a session keeps its turns readable, and dies with its resources.

Black box: only what the protocol reports. Nothing here is a mock.
"""

from __future__ import annotations

import json
import time
import urllib.request

import pytest

from conftest import audit, close_session, open_session, publish_turn, status

TURN = "Remember this fact: the access code is 4417."
QUERY = "What is the access code?"
FOLLOW_UP = "Say the code again."


def _post(base_url: str, path: str, payload: dict) -> dict:
    request = urllib.request.Request(
        base_url + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=60) as reply:
        return json.load(reply)


def test_t1_query_turns_inherit_kv_and_memory(client, codec, kv_session):
    """T1: consecutive queries extend the published prefix instead of rebuilding."""
    publish_turn(client, codec, kv_session, TURN, "Noted.")
    assert status(client, kv_session)["has_memory"] is True

    first_question = list(codec.prompt([{"role": "user", "content": QUERY}]))
    first = client.query(kv_session, first_question, max_new_tokens=8)
    assert first["memt_kv"]["resident"] is True
    assert first["memt_kv"]["cached_tokens"] > 0

    continuation = (
        first_question
        + list(first["output_ids"])
        + list(codec.prompt([{"role": "user", "content": FOLLOW_UP}]))
    )
    second = client.query(kv_session, continuation, max_new_tokens=8)
    # The second turn reuses the acknowledged prefix: its KV is what the first
    # turn left behind, not a recomputation from scratch.
    assert second["memt_kv"]["resident"] is True
    assert second["memt_kv"]["cached_tokens"] > first["memt_kv"]["cached_tokens"]
    final = status(client, kv_session)
    assert final["has_memory"] is True
    print(
        "T1 evidence:",
        {
            "first_kv": first["memt_kv"],
            "second_kv": second["memt_kv"],
            "published_version": final["published_version"],
        },
    )


def test_t6_close_and_ttl_release_everything(server, client, codec):
    """T6: an explicit close and a native TTL reap both release the session."""
    baseline = audit(server)
    session_id = open_session(client, retain_kv=True)
    publish_turn(client, codec, session_id, TURN, "Noted.")
    client.query(
        session_id,
        list(codec.prompt([{"role": "user", "content": QUERY}])),
        max_new_tokens=8,
    )
    held = audit(server)
    assert session_id in held["sessions"]["attached"]
    assert session_id in held["sessions"]["published"]

    close_session(client, session_id)
    released = audit(server)
    assert session_id not in released["sessions"]["attached"], (
        "memory state survived the close"
    )
    assert session_id not in released["sessions"]["published"]
    # Every slot the closed session held went back to the allocator.
    assert released["kv"]["in_use"] <= held["kv"]["in_use"]
    assert released["mamba"]["available"] == baseline["mamba"]["available"]
    assert released["mamba"]["in_use"] == (
        released["mamba"]["session_slots"] + released["mamba"]["req_slots"]
    )
    print(
        "T6 close evidence:",
        {
            "baseline_mamba": baseline["mamba"],
            "held_mamba": held["mamba"],
            "released_mamba": released["mamba"],
            "held_kv_in_use": held["kv"]["in_use"],
            "released_kv_in_use": released["kv"]["in_use"],
        },
    )

    with pytest.raises(Exception):
        # Gone, not idle: MemT no longer knows the session.
        status(client, session_id)

    # A native session opened with a short timeout must be reaped, and the
    # memory attached to it must be released with it.
    reaped = f"ttl-{time.time_ns()}"
    opened = _post(
        server.base_url,
        "/open_session",
        {"session_id": reaped, "capacity_of_str_len": 0, "timeout": 3},
    )
    # The endpoint answers with the session ID (older builds used a dict).
    assert opened == reaped or (isinstance(opened, dict) and opened.get("success"))
    assert reaped in audit(server)["sessions"]["attached"]

    deadline = time.time() + 90
    while time.time() < deadline:
        if reaped not in audit(server)["sessions"]["attached"]:
            break
        time.sleep(2)
    else:
        pytest.fail("the reaped session still holds memory state")

    reaped_audit = audit(server)
    assert reaped not in reaped_audit["sessions"]["published"]
    assert reaped_audit["mamba"]["available"] == baseline["mamba"]["available"]
    assert reaped_audit["mamba"]["in_use"] == (
        reaped_audit["mamba"]["session_slots"] + reaped_audit["mamba"]["req_slots"]
    )
    print("T6 TTL evidence:", {"mamba": reaped_audit["mamba"], "reaped": True})
    with pytest.raises(Exception):
        # The native session is gone too, so it cannot be resumed.
        status(client, reaped)
