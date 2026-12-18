import pytest

from sglang.srt.memory.protocol import (
    DEFAULT_LEASE_SECONDS,
    HTTP_PROTOCOL,
    MAX_IDENTIFIER_LENGTH,
    MAX_LEASE_SECONDS,
    SNAPSHOT_FORMAT,
    CapacityError,
    MemoryRequest,
    ReceiptStatus,
    SessionError,
    TransactionStatus,
    UnknownSessionError,
    is_memt_rid,
    validate_boolean,
    validate_payload,
    validate_session_id,
)


def query_payload(**overrides):
    payload = {
        "rid": "memt|session-1|query|nonce.1",
        "input_ids": [1, 2, 3],
        "sampling_params": {"max_new_tokens": 4},
    }
    payload.update(overrides)
    return payload


def commit_payload(**overrides):
    payload = query_payload(
        rid="memt|session-1|commit:3|nonce.1",
        sampling_params={"max_new_tokens": 0},
    )
    payload.update(overrides)
    return payload


def test_wire_constants():
    assert HTTP_PROTOCOL == "memt-http-v1"
    assert SNAPSHOT_FORMAT == "memt-memory-v1"
    assert MAX_IDENTIFIER_LENGTH == 160
    assert DEFAULT_LEASE_SECONDS == 300
    assert MAX_LEASE_SECONDS == 3600


@pytest.mark.parametrize("session", ["a", "A_-.09", "x" * 160])
def test_validate_session_id_accepts_wire_identifiers(session):
    assert validate_session_id(session) is None


@pytest.mark.parametrize(
    "session", [None, 1, "", "x" * 161, "has space", "a/b", "line\n"]
)
def test_validate_session_id_rejects_invalid_identifiers(session):
    with pytest.raises(ValueError, match="Invalid MemT session ID"):
        validate_session_id(session)


@pytest.mark.parametrize(
    ("rid", "expected"),
    [
        (
            "memt|session.1|query|nonce-2",
            MemoryRequest("session.1", "query", "nonce-2"),
        ),
        (
            "memt|s|commit:1|n",
            MemoryRequest("s", "commit", "n", length=1),
        ),
        (
            "memt|s|commit:999999999|n",
            MemoryRequest("s", "commit", "n", length=999999999),
        ),
    ],
)
def test_memory_request_rid_round_trip(rid, expected):
    request = MemoryRequest.from_rid(rid)
    assert request == expected
    assert request.rid == rid


@pytest.mark.parametrize(
    "rid",
    [
        None,
        1,
        "memt|s|query",
        "memt|s|query|n|extra",
        "other|s|query|n",
        "memt||query|n",
        "memt|s|query|",
        "memt|bad/session|query|n",
        "memt|s|commit|n",
        "memt|s|commit:|n",
        "memt|s|commit:0|n",
        "memt|s|commit:01|n",
        "memt|s|commit:1000000000|n",
        "memt|s|commit:-1|n",
        "memt|s|commit:1.0|n",
        "memt|s|query:1|n",
        "memt|s|delete|n",
    ],
)
def test_memory_request_rejects_malformed_rids(rid):
    with pytest.raises(ValueError):
        MemoryRequest.from_rid(rid)


@pytest.mark.parametrize(
    ("rid", "expected"),
    [
        ("memt", True),
        ("memt|malformed", True),
        ("memt-other", True),
        ("other|s|query|n", False),
        ("xmemt|s|query|n", False),
        ("", False),
        (None, False),
        (1, False),
    ],
)
def test_is_memt_rid_reserves_all_memt_prefixed_values(rid, expected):
    assert is_memt_rid(rid) is expected


def test_validate_payload_accepts_query_and_commit():
    query = query_payload(stream=True, session_params={"id": "session-1"})
    assert validate_payload(query, max_prefill_tokens=3) == MemoryRequest(
        "session-1", "query", "nonce.1"
    )

    commit = commit_payload(
        return_logprob=False,
        return_hidden_states=False,
        return_pooled_hidden_states=False,
    )
    assert validate_payload(commit) == MemoryRequest(
        "session-1", "commit", "nonce.1", length=3
    )


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"rid": None},
        {"rid": "other|s|query|n"},
        {"rid": ["other|s|query|n", None]},
    ],
)
def test_validate_payload_ignores_non_memt_requests(payload):
    assert validate_payload(payload) is None


def test_validate_payload_rejects_batched_memt_requests():
    with pytest.raises(ValueError, match="must be unbatched"):
        validate_payload({"rid": ["other|s|query|n", "memt|malformed"]})


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"input_ids": []}, "one nonempty input_ids list"),
        ({"input_ids": [1, True]}, "one nonempty input_ids list"),
        ({"input_ids": [1, -1]}, "one nonempty input_ids list"),
        ({"input_ids": "1,2"}, "one nonempty input_ids list"),
        ({"text": "hello"}, "one nonempty input_ids list"),
        ({"input_embeds": []}, "one nonempty input_ids list"),
        ({"sampling_params": {}}, "explicit integer max_new_tokens"),
        (
            {"sampling_params": {"max_new_tokens": True}},
            "explicit integer max_new_tokens",
        ),
        (
            {"sampling_params": {"max_new_tokens": 1, "ignore_eos": 1}},
            "does not support ignore_eos",
        ),
        (
            {"sampling_params": {"max_new_tokens": -1}},
            "n=1 and max_new_tokens>=0",
        ),
        (
            {"sampling_params": {"max_new_tokens": 1, "n": True}},
            "n=1 and max_new_tokens>=0",
        ),
        (
            {"sampling_params": {"max_new_tokens": 1, "n": 2}},
            "n=1 and max_new_tokens>=0",
        ),
        ({"stream": 1}, "stream must be a boolean"),
        ({"session_params": {"id": "other"}}, "session_params"),
        ({"session_params": {}}, "session_params"),
        ({"image_data": []}, "text token inputs only"),
        ({"video_data": "video"}, "text token inputs only"),
        ({"audio_data": []}, "text token inputs only"),
    ],
)
def test_validate_payload_rejects_invalid_query_fields(overrides, message):
    with pytest.raises(ValueError, match=message):
        validate_payload(query_payload(**overrides))


def test_validate_payload_enforces_prefill_limit():
    with pytest.raises(ValueError, match="max_prefill_tokens=2"):
        validate_payload(query_payload(), max_prefill_tokens=2)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        (
            {"sampling_params": {"max_new_tokens": 1}},
            "commit requires max_new_tokens=0",
        ),
        ({"return_logprob": True}, "commit provides no output"),
        ({"return_hidden_states": True}, "commit provides no output"),
        ({"return_pooled_hidden_states": True}, "commit provides no output"),
        ({"input_ids": [1, 2]}, "length must equal"),
        ({"stream": True}, "Only queries support streaming"),
        ({"session_params": {"id": "session-1"}}, "session_params"),
    ],
)
def test_validate_payload_rejects_invalid_commit_fields(overrides, message):
    with pytest.raises(ValueError, match=message):
        validate_payload(commit_payload(**overrides))


def test_validate_boolean_requires_actual_bool():
    assert validate_boolean(True, "flag") is True
    assert validate_boolean(False, "flag") is False
    for value in (1, 0, None, "true"):
        with pytest.raises(ValueError, match="flag must be a boolean"):
            validate_boolean(value, "flag")


def test_receipt_and_transaction_states():
    assert [status.value for status in ReceiptStatus] == [
        "pending",
        "applied",
        "aborted",
    ]
    assert [status.value for status in TransactionStatus] == [
        "idle",
        "open",
        "published",
        "aborted",
    ]
    assert TransactionStatus.OPEN == "open"
    assert str(TransactionStatus.PUBLISHED) == "published"


def test_session_error_hierarchy_keeps_unknown_sessions_distinguishable():
    assert issubclass(CapacityError, SessionError)
    assert issubclass(UnknownSessionError, SessionError)
    assert issubclass(SessionError, RuntimeError)
    assert not issubclass(CapacityError, UnknownSessionError)
    assert not issubclass(UnknownSessionError, CapacityError)
