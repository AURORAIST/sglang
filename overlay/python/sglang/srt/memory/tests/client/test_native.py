import pytest
from sglang.srt.memory.protocol import MAX_LEASE_SECONDS, TransactionStatus

from sglang.srt.memory.client.native import MemTClientError


def actions(control):
    return [call["action"] for call in control.calls]


def test_capabilities_create_lease_and_recover(
    native_client, control, capability_source
):
    capabilities = native_client.capabilities()
    capabilities["chunk_tokens"] = 99
    assert native_client.capabilities()["chunk_tokens"] == 2
    assert capability_source.calls == 1

    assert (
        native_client.create_session(
            "session", memory_read=False, epoch="epoch-1"
        )
        == "session"
    )
    assert control.calls[-1] == {
        "session": "session",
        "action": "create",
        "lease": None,
        "source": None,
        "source_lease": None,
        "memory_read": False,
        "epoch": "epoch-1",
    }

    with native_client.lease("session") as lease:
        assert lease == "lease-1"
    assert control.calls[-2]["ttl"] == MAX_LEASE_SECONDS
    assert actions(control)[-2:] == ["acquire", "release"]

    control.fail_next("release", RuntimeError("release lost"))
    with pytest.raises(RuntimeError, match="release lost"):
        with native_client.lease("session"):
            pass
    assert native_client.has_unreleased_lease("session")

    native_client.recover("session")
    assert not native_client.has_unreleased_lease("session")
    assert actions(control)[-2:] == ["recover", "release"]


def test_query_and_atomic_commit_chunking(native_client, transport):
    query = native_client.query(
        "s",
        [1, 2, 3],
        lease="lease",
        max_new_tokens=7,
        sampling={"temperature": 0},
    )
    assert query["meta_info"]["id"] == transport.payloads[0]["rid"]
    assert transport.payloads[0]["rid"].startswith("memt|s|query|")
    assert transport.payloads[0]["sampling_params"] == {
        "temperature": 0,
        "max_new_tokens": 7,
        "n": 1,
        "ignore_eos": False,
        "skip_special_tokens": False,
    }

    results = native_client.commit(
        "s", [1, 2, 3, 4, 5], lease="lease", transaction="txn"
    )
    assert len(results) == 3
    commits = transport.payloads[1:]
    assert [payload["input_ids"] for payload in commits] == [
        [1, 2],
        [3, 4],
        [5],
    ]
    assert [payload["rid"].split("|")[2] for payload in commits] == [
        "commit:2",
        "commit:2",
        "commit:1",
    ]
    assert all(
        payload["sampling_params"]["max_new_tokens"] == 0
        and payload["memt_transaction"] == "txn"
        for payload in commits
    )


def test_transaction_success_and_body_rollback(native_client, control):
    with native_client.transaction("s", lease="lease", memory_read=True) as txn:
        assert txn
    assert actions(control) == ["begin", "publish"]
    assert control.calls[-1]["transaction"] == txn
    assert control.calls[-1]["memory_read"] is True

    with pytest.raises(LookupError, match="abort"):
        with native_client.transaction("s", lease="lease"):
            raise LookupError("abort")
    assert actions(control)[-2:] == ["begin", "recover"]


def test_publish_failure_reconciles_receipt(native_client, control):
    control.fail_next("publish", RuntimeError("ack lost"))
    control.status = TransactionStatus.PUBLISHED
    with native_client.transaction("s", lease="lease"):
        pass
    assert actions(control) == ["begin", "publish", "status"]

    control.fail_next("publish", RuntimeError("rejected"))
    control.status = TransactionStatus.OPEN
    with pytest.raises(MemTClientError) as caught:
        with native_client.transaction("s", lease="lease"):
            pass
    assert caught.value.stage == "publish"
    assert not caught.value.uncertain
    assert actions(control)[-2:] == ["status", "recover"]
