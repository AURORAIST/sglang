"""L2：请求机与事务机的原子操作顺序。"""

from __future__ import annotations

import pytest

from sglang.srt.memory.lifecycle import (
    CommitPhase,
    IllegalTransition,
    LifecycleGuard,
    RequestPhase,
)


def test_request_walks_admit_prefill_decode_fence_settled():
    guard = LifecycleGuard()
    guard.admit("r1")
    assert guard.request_phase("r1") is RequestPhase.ADMITTED

    guard.advance_request("r1", RequestPhase.PREFILL)
    guard.advance_request("r1", RequestPhase.DECODE)
    guard.advance_request("r1", RequestPhase.DECODE)  # 继续解码是自环
    guard.settle("r1")

    assert guard.request_phase("r1") is RequestPhase.SETTLED


@pytest.mark.parametrize(
    "path",
    [
        (RequestPhase.FENCED,),  # 不能跳过 prefill/decode
        (RequestPhase.PREFILL, RequestPhase.PREFILL),  # 不能回到 prefill
        (RequestPhase.PREFILL, RequestPhase.DECODE, RequestPhase.SETTLED),  # 必须经 fence
    ],
)
def test_illegal_request_order_is_rejected(path):
    guard = LifecycleGuard()
    guard.admit("r1")

    with pytest.raises(IllegalTransition):
        for phase in path:
            guard.advance_request("r1", phase)


def test_settled_and_aborted_are_terminal():
    guard = LifecycleGuard()
    guard.admit("r1")
    guard.advance_request("r1", RequestPhase.PREFILL)
    guard.advance_request("r1", RequestPhase.DECODE)
    guard.settle("r1")

    with pytest.raises(IllegalTransition):
        guard.advance_request("r1", RequestPhase.DECODE)

    guard.admit("r2")
    guard.advance_request("r2", RequestPhase.ABORTED)
    with pytest.raises(IllegalTransition):
        guard.advance_request("r2", RequestPhase.PREFILL)


def test_transaction_goes_open_candidate_published():
    guard = LifecycleGuard()
    guard.open_commit("t1")
    guard.advance_commit("t1", CommitPhase.CANDIDATE)
    guard.advance_commit("t1", CommitPhase.PUBLISHED)

    assert guard.commit_phase("t1") is CommitPhase.PUBLISHED
    with pytest.raises(IllegalTransition):
        guard.advance_commit("t1", CommitPhase.OPEN)


def test_transaction_cannot_publish_without_a_candidate():
    guard = LifecycleGuard()
    guard.open_commit("t1")

    with pytest.raises(IllegalTransition):
        guard.advance_commit("t1", CommitPhase.PUBLISHED)


def test_unknown_keys_and_double_admission_are_rejected():
    guard = LifecycleGuard()

    with pytest.raises(IllegalTransition):
        guard.advance_request("missing", RequestPhase.PREFILL)
    with pytest.raises(IllegalTransition):
        guard.advance_commit("missing", CommitPhase.CANDIDATE)

    guard.admit("r1")
    with pytest.raises(IllegalTransition):
        guard.admit("r1")


def test_snapshot_and_forget():
    guard = LifecycleGuard()
    guard.admit("r1")
    guard.open_commit("t1")

    snapshot = guard.snapshot()
    assert snapshot["requests"] == {"r1": "admitted"}
    assert snapshot["commits"] == {"t1": "open"}

    guard.forget(requests=["r1"], commits=["t1"])
    assert guard.snapshot() == {"requests": {}, "commits": {}}
