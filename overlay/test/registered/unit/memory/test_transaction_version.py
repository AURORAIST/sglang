import pytest

torch = pytest.importorskip("torch")
StatePool = pytest.importorskip("sglang.srt.memory.runtime.state").StatePool
from sglang.srt.memory.protocol import SessionError
WorkerSessions = pytest.importorskip(
    "sglang.srt.memory.runtime.worker_sessions"
).WorkerSessions


def _sessions():
    pool = StatePool(
        {0: (3,)},
        max_sessions_per_rank=4,
        max_inflight_commits_per_rank=2,
        device="cpu",
        max_gpu_published_slots=2,
    )
    return WorkerSessions(pool)


def test_candidate_records_base_version():
    sessions = _sessions()
    sessions.create("a")
    sessions.begin("a", "tx1", base_version=3)
    assert sessions.transactions["a"].base_version == 3


def test_publish_rejects_stale_base_without_releasing_candidate():
    sessions = _sessions()
    sessions.create("a")
    sessions.begin("a", "tx1", base_version=0)

    with pytest.raises(SessionError, match="base version is stale"):
        sessions.validate_publish("a", "tx1", current_version=1)
    with pytest.raises(SessionError, match="base version is stale"):
        sessions.publish("a", "tx1", current_version=1)

    assert "a" in sessions.transactions
    assert sessions.pool.published("a") is not None


def test_matching_base_publishes_once_and_duplicate_is_rejected():
    sessions = _sessions()
    sessions.create("a")
    sessions.begin("a", "tx1", base_version=0)
    sessions.publish("a", "tx1", current_version=0)

    assert "a" not in sessions.transactions
    with pytest.raises(SessionError, match="Unknown transaction"):
        sessions.publish("a", "tx1", current_version=1)