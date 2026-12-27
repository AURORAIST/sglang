from types import SimpleNamespace as N
import pytest
from sglang.srt.memory.runtime.state import StatePool, SessionError

def make_pool():
    return StatePool({0:(2,)}, max_sessions_per_rank=2, max_inflight_commits_per_rank=1, device="cpu")

def test_restore_failure_returns_new_slot_and_preserves_source():
    pool = make_pool(); pool.ensure("source"); source = pool.published("source"); before = pool.snapshot(); original = pool.storage[0]
    class FailingStorage:
        device = N(type="cpu")
        def __getitem__(self, index): return self
        def copy_(self, other): raise RuntimeError("copy failed")
        def zero_(self): return self
        def numel(self): return 0
        def element_size(self): return 4
    pool.storage[0] = FailingStorage()
    with pytest.raises(RuntimeError, match="copy failed"): pool.ensure("restored", source="source")
    assert pool.published("source") == source; assert pool.published("restored") is None
    after = pool.snapshot(); assert after["free_slots"] == before["free_slots"]; assert after["published_allocated"] == before["published_allocated"]
    pool.storage[0] = original

def test_deferred_slot_released_only_after_lease_is_returned():
    pool = make_pool(); pool.ensure("sid"); old = pool.published("sid"); candidate = pool.allocate("sid", "candidate", "tx"); pool.promote("sid", old, candidate, "tx"); pool.pin(old)
    with pytest.raises(SessionError, match="request lease"): pool.return_slot(old)
    assert pool.snapshot()["deferred_slots"] == 1; pool.unpin(old); pool.return_slot(old)
    assert pool.snapshot()["deferred_slots"] == 0; assert pool.published("sid").slot == candidate.slot

def test_failed_promotion_does_not_change_published_owner():
    pool = make_pool(); pool.ensure("sid"); old = pool.published("sid"); candidate = pool.allocate("sid", "candidate", "tx")
    with pytest.raises(SessionError): pool.promote("sid", old, candidate, "wrong-tx")
    assert pool.published("sid") == old; assert pool.snapshot()["candidate_allocated"] == 1; pool.return_slot(candidate)