from types import SimpleNamespace as N
import pytest
from sglang.srt.memory.runtime.state import StatePool

def test_candidate_abort_returns_only_candidate():
    p=StatePool({0:(2,2)},max_sessions_per_rank=2,max_inflight_commits_per_rank=1,max_gpu_published_slots=1,device="cpu")
    old=p.allocate("s","published");p.bind_published("s",old)
    cand=p.allocate("s","candidate","tx")
    before=p.snapshot()
    assert before["published_allocated"]==1 and before["candidate_allocated"]==1
    p.return_slot(cand)
    after=p.snapshot()
    assert after["published_allocated"]==1 and after["candidate_allocated"]==0
    assert p.published("s")==old

def test_promote_retires_old_and_publishes_candidate():
    p=StatePool({0:(2,2)},max_sessions_per_rank=2,max_inflight_commits_per_rank=1,max_gpu_published_slots=1,device="cpu")
    old=p.allocate("s","published");p.bind_published("s",old)
    cand=p.allocate("s","candidate","tx")
    new=p.promote("s",old,cand,"tx")
    assert p.published("s")==new
    assert p.snapshot()["candidate_allocated"]==0
    assert p.snapshot()["published_allocated"]==2
    assert p.validate(old)==old.slot

def test_failed_publish_does_not_change_version_handle():
    p=StatePool({0:(2,2)},max_sessions_per_rank=2,max_inflight_commits_per_rank=1,max_gpu_published_slots=1,device="cpu")
    old=p.allocate("s","published");p.bind_published("s",old)
    cand=p.allocate("s","candidate","tx")
    p.return_slot(cand)
    assert p.published("s")==old
    assert p.snapshot()["candidate_allocated"]==0

def test_release_is_session_not_user_budget():
    p=StatePool({0:(2,2)},max_sessions_per_rank=2,max_inflight_commits_per_rank=1,max_gpu_published_slots=2,device="cpu")
    a=p.allocate("a","published");p.bind_published("a",a)
    b=p.allocate("b","published");p.bind_published("b",b)
    before=p.snapshot();p.release("a");after=p.snapshot()
    assert before["published_allocated"]-after["published_allocated"]==1
    assert p.published("b")==b
