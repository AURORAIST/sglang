from sglang.srt.memory.runtime.state import StatePool
import pytest

def pool():
    return StatePool({0:(2,2)},max_sessions_per_rank=2,max_inflight_commits_per_rank=1,max_gpu_published_slots=1,device="cpu")

def test_old_publish_is_deferred_while_lease_exists():
    p=pool();old=p.allocate("s","published");p.bind_published("s",old)
    cand=p.allocate("s","candidate","tx");new=p.promote("s",old,cand,"tx")
    p.pin(old)
    assert p.published("s")==new
    assert p.snapshot()["deferred_slots"]==1
    with pytest.raises(Exception):p.return_slot(old)
    assert p.snapshot()["free_slots"]==0
    p.unpin(old);p.return_slot(old)
    assert p.snapshot()["deferred_slots"]==0
    assert p.snapshot()["free_slots"]==1

def test_old_handle_cannot_be_used_as_current_session():
    p=pool();old=p.allocate("s","published");p.bind_published("s",old)
    cand=p.allocate("s","candidate","tx");new=p.promote("s",old,cand,"tx")
    assert p.published("s")==new
    assert old != new
    assert p.validate(old,owner="s",role="published")==old.slot
    assert p.published("s")!=old

def test_release_receipt_after_deferred_slot():
    p=pool();old=p.allocate("s","published");p.bind_published("s",old)
    cand=p.allocate("s","candidate","tx");p.promote("s",old,cand,"tx")
    before=p.snapshot();p.return_slot(old);after=p.snapshot()
    assert before["deferred_slots"]==1 and after["deferred_slots"]==0
    assert after["free_slots"]==before["free_slots"]+1
