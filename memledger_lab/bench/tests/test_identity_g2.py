"""Equal counts are insufficient physical receipts."""
import pytest
from test_retirement_c34 import fixture, plan_reclaim, HISTORY
from test_prefix_c2 import install, free
from sglang.srt.memory.lifecycle.recovery import recover_inline
from sglang.srt.memory.lifecycle.retirement import ReclaimUncertain
from sglang.srt.memory.protocol import SessionError


@pytest.mark.parametrize("dimension", ["kv", "mamba", "row"])
@pytest.mark.parametrize("partial", [False, True])
def test_swapped_identity(monkeypatch, dimension, partial):
    e, _ = fixture("main")
    s,w,h,k,c = e
    install(e, "B", 0)
    a = plan_reclaim(s,"A","A1",HISTORY)
    from copy import deepcopy
    s.session_controller["B"] = deepcopy(s.session_controller["A"])
    b = plan_reclaim(s,"B","B1",HISTORY)
    old_k, old_m = k.free, h.mamba_allocator.free
    attempts = []
    def release_k(ids):
        if dimension == "kv":
            ids = ids.new_tensor([next(iter(b.pages))*k.page_size])
        old_k(ids)
    def release_m(ids):
        attempts.append(1)
        if dimension == "row":
            h.free_slots[h.free_slots.index(a.row)] = b.row
        if dimension == "mamba":
            ids = ids.new_tensor(sorted(b.mamba))
        old_m(ids)
        if partial:
            raise RuntimeError("exception after return")
    monkeypatch.setattr(k, "free", release_k)
    monkeypatch.setattr(h.mamba_allocator, "free", release_m)
    before = free(e)
    with pytest.raises(ReclaimUncertain):
        recover_inline(s,a)
    assert tuple(x-y for x,y in zip(free(e),before)) == (1,16,1)
    assert ("A","A1") in s.memory._uncertain_reclaims
    with pytest.raises(ReclaimUncertain):
        recover_inline(s,a)
    assert len(attempts) == 1


def test_kv_group_not_visible():
    e,_ = fixture()
    s,w,h,k,c = e
    a = plan_reclaim(s,"A","A1",HISTORY)
    k.free_group_begin()
    try:
        before = free(e)
        with pytest.raises(SessionError):
            recover_inline(s,a)
        assert free(e) == before and c.slots["A"] is a.slot
    finally:
        k.free_group_end()


def test_second_exception_after_compensation(monkeypatch):
    e,_ = fixture("double")
    s,w,h,k,c = e
    a = plan_reclaim(s,"A","A1",HISTORY)
    old = h.mamba_allocator.free
    calls = []
    def failure(ids):
        calls.append(1)
        if len(calls) == 2:
            old(ids)
        raise RuntimeError("unconfirmed return")
    monkeypatch.setattr(h.mamba_allocator,"free",failure)
    with pytest.raises(ReclaimUncertain) as ex:
        recover_inline(s,a)
    assert ex.value.observed == {"kv":16,"row":1,"mamba":3}
    with pytest.raises(ReclaimUncertain):
        recover_inline(s,a)
    assert len(calls) == 2
