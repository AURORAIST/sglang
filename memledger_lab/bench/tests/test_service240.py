from types import SimpleNamespace as N
from sglang.srt.memory.runtime import audit
class Slot:
    pass
def make():
    s=Slot();s.memory_version=1;s.kv=None;s.cache_protected_len=0;s.req_pool_idx=2;s.kv_committed_len=0;s.mamba_pool_idx=None;return s
def test_slot_view_distinguishes_current_and_deferred():
    slot=make();new=object();pool=N(published=lambda sid:new,_leases={slot:2})
    workers=N(pool=pool,deferred_slots={"sid":[slot]});scheduler=N(memory=N(runtime=N(worker_sessions=workers)))
    x=audit._slot_view(scheduler,N(page_size=16),None,"sid",slot)
    assert x["current_published"] is True and x["current_published_slot"] is None
    assert x["lease_refs"]==0 and x["deferred_lease_refs"]==2 and x["deferred_release"] is True
def test_current_slot_has_no_deferred_release():
    slot=make();pool=N(published=lambda sid:slot,_leases={slot:0})
    workers=N(pool=pool,deferred_slots={});scheduler=N(memory=N(runtime=N(worker_sessions=workers)))
    x=audit._slot_view(scheduler,N(page_size=16),None,"sid",slot)
    assert x["current_published"] is True and x["current_published_slot"] is None
    assert x["lease_refs"]==0 and x["deferred_release"] is False

def test_release_receipt_keeps_pre_action_slot_view(monkeypatch):
    monkeypatch.setattr(audit,"ENABLED",True)
    slot=make();pool=N(published=lambda sid:object(),_leases={slot:1})
    workers=N(pool=pool,deferred_slots={"sid":[slot]});scheduler=N(memory=N(runtime=N(worker_sessions=workers)))
    view=audit.slot_view(scheduler,N(page_size=16),"sid",slot)
    assert view["lease_refs"]==0 and view["deferred_lease_refs"]==1 and view["deferred_release"] is True
def test_release_vector_contains_prediction_and_delta(monkeypatch):
    monkeypatch.setattr(audit,"ENABLED",True)
    s=N(tree_cache=N(memory_versions={"sid":3}));d={"decision_id":"d","releases":[]}
    before={"kv_rows_available":2,"req_rows_available":1,"mamba_slots_available":0}
    after={"kv_rows_available":9,"req_rows_available":2,"mamba_slots_available":1}
    slot=make();pool=N(published=lambda sid:object(),_leases={slot:1})
    workers=N(pool=pool,deferred_slots={"sid":[slot]})
    s.memory=N(runtime=N(worker_sessions=workers))
    audit.note_release(s,None,d,"sid",before=before,after=after,released=7,slot_before=audit.slot_view(s,N(page_size=16),"sid",slot))
    x=d["releases"][0]
    assert x["predicted_release"]["kv_rows"]==0
    assert x["predicted_release"]["mamba_slots"]==0
    assert x["predicted_release"]["published_mem_slots"]==0
    assert x["slot_before"]["deferred_lease_refs"]==1
    assert x["system_delta"]["kv_rows_available"]==7
    assert x["system_delta"]["mamba_slots_available"]==1


def test_lazy_device_buffer_does_not_synchronize_or_guess(monkeypatch):
    class DeviceBuffer:
        device=N(type="cuda")
        def __ne__(self, other):
            raise AssertionError("unexpected device read")
    slot=make()
    slot.mamba_ping_pong_track_buffer=DeviceBuffer()
    cache=N(req_to_token_pool=N(enable_mamba_extra_buffer_lazy=True))
    assert audit._native_mamba_slots(cache,slot) is None
    monkeypatch.setattr(audit,"ENABLED",True)
    d={"decision_id":"unknown","releases":[]}
    audit.note_release(N(),None,d,"sid",before={},after={},released=0,
                       slot_before={"mamba_present":True,"mamba_slots":None})
    assert d["releases"][0]["predicted_release"]["mamba_slots"] is None
