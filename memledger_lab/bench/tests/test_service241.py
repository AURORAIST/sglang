from types import SimpleNamespace as N
from sglang.srt.memory.kv import session as kv
from sglang.srt.memory.runtime import audit

class Slot:
    pass

def make_slot():
    s=Slot();s.memory_version=4;s.kv=N(kv_allocated_len=64);s.cache_protected_len=0
    s.req_pool_idx=3;s.kv_committed_len=64;s.mamba_pool_idx=object();return s

def test_reclaim_path_carries_pre_state_and_actual_delta(monkeypatch):
    slot=make_slot();cache=N(slots={"sid":slot},page_size=16)
    controller=N(get=lambda sid:N(_inflight=False,req_nodes={},last_active_time=1.0),is_idle=lambda sid:True)
    cache.session_controller=controller
    scheduler=N(session_controller=controller)
    decision={"decision_id":"d","releases":[]}
    before={"kv_rows_available":10,"req_rows_available":1,"mamba_slots_available":0}
    after={"kv_rows_available":74,"req_rows_available":2,"mamba_slots_available":1}
    monkeypatch.setattr(kv,"_pressure_candidates",lambda s,e:(cache,[(1.0,"sid")]))
    monkeypatch.setattr(kv.audit,"ENABLED",True)
    monkeypatch.setattr(kv.audit,"snapshot",lambda *a,**k:None)
    monkeypatch.setattr(kv.audit,"prefix_of",lambda *a:(None,"no_history"))
    monkeypatch.setattr(kv.audit,"allocators",lambda s: before if not hasattr(s,"_after") else after)
    monkeypatch.setattr(kv,"reclaim_kv",lambda s,sid:(setattr(s,"_after",True) or {"released_tokens":64}))
    monkeypatch.setattr(kv,"_record_pressure_reclaim",lambda *a:None)
    captured=[]
    monkeypatch.setattr(kv.audit,"note_release",lambda *a,**kw:captured.append(kw))
    assert kv.reclaim_idle_for_pressure(scheduler,decision=decision)
    assert len(captured)==1
    assert captured[0]["released"]==64
    assert captured[0]["slot_before"]["lease_refs"] is None
    assert captured[0]["slot_before"]["mamba_present"] is True
