from types import SimpleNamespace as N
import pytest
from sglang.srt.memory.runtime import audit

def test_allocator_schema(monkeypatch):
    monkeypatch.setattr(audit,"ENABLED",True)
    s=N(req_to_token_pool=N(available_size=lambda:5,mamba_allocator=N(schedulable_available_size=lambda:2)),
        token_to_kv_pool_allocator=N(available_size=lambda:17))
    a=audit._allocators(s)
    assert set(("kv_rows_available","req_rows_available","mamba_slots_available")) <= set(a)
    assert a["kv_rows_available"]==17 and a["req_rows_available"]==5 and a["mamba_slots_available"]==2

def test_release_delta_and_versions(monkeypatch):
    out=[];monkeypatch.setattr(audit,"emit",lambda kind,**x:out.append((kind,x)));monkeypatch.setattr(audit,"ENABLED",True)
    s=N(tree_cache=N(memory_versions={"sid":3}));d={"decision_id":"d1","releases":[]}
    before={"kv_rows_available":2,"req_rows_available":1,"mamba_slots_available":0};after={"kv_rows_available":9,"req_rows_available":2,"mamba_slots_available":1}
    audit.note_release(s,None,d,"sid",before=before,after=after,released=7,prefix={"cover":7,"hash":"h"},slot_version=3,slot_pool_idx=4)
    x=d["releases"][0]
    assert x["kv_rows_delta"]==7 and x["released_rows"]==7 and x["version_at_release"]==3
    assert x["slot_version"]==3 and x["kv_slot"]==4 and x["victim"] is True

def test_lifecycle_does_not_become_capacity(monkeypatch):
    out=[];monkeypatch.setattr(audit,"emit",lambda kind,**x:out.append((kind,x)));monkeypatch.setattr(audit,"ENABLED",True)
    audit.lifecycle("publish","sid",old_version=1,new_version=2)
    assert out[0][0]=="lifecycle" and "old_version" in out[0][1] and "kv_rows_available" not in out[0][1]

def test_reclaim_prefix_version_verification():
    ids=[1,2,3,4,5];rec={"cover":3,"hash":audit.fingerprint(ids,3)["hash"],"published_version":2}
    assert audit._verify(ids,rec,2,None,None)==3
    assert audit._verify([1,2,9,4,5],rec,2,None,None)=="unknown"
    assert audit._verify(ids,rec,1,None,None)=="unknown"
