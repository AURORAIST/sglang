from types import SimpleNamespace as NS
import pytest
from test_service223 import policy
from sglang.srt.memory.ledger.service_path import Service, Wait, project, query_loss
from sglang.srt.memory.resource.admission import Free, Need

@pytest.mark.parametrize("commit", [True,False])
def test_quote_is_complete_not_added_to_fallback(commit,monkeypatch):
    p=policy()
    r=NS(rid='r',sid='tenant#0',origin_input_ids=[1]*80,commit=commit)
    p.quotes['r']=dict(seconds=.04)
    monkeypatch.setattr(p,'_session_state',lambda _:pytest.fail("double quote"))
    path=p.service_path(r)
    assert path.transfer==.04 and path.total==p.predict_cost_s(r)
    assert path.publish==(p.actions.predict("cp") if commit else 0)
    assert path.compute==p.actions.predict('c1' if commit else 'p1')

def test_no_quote_fallback(monkeypatch):
    p=policy()
    r=NS(rid='r',sid='tenant#0',origin_input_ids=[1],commit=False)
    monkeypatch.setattr(p,'_session_state',lambda _:'dram_resident')
    monkeypatch.setattr(p,'_gpu_full',lambda:True)
    monkeypatch.setattr(p.transfers,'predict',lambda k:.02)
    assert p.service_path(r).transfer==.04
    assert p.service_path(r).total==pytest.approx(p.predict_cost_s(r))

def test_views_are_not_additive():
    w=Wait(.01,.02,.03,.04)
    s=Service(.06,transfer=.02,decision=.00001)
    w.reconcile(s,.18001,.09)
    with pytest.raises(ValueError): w.reconcile(s,.27001,.09)
    with pytest.raises(ValueError): w.reconcile(s,.18001,.03)
    assert query_loss(.181,.13,.18,.12)==1
    assert query_loss(.18,.12,.18,.12)==0

def test_joint_resource_preconditions():
    need=Need(True,True,17,16,True)
    run=lambda f:project(f,need,Service(.06,.02,.02,.00001),remaining=.12,
                          following=.01201,victim='cold',write=True)
    assert run(Free(0,1,32,1,1)).slack==pytest.approx(.00798)
    assert run(Free(0,1,32,1,None)).reason=='unknown'
    for f in [Free(0,1,31,1,1),Free(0,0,32,1,1),Free(0,1,32,0,1),Free(0,1,32,1,0)]:
        assert run(f).reason=='blocked'
    assert project(Free(1,1,32,1,1),need,None,remaining=.1).reason=='unknown'
    assert project(Free(1,1,32,1,1),need,Service(.01),remaining=-.1).reason=='late'

@pytest.mark.parametrize('bad',[-1,float('nan'),float('inf'),True])
def test_invalid_measurement(bad):
    with pytest.raises(ValueError): Service(bad)
