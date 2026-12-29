from types import SimpleNamespace as NS
import pytest
from closed230 import Closed230
Closed = Closed230.Closed
Limits = Closed230.Limits
size = Closed230.size
pages = Closed230.pages
preflight = Closed230.preflight

def item(commit=False):
    return NS(rid='c' if commit else 'q',commit=commit,n=17,tenant='a',arrival=0.,output_ids=[0]*62)

def test_round():
    assert (pages(16),size(item()),size(item(True)))==(16,96,32)
    with pytest.raises(ValueError): Limits(1,15,1)

def test_reserve_release():
    b=Closed(Limits(1,96,1))
    for r in (item(),item(True)):
        b.reserve(r,{}, {},{}, {})
        with pytest.raises(AssertionError): b.reserve(r,{}, {},{}, {})
        b.release(r)
    b.finish(1.,{})
    assert b.peaks==dict(candidate=1,kv=96,mamba=1)

def test_host():
    b=Closed(Limits(1,96,1))
    rep={'a':2}
    b.reserve(item(),{'write':True},{'a':2},{},rep)
    assert not rep
    with pytest.raises(AssertionError): b.host_peak({'b':1},{'a':2})

def test_blocked():
    b=Closed(Limits(1,96,1))
    r=item()
    b.reasons={'q':'kv+mamba'}
    b.now=2.
    assert not b.can_wait([r])
    with pytest.raises(AssertionError): b.account([r],[r],2.)
    b.account([r],[],2.)
    b.settle(2.25)
    assert b.wait['q']=={'kv+mamba':.25}
    b.reasons={'q':'scratch'}
    assert b.can_wait([r])

def test_projection():
    b=Closed(Limits(1,96,1),True)
    p=NS(planner=NS(decode=lambda k:.01),params=NS(first_ms=lambda r:120),predict_cost_s=lambda r:.02)
    f=b.projection(p,0.,[item()],[item()],{})
    assert list(f(None,.01))[0][2]==pytest.approx(.04)
    assert list(f(NS(commit=True),.03))[0][2]==pytest.approx(.07)
    assert b.projection(p,.11,[item()],[item()],{}) is None

def test_preflight(tmp_path):
    (tmp_path/'plan.jsonl').write_text('{"events":[{"op":"query","tokens":17},{"op":"commit","tokens":97}]}')
    assert preflight(tmp_path,Limits(1,96,1))==dict(peak=112,impossible={'commit':1})
