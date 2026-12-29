"""Unit checks for the release-edge experiment; no allocator or GPU initialization."""
from release_opportunity_g4 import ReleaseOpportunityG4
guard = ReleaseOpportunityG4.guard
qualify = ReleaseOpportunityG4.qualify
import pytest


def ask(**extra):
    values=dict(same=True,protected=False,safe=True,wait=.10,overdue=True,
                deadline=.12,service=.06001,now=.0)
    values.update(extra)
    return qualify(False,False,**values)


@pytest.mark.parametrize('changes,expected',[
    ({},'switch'), (dict(same=False),'score'),(dict(safe=False),'decode'),
    (dict(protected=True),'decode'),(dict(overdue=False),'swap_risk'),
    (dict(service=.121),'too_late'),(dict(wait=.08999),'can_wait'),
    (dict(wait=.089991),'switch'),(dict(service=.12),'switch')])
def test_deadlines(changes,expected):
    assert ask(**changes)==expected


@pytest.mark.parametrize('first,second',[(True,False),(False,True),(True,True)])
def test_never_replace_commit(first,second):
    assert qualify(first,second,same=True,protected=False,safe=True,wait=.1,
                   overdue=True,deadline=.12,service=.06,now=0)=='commit'


@pytest.mark.parametrize('arm,waves,height,answer',[
    ('rescue',4,.1,'switch'),('protect',1,.1,'switch'),
    ('protect',2,.02,'repeat_protected'),('cost',2,.03001,'switch'),
    ('cost',1,.05001,'cost_increase'),('joint',1,.03001,'switch'),
    ('joint',2,.03001,'repeat_protected'),('joint',1,.04,'cost_increase')])
def test_protection(arm,waves,height,answer):
    assert guard(arm,waves,.03001,height)==answer


def test_unknown_arm():
    with pytest.raises(ValueError):
        guard('no_such_arm',0,.03,.03)
