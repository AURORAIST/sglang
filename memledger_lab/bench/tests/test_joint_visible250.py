"""Joint decision boundary tests, CPU only."""
import pytest
from types import SimpleNamespace as N
from joint_visible250 import JointVisible250
project = JointVisible250.project
transition = JointVisible250.transition
decision = JointVisible250.decision
ROUND = JointVisible250.ROUND

def request(s='q',n=65,commit=False):
    return N(sid=s,n=n,version=1,commit=commit)

def ask(mode='joint',**extra):
    w=dict(new_late=0,lost_gap_option=0,commit_slower=0,third=1,rest_A_ms=100.,rest_B_ms=100.)
    return decision(mode,{**w,**extra})

@pytest.mark.parametrize('flag,reason',[('new_late','query'),('lost_gap_option','decode'),('commit_slower','commit')])
def test_guards(flag,reason):
    for mode in ('progress','joint'):
        assert ask(mode,**{flag:1})==reason
    assert ask('shadow',**{flag:1})=='pass'

@pytest.mark.parametrize('post,count,reason',[(99.,1,'pass'),(100.,1,'pass'),(100.0000001,1,'pass'),
                                             (120.,1,'backlog'),(120.,0,'pass')])
def test_residual(post,count,reason):
    assert ask(rest_B_ms=post,third=count)==reason
    assert ask('progress',rest_B_ms=post,third=count)=='pass'

def test_unknown():
    with pytest.raises(ValueError):ask('unknown')

def test_version():
    with pytest.raises(AssertionError):project(request(),set(),set(),set(),set(),{'q':(2,60,0)})

def test_private():
    x={'q':(1,1,0)}
    assert project(request(),set(),set(),set(),set(),x).first==30.01
    assert project(request('z'),set(),set(),set(),set(),x).first==60.01
    assert project(request(commit=True),set(),set(),set(),set(),x).first==pytest.approx(80.01)

@pytest.mark.parametrize('clean,held,write',[(set(),set(),1),({'a'},set(),0),({'a'},{'a'},1)])
def test_clean(clean,held,write):
    w=project(request(),set('abcd'),{'q'},clean,held,{})
    assert w.read==1 and w.mandatory_write==write
    assert w.floor==pytest.approx(80.01)
    assert w.first==pytest.approx(w.floor+20*write)

def test_commit_gap():
    w=project(request(commit=True),set('abcd'),{'q'},set(),set(),{})
    assert w.first+ROUND>120 and w.floor+ROUND<120

def test_transition():
    d,h,c,x=set('abcd'),{'q'},{'a'},{'q':(1,20,0),'r':(1,3,1)}
    D,H,C,X=transition(request(),'a',['r'],d,h,c,x)
    assert (D,H,C,X)==(set('bcdq'),{'a'},{'q'},{})
    assert d==set('abcd') and h=={'q'} and c=={'a'} and len(x)==2

def test_full():
    with pytest.raises(AssertionError):transition(request(),None,[],set('abcd'),set(),set(),{})

def test_invalid_replica():
    with pytest.raises(AssertionError):transition(request(),None,[],set(),set(),{'a'},{})

