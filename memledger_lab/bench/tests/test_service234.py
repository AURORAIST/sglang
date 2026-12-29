from types import SimpleNamespace as N
from publish234 import Publish234
protect = Publish234.protect
Publish = Publish234.Publish
import pytest
import csv,io

def test_boundary():
    assert protect(0,.08,[N(last=-.02799)],[(.14,.06)])=='pass'
    assert protect(0,.08,[N(last=-.028)],[])=='gap'
    assert protect(0,.08,[],[(.139,.06)])=='first'
    assert protect(0,.08,[],[(.05,.06)])=='pass'

@pytest.mark.parametrize('old,other',[(0,0),(1,0),(0,1),(1,1)])
def test_net(old,other):
    f=io.StringIO()
    b=Publish('guard',csv.writer(f));b.audit=csv.writer(io.StringIO())
    r=N(rid='r',sid='s',commit=True,n=17,version=0)
    b.logical['s']=(0,25)
    if old:b.idle_state['s']=(0,25,0)
    else:b.dropped.add('s')
    if other:
        for i in range(3-old):
            b.logical[str(i)]=(0,33)
            b.idle_state[str(i)]=(0,33,1+i)
    b.victims={'r':['0'] if other else []};b.waiting={'s'}
    a,k=b.check()
    b.reserve(r,{}, {},{}, {})
    b.release(r)
    assert b.check()==(a-old-other,k-32*old-48*other)
    assert b.used['own_retired']==old and b.used['borrowed']==other
