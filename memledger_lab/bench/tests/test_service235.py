from branch235 import Branch235
alternative = Branch235.alternative
classify = Branch235.classify
import pytest

@pytest.mark.parametrize('slack,why,stable,strict,want',[
    (0,'pass',True,False,'expired'),
    (.05,'pass',True,False,'unreachable'),
    (.151,'pass',True,False,'tight'),
    (.153,'first',True,True,'first'),
    (.153,'gap',True,True,'gap'),
    (.153,'pass',False,True,'placement'),
    (.153,'pass',True,True,'advance'),
    (.153,'pass',False,False,'advance')])
def test_cases(slack,why,stable,strict,want):
    assert classify(slack,.06001,.08001,1,why,stable,strict)==want

def test_no_decode():
    assert classify(.14002,.06001,.08001,0,'pass',True,True)=='advance'

def test_redirect():
    idle={'q':(1,222,0),'b':(3,5,2),'a':(2,25,1)}
    assert alternative(idle,{'a','b'},'q')=='a'
    assert alternative(idle,{'a','b'},'b')=='b'
    assert alternative(idle,{'absent'},'q')=='q'
