import unittest,json
from types import SimpleNamespace as Obj
from target259 import Target259
drain = Target259.drain
P='test|'
def msg(i,act='fence',kind='completed'):
    return Obj(rid=P+json.dumps(dict(action=act,request_id=i,outcome=kind)))
class Test(unittest.TestCase):
    def test_fifo(self):
        a,b,c,d=msg('a','status'),msg('b'),msg('a'),msg('d')
        stream=iter([[b],[c,d]])
        v,left,n=drain(lambda:next(stream),Obj(poll=lambda *a:1),[a],{'a','b'},P,20,lambda:1)
        self.assertEqual(v,[a,b,c,d]);self.assertFalse(left);self.assertEqual(n,2)
    def test_not_late(self):
        z=msg('a')
        v,left,n=drain(None,None,[z],{'a'},P,5,lambda:8)
        self.assertEqual(v,[z]);self.assertFalse(left);self.assertEqual(n,0)
    def test_wait_end(self):
        times=iter([0,25])
        v,left,n=drain(None,Obj(poll=lambda *a:1),[],{'z'},P,20,lambda:next(times))
        self.assertEqual((v,left,n),([],{'z'},0))
    def test_wrong(self):
        first=[None,Obj(rid=P+'bad'),msg('z','status'),msg('z','fence','aborted')]
        v,left,n=drain(None,Obj(poll=lambda *a:0),first,{'z'},P,10,lambda:0)
        self.assertEqual(v,first);self.assertEqual(left,{'z'})
    def test_cap(self):
        v,left,n=drain(lambda:[msg('b')],Obj(poll=lambda *a:1),[],{'z'},P,10,lambda:0)
        self.assertEqual(n,12);self.assertEqual(len(v),12)
    def test_first(self):
        a=msg('z'); v,left,n=drain(None,None,[a],{'z'},P,10,lambda:0)
        self.assertEqual(v,[a]);self.assertEqual(n,0)
    def test_nodrop(self):
        v,left,n=drain(lambda:[],Obj(poll=lambda *a:1),[],{'z'},P,10,lambda:0)
        self.assertEqual((v,left,n),([],{'z'},1))
if __name__=='__main__':unittest.main(verbosity=2)
