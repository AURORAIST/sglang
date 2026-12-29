import unittest
from types import SimpleNamespace as Obj
from route257 import Route257
routing = Route257.routing
from excess257 import Excess257
split = Excess257.split
class Cases(unittest.TestCase):
    def setUp(self):
        self.items=[Obj(rid=x) for x in ['query','commit','private','lost','missing']]
        self.m=Obj(_merged_commit={'private','lost'},_deferred_publish={'private':1,'missing':1})
    def test_separate(self):
        self.assertEqual([r.rid for r in routing(self.items,self.m,True)],['query','commit','lost','missing'])
    def test_no_mutation(self):
        before=list(self.items);routing(self.items,self.m,True)
        self.assertEqual(self.items,before)
        self.assertEqual(len(self.m._deferred_publish),2)
    def test_fallback(self):
        for m,enabled in [(None,True),(self.m,False),(Obj(),True)]:
            self.assertIs(routing(self.items,m,enabled),self.items)
    def test_empty(self):
        self.assertEqual(routing([self.items[2]],self.m,True),[])
    def test_late(self):
        self.m._deferred_publish.clear()
        self.assertEqual(routing(self.items,self.m,True),self.items)
    def test_same_tenant(self):
        self.assertEqual(split([(1,3,'a'),(2,4,'a')]),(3,0,[0,0],[2,2]))
    def test_partial(self):
        self.assertEqual(split([(1,4,'a'),(2,5,'b'),(3,4,'c')]),(4,2,[2,2,1],[1,1,0]))
    def test_edges(self):
        self.assertEqual(split([(0,1,'a'),(1,2,'b')])[:2],(2,0))
        self.assertEqual(split([])[:2],(0,0))
    def test_bad(self):
        with self.assertRaises(ValueError):split([(1,1,'a')])
if __name__=='__main__':unittest.main(verbosity=2)
