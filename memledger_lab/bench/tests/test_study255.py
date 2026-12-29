import unittest
from types import SimpleNamespace as NS
from guard255 import Guard255
plan = Guard255.plan
from fairness255 import Fairness255
distribution = Fairness255.distribution

class Verify(unittest.TestCase):
    def test_scale(self):
        self.assertEqual(distribution([1,1,1]),(1,0))
        self.assertEqual(distribution([0,1]),(.5,.5))
        self.assertEqual(distribution([2,4]),distribution([1,2]))
        self.assertEqual(distribution([0,0]),(None,None))
        with self.assertRaises(ValueError):distribution([-1,1])

    def test_dispatch(self):
        q=NS(query=True,start=100,ready=100)
        c=NS(query=False,ready=500,unwritten=422)
        s=NS(first=200,start=100,last=255,worst=0)
        def run(t,live,batch,chunk=None,pending=None,mode='joint'):
            return plan(t,live,batch,pending or batch,chunk,95,115,10,512,
                        quote=lambda c,n:c,mode=mode).action
        self.assertEqual(run(500,[],[q,c]),'query')
        self.assertEqual(run(500,[],[q,c],c),'native')
        self.assertEqual(run(500,[],[q,c],pending=[q,c,c]),'native')
        self.assertEqual(run(500,[s],[q,c]),'query')
        s.last=245
        self.assertEqual(run(500,[s],[c]),'decode')
        self.assertEqual(run(500,[s],[c],mode='first'),'native')
        s.worst=360
        self.assertEqual(run(500,[s],[c]),'native')
        c.ready=399
        self.assertEqual(run(500,[],[q,c]),'native')
if __name__=='__main__':unittest.main()
