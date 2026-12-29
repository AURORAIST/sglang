import unittest
from split267 import Split267
partition = Split267.partition
class Intent(unittest.TestCase):
    def test_boundaries(self):
        w=partition(0,5,17,[(6,8,429),(14,21,200)],[(1,4),(6,11),(14,15)])
        self.assertEqual([(p,h-l,e) for p,l,h,e,_ in w],[('gate',5,3),('setup',1,0),('rejected',2,2),('retry_gap',6,3),('accepted',3,1)])
    def test_native(self):
        s=partition(4,4,6,[(5,8,200)],[])
        self.assertEqual(sum(v[3] for v in s),0);self.assertEqual(sum(h-l for t,l,h,x,_ in s),2)
    def test_missing_success_and_overlap(self):
        for attempts in [[],[(2,4,429)],[(2,6,429),(5,10,200)],[(2,5,200),(7,10,200)],[(2,4,429),(8,10,200)]]:
            with self.assertRaises(AssertionError):partition(0,1,7,attempts,[])
        with self.assertRaises(AssertionError):partition(0,1,7,[(2,12,200)],[(0,5),(4,6)])
if __name__=='__main__':unittest.main(verbosity=2)
