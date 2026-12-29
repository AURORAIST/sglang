import unittest
from ledger263 import Ledger263
occupancy = Ledger263.occupancy
intersect = Ledger263.intersect
splitrun = Ledger263.splitrun
from gates263 import Gates263
gates = Gates263.gates
transitions = Gates263.transitions
lower = Gates263.lower
higher = Gates263.higher
class StageAudit(unittest.TestCase):
    def test_empty_or_single(self):
        self.assertEqual(occupancy(dict(tx={})),[])
        self.assertEqual(occupancy(dict(tx={1:dict(begin=[1,2],publish=[3,4])})),[])
    def test_overlapping(self):
        def z(a,b):return dict(begin=[a,a],publish=[b,b])
        timeline=occupancy(dict(tx={1:z(1,8),2:z(2,5),3:z(5,12)}))
        self.assertEqual(timeline,[(2,5),(5,8)])
        self.assertEqual(sum(intersect(3,9,a,b) for a,b in timeline),5)
        with self.assertRaises(AssertionError):occupancy(dict(tx={1:z(1,8),2:z(2,5),3:z(4,9)}))
    def test_ownership(self):
        v=dict(batches=[[1,2,3,5],[6,7,8,10],[11,12,13,17]])
        self.assertEqual(splitrun(v,[0,2]),(3,17,6))
        with self.assertRaises(AssertionError):splitrun(v,[2,0])
        with self.assertRaises(AssertionError):splitrun(v,[0,0])
    def test_no_trade(self):
        a=dict.fromkeys(lower+higher,2);b=a.copy()
        b.update(joint120=40,goodput120=7,commit_p99=3)
        self.assertEqual([x['metric'] for x in gates(a,b) if not x['passed']],['commit_p99'])
    def test_churn(self):
        self.assertEqual(transitions([1,0,1],[1,1,0],range(3),bool),dict(n=3,old=2,new=2,recovered=1,regressed=1))
if __name__=='__main__':unittest.main(verbosity=2)
