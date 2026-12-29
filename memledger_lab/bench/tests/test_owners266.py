import unittest
from owners266 import Owners266
joint = Owners266.joint
slices = Owners266.slices
from chain266 import Chain266
parts = Chain266.parts
class ReceiptTests(unittest.TestCase):
    def test_chain(self):
        self.assertEqual(parts(10,13,17,12),(2,1,4))
        self.assertEqual(parts(10,11,15,7),(0,1,4))
        self.assertEqual(parts(10,11,14,None),(0,1,3))
        with self.assertRaises(AssertionError):parts(10,11,14,15)
    def test_owner_clipping(self):
        a=dict(ready=0,queue=2,jobs=[(3,5),(6,8)],publish=10)
        b=dict(ready=4,queue=5,jobs=[(6,10)],publish=11)
        lo,hi,u,v=joint(1,9,a,b)
        self.assertEqual((lo,hi),(4,9))
        self.assertAlmostEqual(u['run']*1e6,3)
        self.assertAlmostEqual(u['between']*1e6,1)
        self.assertAlmostEqual(u['publish']*1e6,1)
        self.assertAlmostEqual(v['prepare']*1e6,1)
        self.assertAlmostEqual(v['wait']*1e6,1)
        self.assertAlmostEqual(sum(v.values())*1e6,5)
        self.assertIsNone(joint(0,4,a,b))
        self.assertIsNone(joint(10,11,a,b))
    def test_corrupt_phase(self):
        with self.assertRaises(AssertionError):
            slices(1,9,dict(ready=0,queue=5,jobs=[(4,7)],publish=10))
if __name__=='__main__':unittest.main(verbosity=2)
