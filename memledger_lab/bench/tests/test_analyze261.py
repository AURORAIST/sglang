import unittest
from analyze261 import Analyze261
Axis = Analyze261.Axis
one = Analyze261.one
role = Analyze261.role
class Times(unittest.TestCase):
    def test_windows_and_empty_endpoints(self):
        axis=Axis([(0,10,'input',-1),(15,25,'query',0),(25,40,'commit',1)])
        self.assertEqual(list(axis.cut(10,25)),[(15,25,'query',0)])
        self.assertEqual(list(axis.cut(40,50)),[])
        self.assertEqual(list(axis.cut(25,30)),[(25,30,'commit',1)])
        self.assertEqual(one(axis,0,40)[0]['outside'],5)
    def test_crossing(self):
        z=Axis([(0,55_000_000,'decode',1),(55_000_000,65_000_000,'query',2)])
        self.assertEqual(one(z,0,60_000_000)[-2:],('query',2))
    def test_overlapping_rejected(self):
        with self.assertRaises(AssertionError):Axis([(1,7,'commit',1),(6,9,'query',2)])
    def test_roles(self):
        self.assertEqual(role('EXTEND','QQC'),'mixed')
        self.assertEqual(role('EXTEND','CC'),'commit')
        self.assertEqual(role('EXTEND','CU'),'other_ext')
        self.assertEqual(role('DECODE',''),'decode')
if __name__=='__main__':unittest.main(verbosity=2)
