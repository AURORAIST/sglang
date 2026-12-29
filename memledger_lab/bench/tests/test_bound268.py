import unittest
from bound268 import Bound268
joint_window = Bound268.joint_window
class Bound(unittest.TestCase):
    def test_boundary(self):
        self.assertEqual(joint_window(0,120000000,55000000,-1,130000000),'fits_one_gap')
        self.assertEqual(joint_window(0,120000000,55000001,0,120000000),'covers_budget')
    def test_clock_guard(self):
        self.assertEqual(joint_window(0,120000000,56000000,0,120000000,1000),'unresolved')
        self.assertEqual(joint_window(0,120000000,56000000,-2000,120002000,1000),'covers_budget')
    def test_self(self):
        self.assertEqual(joint_window(0,120000000,125000000,-1,200000000),'self_overrun')
        self.assertEqual(joint_window(0,120000000,80000000,-1,100000000),'unresolved')
if __name__=='__main__':unittest.main(verbosity=2)
