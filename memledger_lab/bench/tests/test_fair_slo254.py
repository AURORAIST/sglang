import unittest
from fair_slo254 import *
class Fair(unittest.TestCase):
 def test_calibration(self):
  s=derive([200,220,240,260]*3,[150,170,190,210]*3,sigma=2,step=50)
  self.assertEqual((s.ttft_ms,s.stream_gap_ms),(300.,250.))
 def test_dual_and_rates(self):
  s=FairSLO(200,150,'x',.85)
  ok=dual([100,201,120],[100,100,151],s)
  self.assertEqual(ok,[True,False,False])
  r=tenant_rates(['a','a','b'],ok)
  self.assertEqual(r,{'a':.5,'b':0.})
  self.assertFalse(fairness(r)['floor_ok'])
 def test_invalid(self):
  with self.assertRaises(ValueError):derive([1],[1])
  with self.assertRaises(ValueError):dual([1],[1,2],FairSLO(1,1,'x',.85))
if __name__=='__main__':unittest.main(verbosity=2)
