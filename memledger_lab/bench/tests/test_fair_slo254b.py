import unittest
from fair_slo254 import FairSlo254
FairSLO = FairSlo254.FairSLO
ceil = FairSlo254.ceil
dataclass = FairSlo254.dataclass
derive = FairSlo254.derive
dual = FairSlo254.dual
fairness = FairSlo254.fairness
isfinite = FairSlo254.isfinite
mean = FairSlo254.mean
pstdev = FairSlo254.pstdev
round_up = FairSlo254.round_up
tenant_rates = FairSlo254.tenant_rates
class Fair(unittest.TestCase):
 def test_calibration(self):
  a=[200+i for i in range(10)];b=[150+i for i in range(10)]
  s=derive(a,b,sigma=2,step=50)
  self.assertEqual((s.ttft_ms,s.stream_gap_ms),(250.,200.))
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
