import unittest
from feasibility254 import Feasibility254
Action = Feasibility254.Action
Decision = Feasibility254.Decision
Live = Feasibility254.Live
assess = Feasibility254.assess
dataclass = Feasibility254.dataclass
decide = Feasibility254.decide
finite = Feasibility254.finite
isfinite = Feasibility254.isfinite
class Feas(unittest.TestCase):
 def setUp(self):
  self.q=Action('query',95);self.c=Action('commit',110);self.d=Action('decode',10,True,True)
 def test_unavoidable(self):
  x=decide(100,[Live(100)],self.q,self.c,self.d)
  self.assertEqual((x.status,x.reason,x.exposed),('unavoidable','neither-order-fits',1))
  self.assertEqual(decide(100,[Live(50)],self.q,self.c,self.d).status,'unavoidable')
 def test_first_risk(self):
  self.assertEqual(decide(100,[Live(100)],self.q,self.c,self.d,waiting_first=[140]).status,'unavoidable')
 def test_feasible_long_action(self):
  q=Action('query',40);c=Action('commit',50)
  self.assertEqual(decide(100,[Live(90)],q,c,self.d).status,'rescue')
 def test_invalid(self):
  self.assertEqual(decide(100,[Live(100)],Action('q',0),self.c,self.d).status,'unknown')
  self.assertEqual(decide(100,[Live(float('nan'))],self.q,self.c,self.d).status,'unknown')
  self.assertEqual(decide(100,[Live(100)],self.q,self.c,self.d,can_yield=False).status,'native')
if __name__=='__main__':unittest.main(verbosity=2)
