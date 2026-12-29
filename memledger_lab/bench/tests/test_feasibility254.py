import unittest
from feasibility254 import Feasibility254
Action = Feasibility254.Action
Live = Feasibility254.Live
assess = Feasibility254.assess
decide = Feasibility254.decide

class OrderTests(unittest.TestCase):
    def test_safe_equality_and_rescue(self):
        self.assertEqual(assess(100,[Live(100)],45,10).status,'safe')
        self.assertEqual(assess(100,[Live(90)],45,10).status,'rescue')
        self.assertEqual(assess(100,[Live(55)],45,10).status,'rescue')
        self.assertEqual(assess(100,[Live(54)],45,10).status,'unavoidable')

    def test_not_a_rescue_when_next_gap_is_long(self):
        for e in (45.001,55,95,110):
            z=assess(100,[Live(100)],e,10)
            self.assertEqual((z.action,z.status,z.exposed,z.rescued,z.blocked),('native','unavoidable',1,0,1))

    def test_incremental_first_loss(self):
        s=[Live(90)]
        self.assertEqual(assess(100,s,40,10,[140]).status,'first-risk')
        self.assertEqual(assess(100,s,40,10,[150]).status,'rescue')
        self.assertEqual(assess(100,s,40,10,[139]).first_risk,0)
        self.assertEqual(assess(100,s+s,40,10,[140]).action,'decode')

    def test_disjoint_status(self):
        z=assess(100,[Live(55),Live(54),Live(50,False)],45,10)
        self.assertEqual((z.exposed,z.rescued,z.blocked),(2,1,1))
        self.assertEqual(assess(100,[],95,10).action,'native')
        self.assertEqual(assess(100,[Live(100,False)],95,10).exposed,0)

    def test_validation(self):
        for v in (float('nan'),None,0,-1):
            self.assertEqual(assess(0,[],v,10).status,'unknown')
        self.assertEqual(assess(100,[Live(150)],95,10).status,'unknown')
        self.assertEqual(assess(100,[Live(90)],40,10,can_yield=False).action,'native')
        q,c,d=Action('query',40),Action('commit',50),Action('decode',10,True,True)
        self.assertEqual(decide(100,[Live(100)],q,c,d).status,'safe')
        self.assertEqual(decide(100,[Live(90)],q,c,d).status,'rescue')

if __name__=='__main__':unittest.main()
