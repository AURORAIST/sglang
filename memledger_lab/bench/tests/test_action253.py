import unittest,math
from action253 import Action253
Running = Action253.Running
Head = Action253.Head
Plan = Action253.Plan
decide = Action253.decide
from replay_window253 import ReplayWindow253
price = ReplayWindow253.price

class Action(unittest.TestCase):
    def setUp(self):
        self.s=Running(0,True,4)
        self.q=Head(0,120)
        self.c=Head(0,None,8)

    def choose(self,pack,live=None,rest=(),**args):
        kw=dict(d=10,p=95,c=110)
        kw.update(args)
        return decide(0,[self.s] if live is None else live,(list(pack),list(rest)),**kw)

    def test_illegal(self):
        for reason in (dict(safe=False),dict(continuation=True)):
            self.assertEqual(self.choose([self.q,self.c],c=125,**reason).action,'native')
        self.assertEqual(self.choose([]).action,'native')

    def test_separate_only_when_needed(self):
        self.assertEqual(self.choose([self.q,self.c],c=120).action,'native')
        self.assertEqual(self.choose([self.q,self.c],c=121).action,'query')
        self.assertEqual(self.choose([self.q,self.c],c=121,rest=[self.c]).action,'native')
        self.assertEqual(self.choose([self.q,self.c],c=121,p=121,live=[]).action,'native')

    def test_hold_bound(self):
        self.assertEqual(self.choose([Head(-475,None,2)]).action,'native')
        self.assertEqual(self.choose([self.c],live=[Running(0,True,27)]).action,'native')
        self.assertEqual(self.choose([self.c],live=[Running(0,True,26)]).action,'decode')
        self.assertEqual(self.choose([self.c],live=[Running(0,True,27)],reserve=False).action,'decode')

    def test_eligibility_and_first(self):
        self.assertEqual(self.choose([self.c],rest=[self.q]).action,'native')
        self.assertEqual(self.choose([self.c],rest=[self.q],all_due=False).action,'decode')
        self.assertEqual(self.choose([self.q]).action,'native')
        self.assertEqual(self.choose([self.q],live=[self.s,self.s]).action,'decode')
        self.assertEqual(self.choose([self.c],live=[Running(0,False,4)]).action,'native')
        self.assertEqual(self.choose([self.c],live=[]).action,'native')

    def test_gap_boundary(self):
        self.assertEqual(self.choose([self.c],c=45).exposure,0)
        self.assertEqual(self.choose([self.c],c=45.001).exposure,1)
        self.assertEqual(self.choose([self.c],live=[Running(-46,True,4)]).finish,0)

    def test_clock_and_missing(self):
        for x in (None,math.nan,math.inf,0,-1):
            self.assertEqual(self.choose([self.c],d=x).reason,'unknown')
        self.assertEqual(self.choose([Head(1,None)]).reason,'unknown')
        self.assertEqual(self.choose([self.q],live=[Running(None,True,4)]).reason,'unknown')
        self.assertEqual(self.choose([Head(0,None,0)]).reason,'unknown')

    def test_debt(self):
        bad=Running(-90,False,8)
        self.assertEqual(self.choose([self.q],live=[bad]).reason,'interrupt')
        self.assertEqual(self.choose([Head(0,95)],live=[bad]).action,'native')
        self.assertEqual(self.choose([self.c],live=[bad],rest=[self.c]).action,'native')

    def test_price(self):
        self.assertEqual(price(100,128),100)
        self.assertEqual(price(100,512),125)
        self.assertLess(price(100,256),price(100,512))

if __name__=='__main__':unittest.main(verbosity=2)
