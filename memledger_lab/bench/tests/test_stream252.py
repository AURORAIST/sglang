"""Run with the project's Python on CPU. No scheduler imports."""
import math, unittest
from stream_window252 import StreamWindow252
Offer = StreamWindow252.Offer
Stream = StreamWindow252.Stream
choose = StreamWindow252.choose

class Boundary(unittest.TestCase):
    def decide(self,ages=(0,),due=None,e=96,d=10,limit=120,wait=0,ok=True,**kwargs):
        return choose(100.,[Stream(100.-x,ok) for x in ages],
                      [Offer(100.-wait,100.+due if due is not None else None)],e,d,limit,**kwargs)

    def test_no_veto_without_legal_pair(self):
        self.assertFalse(self.decide(ages=()).decode)
        self.assertFalse(choose(100,[Stream(100,True)],[],96,10,120).decode)
        self.assertFalse(self.decide(can_yield=False).decode)

    def test_gap_equality(self):
        self.assertFalse(self.decide(e=45).decode)
        self.assertTrue(self.decide(e=45.01).decode)
        self.assertTrue(self.decide(ages=(45,)).decode)
        self.assertEqual(self.decide(ages=(45.01,)).risk_gap,0)

    def test_first_equality_and_tie(self):
        self.assertFalse(self.decide(due=96).decode)
        self.assertTrue(self.decide(due=106).decode)
        self.assertTrue(self.decide(due=95.9).decode)
        self.assertTrue(self.decide(ages=(0,0),due=100).decode)

    def test_distinct_at_risk(self):
        x=choose(0,[Stream(0,True),Stream(0,False),Stream(0,True)],
                 [Offer(0,97),Offer(0,98),Offer(0,None)],95,10,120)
        self.assertEqual((x.decode,x.risk_gap,x.risk_first),(False,2,2))

    def test_bound_progress_on_commit(self):
        self.assertTrue(self.decide(wait=110).decode)
        self.assertFalse(self.decide(wait=110.1).decode)
        r=Offer(0,None)
        for k in range(13):
            a=choose(k*10,[Stream(k*10,True)],[r],110,10,120)
            self.assertEqual(a.decode,k<12)

    def test_debt_is_not_second_loss(self):
        self.assertFalse(self.decide(ok=False).decode)
        self.assertEqual(self.decide(ages=(90,),ok=False).reason,'drain')
        self.assertFalse(self.decide(ages=(90,),due=96,ok=False).decode)
        self.assertFalse(self.decide(ages=(90,),ok=False,spread=False).decode)

    def test_unconfirmed_clock_and_unknown(self):
        for x in (None,float('nan'),float('inf'),0,-1):
            self.assertFalse(self.decide(e=x).decode)
        self.assertFalse(self.decide(ages=(-1,)).decode)
        self.assertFalse(self.decide(wait=-1).decode)

    def test_order_independence(self):
        s=[Stream(994,True),Stream(990,False)]
        q=[Offer(900,None),Offer(990,1095)]
        self.assertEqual(choose(1000,s,q,95,10,120),choose(1000,s[::-1],q[::-1],95,10,120))

from finish252 import Finish252
Progress = Finish252.Progress
finish = Finish252.finish
class Horizon(unittest.TestCase):
    def test_unfinishable_and_exact_boundary(self):
        a=[Offer(0,None)]
        self.assertFalse(finish(0,[Progress(0,True,25)],a,100,10,240).decode)
        self.assertTrue(finish(0,[Progress(0,True,24)],a,100,10,240).decode)
        self.assertFalse(finish(0,[Progress(0,True,0)],a,100,10,240).decode)

    def test_future_loss_and_replan(self):
        a=[Offer(0,120)]
        s=Progress(0,True,4)
        self.assertTrue(choose(0,[s],a,95,10,240).decode)
        self.assertFalse(finish(0,[s],a,95,10,240).decode)
        self.assertTrue(finish(0,[s,s],a,95,10,240).decode)
        self.assertFalse(finish(10,[Progress(10,True,3)],a,95,10,240).decode)

    def test_earliest_cohort_and_native(self):
        a=[Offer(0,120)]
        s=[Progress(0,True,2),Progress(0,True,4)]
        v=finish(0,s,a,95,10,240)
        self.assertEqual((v.decode,v.risk_gap,v.risk_first),(True,1,0))
        self.assertFalse(finish(0,s,a,95,10,240,can_yield=False).decode)
        self.assertFalse(finish(0,s,a,95,None,240).decode)

if __name__=='__main__':
    unittest.main(verbosity=2)
