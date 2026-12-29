import unittest
from fair265 import Fair265
valid_length = Fair265.valid_length
band = Fair265.band
classify = Fair265.classify
from flow266 import Flow266
state = Flow266.state
gap_label = Flow266.gap_label
from analyze261 import Analyze261
Axis = Analyze261.Axis
class Accounting(unittest.TestCase):
    def test_spans(self):
        self.assertEqual(valid_length(dict(input_tokens=118,cached_tokens=90)),28)
        for n,c in [(3,4),(3,3),(3,None),(3,-1),(3,True)]:
            with self.assertRaises(ValueError):valid_length(dict(input_tokens=n,cached_tokens=c))
        self.assertEqual([band(i) for i in [7,8,64,65,127,128,129]],['below8','original','original','additional','additional','original','above128'])
    def test_no_trade(self):
        d=dict(new_violations=0,delta_first_excess=0,delta_gap_excess=-999,delta_from_plan=-999)
        self.assertEqual(classify(d),'clear')
        self.assertEqual(classify(dict(d,new_violations=1)),'lost_pass')
        self.assertEqual(classify(dict(d,delta_first_excess=.001)),'first_excess')
    def test_first_failure_partition(self):
        d=dict(start_ms=100,first_token_ms=220,gaps_ms=[55])
        self.assertEqual(state(d),'pass')
        self.assertEqual(state(dict(d,gaps_ms=[55,55.01])),'late_gap')
        self.assertEqual(state(dict(d,gaps_ms=[100],first_token_ms=220.01)),'late_first')
    def test_combined(self):
        z=Axis([(0,46_000_000,'commit',0),(47_000_000,56_000_000,'decode',1)])
        self.assertEqual(gap_label(z,0,57_000_000,{0:{'gear':128}},[{'op':'commit'}]),('commit_graph',46.,9.,2.))
if __name__=='__main__':unittest.main(verbosity=2)
