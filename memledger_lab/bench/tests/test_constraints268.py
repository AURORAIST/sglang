import unittest
from constraints268 import Constraints268
quadrant = Constraints268.quadrant
severity = Constraints268.severity
bucket = Constraints268.bucket
from focus268 import Focus268
interval = Focus268.interval
from causal268 import Causal268
classify = Causal268.classify
class Critical(unittest.TestCase):
    def test_partition(self):
        self.assertEqual([quadrant(f,g) for f in (120,121) for g in (55,56)],['pass','gap_only','first_only','both'])
        self.assertEqual(severity(122,[55,58,63]),(2,8,2))
    def test_input(self):
        self.assertEqual([interval(v) for v in [128,129,192,193,256,257,384,385]],['1_128','129_192','129_192','193_256','193_256','257_384','257_384','above384'])
        with self.assertRaises(ValueError):interval(0)
    def test_single(self):
        self.assertEqual(bucket('query_eager',dict(roles='QQ',tokens=256)),'query_batch')
        self.assertEqual(bucket('query_eager',dict(roles='Q',tokens=128)),'query_single_short')
        self.assertEqual(bucket('query_eager',dict(roles='Q',tokens=129)),'query_single_long')
        self.assertEqual(bucket('several',None),'several')
    def test_cut(self):
        r=dict(start_ms=2,end_ms=5);t=dict(start_ms=7,end_ms=9)
        self.assertEqual(classify(None,r,t),'no_delivery')
        self.assertEqual(classify(6,r,t),'overlap')
        self.assertEqual(classify(10,r,t),'completed_before')
        self.assertEqual(classify(1,r,t),'started_after')
if __name__=='__main__':unittest.main(verbosity=2)
