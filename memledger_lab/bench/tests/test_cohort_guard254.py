import unittest
from cohort254 import Cohort254
Head = Cohort254.Head
Stream = Cohort254.Stream
Selection = Cohort254.Selection
select = Cohort254.select
class Cohort(unittest.TestCase):
 def test_first_beats_commit(self):
  q=Head('a',0,520,95); c=Head('b',0,900,110,'commit')
  self.assertEqual(select(0,[q,c],[],decode_ms=10,commit_ms=110).kind,'query')
 def test_decode_beats_query_when_gap_due(self):
  q=Head('a',0,900,95); s=Stream('b',-260,350)
  self.assertEqual(select(0,[q], [s],decode_ms=10,commit_ms=110).kind,'decode')
 def test_query_cohort(self):
  q=Head('a',0,900,95)
  self.assertEqual(select(0,[q],[],decode_ms=10,commit_ms=110).reason,'query-cohort')
 def test_invalid_and_commit(self):
  self.assertEqual(select(0,[],[],decode_ms=0,commit_ms=110).reason,'invalid-clock-or-cost')
  c=Head('b',0,900,110,'commit')
  self.assertEqual(select(0,[c],[],decode_ms=10,commit_ms=110).kind,'commit')
if __name__=='__main__':unittest.main(verbosity=2)
