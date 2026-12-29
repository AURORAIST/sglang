import unittest
from action253 import Action253
Running = Action253.Running
from tile253 import Tile253
pick = Tile253.pick

class Tile(unittest.TestCase):
    def plan(self,due=(),live=(),cost=lambda k:90+k*.08,legal=(128,256,512),n=1024):
        return pick(0,n,legal,cost,10,live,[(95,f) for f in due])

    def test_short_final(self):
        self.assertEqual(self.plan(n=63).limit,128)
        self.assertEqual(self.plan(n=513).slices,2)
        self.assertAlmostEqual(self.plan(n=513).work_ms,180+513*.08)

    def test_first_risk(self):
        self.assertEqual(self.plan([120]).limit,256)
        self.assertEqual(self.plan([105]).limit,128)
        self.assertEqual(self.plan([90]).limit,512)
        self.assertEqual(self.plan([]).limit,512)

    def test_unavailable(self):
        self.assertIsNone(self.plan(legal=[]))
        self.assertIsNone(self.plan(cost=lambda k:None))
        self.assertIsNone(self.plan(cost=lambda k:float('nan')))
        self.assertEqual(self.plan(legal=[128]).limit,128)

    def test_protect_atomic_deadline(self):
        self.assertEqual(self.plan(live=[Running(0,True,4)],cost=lambda k:20+.1*k).limit,128)
        self.assertEqual(self.plan(live=[Running(0,False,4)],cost=lambda k:20+.1*k).limit,512)

if __name__=='__main__':unittest.main(verbosity=2)
