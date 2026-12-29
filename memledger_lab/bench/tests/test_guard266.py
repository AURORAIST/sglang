import unittest
from guard266 import Guard266
screen = Guard266.screen
direction = Guard266.direction
class GuardCheck(unittest.TestCase):
    def test_closed_intervals(self):
        self.assertEqual(direction([1,2],[2,3]),'overlap')
        self.assertEqual(direction([2,1],[2.1,3]),'worse')
        self.assertEqual(direction([2,3],[1.9,1]),'better')
    def test_unknown(self):
        self.assertEqual(screen({'prior':'better'}),'unverified')
        for x in [[],[None],[-1],[False],[float('nan')],[float('inf')]]:
            self.assertEqual(direction([5],x),'unknown')
    def test_predecessor(self):
        d=dict(own='better',prior='worse',planned='worse')
        self.assertEqual(screen(d),'inherited_reversal')
        self.assertEqual(screen(dict(d,prior='overlap')),'other_reversal')
        self.assertEqual(screen(dict(d,planned='better',gap='worse')),'hold')
        self.assertEqual(screen(dict(d,planned='better',prior='overlap')),'no_separation')
if __name__=='__main__':unittest.main(verbosity=2)
