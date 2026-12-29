import unittest
from front267 import Front267
replay = Front267.replay
at_opening = Front267.at_opening
class Release(unittest.TestCase):
    def test_late_notice(self):
        self.assertEqual(replay([('q',1,3,9)],[(7,'owner')],[(1,4),(6,9)]),[])
        row=replay([('q',1,3,9)],[(4,'owner')],[(1,4),(6,9)])[0]
        self.assertEqual(row[6],6)
    def test_no_repeat(self):
        w=[('p',1,2,8),('q',1,3,7),('p',2,12,18)]
        hits=replay(w,[(4,'a'),(5,'b'),(6,'c'),(15,'c')],[])
        self.assertEqual([(v[1],v[2]) for v in hits],[('p',1),('q',1),('p',2)])
    def test_edge(self):
        self.assertEqual(at_opening(8,[(3,8)]),None)
        self.assertEqual(at_opening(3,[(3,8)]),3)
        self.assertEqual(replay([('p',1,3,8)],[(3,'x'),(6,'p'),(8,'y')],[]),[])
if __name__=='__main__':unittest.main(verbosity=2)
