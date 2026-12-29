import unittest
from wake267 import Wake267
wake_plan = Wake267.wake_plan
from effect267 import Effect267
screen = Effect267.screen
class Wake(unittest.TestCase):
    def test_no_double_count(self):
        out=wake_plan([('b',1,5,20),('a',1,4,20),('a',2,24,27)],[(7,'c'),(10,'d'),(25,'x')])
        self.assertEqual([r[1] for r in out],['a','b'])
        self.assertEqual([r[-1] for r in out],[2,1])
    def test_no_credit_at_edge(self):
        self.assertEqual(wake_plan([('a',1,5,8)],[(5,'b'),(6,'a'),(8,'d')]),[])
    def test_moved(self):
        d=dict(pre_run=-1,intent_to_first=2,planned=-4,next_plan=-1)
        self.assertEqual(screen(d),'moved_before_slot')
        self.assertEqual(screen(dict(d,intent_to_first=-1,planned=1)),'later_completion')
        self.assertEqual(screen(dict(d,intent_to_first=-1,next_plan=1)),'later_successor')
if __name__=='__main__':unittest.main(verbosity=2)
