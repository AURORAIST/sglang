import unittest
from shape266 import Shape266
allowed = Shape266.allowed
expanded = Shape266.expanded
class ExactTest(unittest.TestCase):
    def test_plan(self):
        self.assertTrue(all(expanded(v) for v in ('probe_graph','guard2_target','guard3_target')))
        self.assertFalse(any(expanded(v) for v in ('probe_eager','guard1_target','guard4_target',None,'other')))
        for n in range(8,129):
            self.assertTrue(allowed('Q',n,n,range(8,129),True,True))
            self.assertEqual(allowed('C',n,n,range(8,129),True,True),n==128)
            self.assertFalse(allowed('Q',n,n+1,range(8,129),True,True))
    def test_role(self):
        for role in ['','QQ','QC','CC','U','S']:
            self.assertFalse(allowed(role,128,128,[128],True,True))
    def test_padding(self):
        for role in ['Q','C']:
            for a,b in [(127,128),(128,127),(127,127),(0,0)]:
                self.assertFalse(allowed(role,a,b,[128],True,True))
    def test_gates(self):
        self.assertTrue(allowed('C',128,128,[128],True,False))
        self.assertFalse(allowed('C',128,128,[128],False,True))
        self.assertFalse(allowed('C',32,32,[32],True,True))
        self.assertTrue(allowed('Q',33,33,[33,128],False,True))
        self.assertFalse(allowed('Q',33,33,[33],True,False))
if __name__=='__main__':unittest.main(verbosity=2)
