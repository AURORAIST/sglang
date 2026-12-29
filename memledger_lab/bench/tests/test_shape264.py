import unittest
from shape264 import Shape264
allowed = Shape264.allowed
class ExactTest(unittest.TestCase):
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
