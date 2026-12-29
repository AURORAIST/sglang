import unittest,copy
from trace263 import Trace263
route = Trace263.route
verify_states = Trace263.verify_states
class Contract(unittest.TestCase):
    def test_native(self):
        for roles in ['','U','CQQ','QC','QCC','S','CC']:
            self.assertEqual(route('guard2_target',roles,True),'fallback')
        for mode in ['guard1_target','guard4_target',None,'probe_eager','unknown']:
            self.assertEqual(route(mode,'C',True),'reference')
            self.assertEqual(route(mode,'Q',True),'reference')
    def test_proof(self):
        for mode in ['guard2_target','guard3_target','probe_graph']:
            self.assertEqual(route(mode,'C',False),'fallback')
            self.assertEqual(route(mode,'C',True),'commit')
            self.assertEqual(route(mode,'QQ',True),'query')
    def test_missing(self):
        a=dict(tx={'h':dict(publish=[21,22],retired=True)},states=[[2,64,'abc']],overflow=0)
        b=copy.deepcopy(a)
        self.assertEqual(verify_states(a,b),[])
        b['states'][0][2]='xyz'
        self.assertEqual(verify_states(a,b),[0])
        b['tx']['h']['retired']=False
        with self.assertRaises(AssertionError):verify_states(a,b)
        b['tx']['h']['retired']=True;b['overflow']=1
        with self.assertRaises(AssertionError):verify_states(a,b)
if __name__=='__main__':unittest.main(verbosity=2)
