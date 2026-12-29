import unittest,sys,os,json,tempfile
from types import SimpleNamespace as O
from unittest.mock import patch
from pathlib import Path
from trace261 import Trace261 as trace261
class Test(unittest.TestCase):
    def test_roles(self):
        self.assertEqual(trace261.kind("m",{"m"}),"C")
        self.assertEqual(trace261.kind("x|query|a",set()),"Q")
        self.assertEqual(trace261.kind("x|commit:4|a",set()),"C")
        self.assertEqual(trace261.kind("a",set()),"U")
    def test_batch_boundaries(self):
        root=Path(self.enterContext(tempfile.TemporaryDirectory()))
        (root/'mode').write_text('guard1_target')
        s=O(memory=O(_merged_commit={'internal'}),get_next_batch_to_run=lambda:9,
            run_batch=lambda batch:'v',process_batch_result=lambda b,r:10,process_input_requests=lambda items:11)
        with patch.object(trace261,'setup',lambda s,r:None):
            trace261.install(s,root)
        self.assertEqual(s.process_input_requests(['x']),11)
        batch=O(extend_num_tokens=7,forward_mode=O(name='EXTEND'),reqs=[O(rid='x|query|a',extend_input_len=3),O(rid='internal',extend_input_len=4)])
        self.assertEqual(s.get_next_batch_to_run(),9)
        self.assertEqual(s.run_batch(batch),'v')
        self.assertEqual(s.process_batch_result(batch,1),10)
        (root/'snapshot').touch()
        import time
        time.sleep(.11)
        s.process_input_requests([])
        d=json.loads((root/'batch.json').read_text())
        self.assertFalse(d['overflow'])
        self.assertEqual(len(d['batches']),1)
        self.assertEqual(d['batches'][0][6:],['EXTEND',2,'QC',7])
        self.assertEqual(d['batches'][0][:6],sorted(d['batches'][0][:6]))
        self.assertNotIn('internal',(root/'batch.json').read_text())
if __name__=='__main__':unittest.main(verbosity=2)
