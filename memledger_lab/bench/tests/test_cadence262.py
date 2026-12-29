import unittest,os,json,sys,time,tempfile
from pathlib import Path
from types import SimpleNamespace as O
from unittest.mock import patch
from trace262 import Trace262 as study
class Gate(unittest.TestCase):
    def test_missing(self):
        self.assertEqual(study.decision(set(),{'x'},True,False,False,False),'no_prior')
        self.assertEqual(study.decision({'a'},{'b'},True,False,False,False),'no_survivor')
    def test_continue(self):
        self.assertEqual(study.decision({'a'},{'a'},True,True,False,False),'continue')
    def test_native(self):
        for flags in [(1,0),(0,1),(1,1)]:
            self.assertEqual(study.decision({'a'},{'a'},True,False,*flags),'native')
        self.assertEqual(study.decision({'a'},{'a'},False,False,False,False),'empty')
    def test_yield_or_record(self):
        for arm in ('guard1_target','guard2_target'):
            with tempfile.TemporaryDirectory() as td:
                p=Path(td);(p/'mode').write_text(arm)
                event=[]
                r=O(rid='s|query|1',finished=lambda:False)
                s=O(waiting_queue=[O(rid='f|commit:3|t')],chunked_req=None,enable_hisparse=False,
                  require_mlp_sync=False,dllm_config=None,enable_priority_preemption=False,
                  memory=O(_merged_commit=set()),process_input_requests=lambda x:None,
                  get_new_batch_prefill=lambda b:event.append('native') or 'keep',
                  get_next_batch_to_run=lambda:None,run_batch=lambda b:None,process_batch_result=lambda *x:None)
                with patch.object(study,'setup',lambda *x:None),patch.dict(sys.modules,{'sglang.srt.managers.scheduler':O(NextBatchPlan=O)}):
                    study.install(s,p)
                s.process_input_requests([])
                b=O(reqs=[r],is_prefill_only=False,extend_num_tokens=4,forward_mode=O(name='EXTEND'))
                s.get_next_batch_to_run();self.assertEqual(s.get_new_batch_prefill(b),'keep')
                s.run_batch(b);s.process_batch_result(b,None)
                s.get_next_batch_to_run();x=s.get_new_batch_prefill(b)
                if arm=='guard2_target':
                    self.assertIsNone(x.batch_to_run);self.assertIs(x.running_batch,b)
                    b.forward_mode.name='DECODE'
                else:self.assertEqual(x,'keep')
                s.run_batch(b);s.process_batch_result(b,None)
                s.chunked_req=r
                self.assertEqual(s.get_new_batch_prefill(b),'keep')
                self.assertEqual(len(s.waiting_queue),1)
                (p/(arm+'.snapshot')).touch();time.sleep(.11);s.process_input_requests([])
                z=json.loads((p/(arm+'.batch.json')).read_text())
                self.assertEqual(z['batches'][0][9],4)
                self.assertEqual(z['counters'].get('yield',0),int(arm=='guard2_target'))
                self.assertEqual(z['counters'].get('after_yield_DECODE',0),int(arm=='guard2_target'))
if __name__=='__main__':unittest.main(verbosity=2)
