import unittest, gc, json, tempfile, ast
from types import SimpleNamespace as Obj
from pathlib import Path
from audit_pause256 import AuditPause256
clusters = AuditPause256.clusters
intersects = AuditPause256.intersects
from probe256 import Probe256
Recorder = Probe256.Recorder
observe = Probe256.observe

class Fake:
    def __init__(self):
        self.request_receiver = Obj(recv_requests=lambda: [])
    def process_input_requests(self, reqs): pass
    def get_next_batch_to_run(self, **kw): return kw
    def run_batch(self,batch):
        batch.forward_iter=7
        return batch
    def process_batch_result(self,batch,result):
        raise RuntimeError('original')

class Tests(unittest.TestCase):
    def test_chains(self):
        a=[(0,4),(3,7),(6,10)]
        self.assertEqual([len(g) for g in clusters(a)],[2,1])
        self.assertEqual(len(clusters(a,False)),1)
    def test_endpoints(self):
        self.assertFalse(intersects(0,1,1,2))
        self.assertEqual(len(clusters([(0,1),(1,2)])),2)
    def test_class_and_instance_restored(self):
        f=Fake()
        orig=f.request_receiver.recv_requests
        old=list(gc.callbacks)
        r=Recorder(1)
        with self.assertRaisesRegex(RuntimeError,'original'):
            with observe(f,r):
                self.assertEqual(f.request_receiver.recv_requests(),[])
                batch=Obj(forward_mode=Obj(name='DECODE'))
                self.assertIs(f.run_batch(batch=batch),batch)
                f.process_batch_result(batch,None)
        self.assertIs(f.request_receiver.recv_requests,orig)
        self.assertNotIn('run_batch',vars(f))
        self.assertEqual(old,gc.callbacks)
        self.assertEqual(r.triggers[-1]['event'][4:],(7,'DECODE',True))
        self.assertEqual(r.errors,0)
    def test_partial_setup(self):
        f=Fake()
        orig=f.request_receiver.recv_requests
        broken=Obj(request_receiver=f.request_receiver)
        with self.assertRaises(AttributeError):
            with observe(broken,Recorder(0)): pass
        self.assertIs(orig,f.request_receiver.recv_requests)
    def test_stall_and_idle(self):
        r=Recorder(0)
        r.record('run',0,249999999,1)
        self.assertEqual(r.total,0)
        r.record('run',250000000,500000000,2)
        r.record('result',931000000,931000002,2)
        self.assertEqual([w['outside_ns'] for w in r.triggers],[1,431000000])
        self.assertEqual(r.triggers[0]['after'][0][0],'result')
    def test_gc(self):
        t=iter([0,1,1000,431001000])
        r=Recorder(0,clock=lambda:next(t))
        r.gc_event('start',{})
        r.gc_event('stop',{'generation':2})
        self.assertEqual(r.collections[0],(1000,431001000,2))
    def test_budget_and_exclusive(self):
        r=Recorder(0)
        for i in range(3000):
            r.record('process_batch_result',i*431000000,(i+1)*431000000,5)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'sample.json'
            size=r.dump(p)
            data=json.loads(p.read_bytes())
            self.assertEqual(data['overwritten'],2968)
            self.assertEqual(len(data['windows']),32)
            self.assertLess(size,524288)
            with self.assertRaises(FileExistsError):r.dump(p)
            print('stress bytes',size)
    def test_observer_error(self):
        r=Recorder(0)
        f=Fake()
        def broken(*a,**kw):raise ValueError()
        r.record=broken
        with observe(f,r):
            self.assertEqual(f.get_next_batch_to_run(k=1),{'k':1})
        self.assertEqual(r.errors,1)
    def test_slot_receiver(self):
        class Receiver:
            __slots__=()
            def recv_requests(self): return [42]
        class Derived(Receiver):
            __slots__=()
        f=Fake()
        f.request_receiver=Derived()
        other=Derived()
        rec=Recorder(0)
        with observe(f,rec):
            self.assertEqual(other.recv_requests(),[42])
            self.assertFalse(rec.history)
            self.assertEqual(f.request_receiver.recv_requests(),[42])
            self.assertEqual(len(rec.history),1)
        self.assertNotIn('recv_requests',vars(Derived))
    def test_runtime_source(self):
        f=Path(__file__).resolve().parents[4]/'sglang-0.5.16/python/sglang/srt/managers/scheduler.py'
        src=f.read_text()
        tree=ast.parse(src)
        sched=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Scheduler')
        for n in ('event_loop_normal','event_loop_overlap'):
            fn=next(m for m in sched.body if getattr(m,'name','')==n)
            attrs={x.attr for x in ast.walk(fn) if isinstance(x,ast.Attribute)}
            self.assertFalse({'recv_requests','process_input_requests','get_next_batch_to_run',
                              'run_batch','process_batch_result'}-attrs)
        self.assertIn('batch.forward_iter = self.forward_ct',src)

if __name__=='__main__':unittest.main(verbosity=2)
