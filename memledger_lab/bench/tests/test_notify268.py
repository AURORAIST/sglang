import sys,asyncio,unittest,time,random
from pathlib import Path
import tempfile
from types import SimpleNamespace
from notify268 import Notify268
Queue = Notify268.Queue
is_capacity = Notify268.is_capacity
paired_delay = Notify268.paired_delay
mount = Notify268.mount
clock = Notify268.clock
def native(n):return min(.05*1.6**n,1)*random.uniform(.5,1.5)
class Test(unittest.IsolatedAsyncioTestCase):
    def test_reason(self):
        for code,act,msg,ok in [(429,'begin','Transaction capacity exhausted',True),(409,'begin','Transaction capacity exhausted',False),(429,'publish','Transaction capacity exhausted',False),(429,'begin','GPU full',False)]:
            self.assertEqual(is_capacity(code,act,msg),ok)
    def test_seed(self):
        state=random.getstate()
        for n in range(8):
            x=paired_delay(native,'s',n);b=min(.05*1.6**n,1)
            self.assertEqual(x,paired_delay(native,'s',n));self.assertTrue(b*.5<=x<=b*1.5)
        self.assertEqual(state,random.getstate())
    async def test_fifo_single(self):
        q=Queue(True);jobs=[asyncio.create_task(q.wait(k,1,.3,True)) for k in ['a','b']]
        await asyncio.sleep(0)
        q.release('owner',clock(),1);q.release('owner',clock(),1)
        await jobs[0];self.assertFalse(jobs[1].done())
        q.release('other',clock(),0);await jobs[1]
        self.assertEqual([r['source'] for r in q.waits],['owner','other'])
    async def test_stale(self):
        q=Queue(True);job=asyncio.create_task(q.wait('a',1,.003,True));await asyncio.sleep(0)
        q.release('aa',1,0);q.release('a',clock(),0);q.release('bb',clock(),2)
        await job;self.assertFalse(q.waits[0]['woke']);self.assertFalse(q.live)
    async def test_cancel(self):
        q=Queue(True);job=asyncio.create_task(q.wait('a',1,.3,True));await asyncio.sleep(0)
        job.cancel()
        with self.assertRaises(asyncio.CancelledError):await job
        self.assertFalse(q.live)
    async def test_other_capacity(self):
        for yes,eligible in [(False,True),(True,False)]:
            q=Queue(yes);job=asyncio.create_task(q.wait('a',1,.003,eligible));await asyncio.sleep(0)
            q.release('xx',clock(),1);await job
            self.assertFalse(q.waits[0]['woke'])
    async def test_client_integration(self):
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
        from client import Client as client
        import types
        class Request:
            def __init__(self,status):self.status=status
            async def __aenter__(self):report('t',self.status,'Transaction capacity exhausted');return self
            async def __aexit__(self,*a):pass
            async def text(self):return 'Transaction capacity exhausted'
            async def json(self):return {'ok':True}
        class HTTP:
            def __init__(self):self.payload=[]
            def post(self,url,json):
                self.payload.append(json)
                return Request(429 if len(self.payload)==1 else 200)
        q=Queue(True);http=HTTP();sess=client.Session(SimpleNamespace(http=http,caps={'epoch':1},url='local'), 'tenant',True)
        original=(client.Session.control,client.asyncio,client.admission_backoff)
        with tempfile.TemporaryDirectory() as d:
            try:
                report=mount(client,q,Path(d),lambda t:t,'a')
                job=asyncio.create_task(sess.control('begin',transaction='t'))
                await asyncio.sleep(0);q.release('p',clock(),1)
                self.assertEqual(await job,{'ok':True})
                self.assertEqual(len(http.payload),2);self.assertEqual(http.payload[0],http.payload[1])
                self.assertTrue(q.waits[0]['woke'])
            finally:
                q.close();client.Session.control,client.asyncio,client.admission_backoff=original
if __name__=='__main__':unittest.main(verbosity=2)
