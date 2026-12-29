"""Exercise real middleware and SessionService on CPU, with a controlled channel."""
import unittest,sys,os,json,asyncio,tempfile
from types import SimpleNamespace as Obj
from pathlib import Path
from study260 import Study260
pump = Study260.pump
MODES = Study260.MODES
from sglang.srt.memory.runtime import admission
from sglang.srt.memory.runtime.service import Session,SessionService,SessionError,UnknownSessionError
from route257 import Route257
key = Route257.key
if os.environ.get('MEMT_TRACE260'):
    root=Path(os.environ['MEMT_TRACE260'])
else:
    # Exercise the real implementations on private subclasses during test discovery.
    from study260 import Study260
    attach = Study260.attach
    _temp=tempfile.TemporaryDirectory()
    root=Path(_temp.name)
    class LocalService(SessionService):pass
    class LocalMiddleware(admission.MemoryRequestMiddleware):pass
    SessionService=LocalService
    admission=Obj(MemoryRequestMiddleware=LocalMiddleware)
    attach(admission,root)
class Pump(unittest.TestCase):
    def test_fifo_and_bounded(self):
        calls=[]; left={'x'}; inbox=iter([[1,2],[3]])
        def send(batch):
            calls.extend(batch)
            if 3 in batch:left.clear()
        n=pump(left,Obj(poll=lambda *a:1),lambda:next(inbox),send,20,lambda:1)
        self.assertEqual((n,calls,left),(2,[1,2,3],set()))
    def test_no_spin(self):
        self.assertEqual(4,pump({1},Obj(poll=lambda *a:0),None,None,12,lambda:1))
        self.assertEqual(0,pump(set(),None,None,None,12,lambda:1))
    def test_late_poll_does_not_pull(self):
        t=iter([1,12]); self.assertEqual(0,pump({1},Obj(poll=lambda *a:1),None,None,10,lambda:next(t)))
    def test_do_not_drop_across_deadline(self):
        sent=[]; clock=[0]
        def recv():clock[0]=25;return [1]
        pump({1},Obj(poll=lambda *a:1),recv,sent.extend,10,lambda:clock[0])
        self.assertEqual(sent,[1])

class Lease(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.channel_calls=[]
        self.fail=None
        self.open=False
        self.svc=SessionService.__new__(SessionService)
        self.svc.channel=lambda:self
        self.svc.clock=lambda:0
        self.svc._restore_gates={}
        self.svc.epoch='epoch'
        self.svc.tenancy=Obj(enforced=False)
        self.req=Obj(operation='query',rid='public',session='test')
        self.internal=Obj(rid='internal')
        self.middleware=admission.MemoryRequestMiddleware(None,service=self.svc)
        self.s=Session(0,token='lease',expires=1,busy=True,retain_kv=True,active_query='public',active_internal='internal',pending_input=[1])
        self.svc.sessions={'test':self.s}
        (root/'mode').write_text(MODES[1])
    async def call(self,rank,action,**kw):
        self.channel_calls.append((action,kw))
        if action=='status':return {'kv':{'resident':True,'inflight':False}}
        if action=='abort':return {'status':'aborted'}
        if kw.get('request_id'):
            return {'status':'idle','_kv259':{'kv':{'resident':True,'inflight':False}},'_probe259':[]}
        if self.fail:raise self.fail
        return {'status':'open' if self.open else 'idle','transaction':'tx','_release260':[0,1,2,[],False,None]}
    async def finish(self):
        await self.middleware._finish(self.req,self.internal,self.s,success=True,result={'output_ids':[2]})
    async def release(self,lease='lease'):
        return await self.svc.control({'action':'release','session':'test','epoch':'epoch','lease':lease})
    async def test_real_middleware_and_two_fences(self):
        await self.finish()
        self.assertEqual(self.s.context_ids,[1,2])
        reply=await self.release()
        self.assertNotIn('_release260',reply)
        self.assertIsNone(self.s.token)
        self.assertEqual([a for a,k in self.channel_calls],['fence','fence'])
        self.assertEqual(self.channel_calls[1][1].get('release260'),key('internal'))
        self.assertNotIn('request_id',self.channel_calls[1][1])
    async def test_wrong_lease_busy_and_duplicate(self):
        with self.assertRaises(SessionError):await self.release()
        await self.finish()
        with self.assertRaises(SessionError):await self.release('other')
        self.assertEqual(self.s.token,'lease')
        await self.release()
        with self.assertRaises(SessionError):await self.release()
    async def test_lost_ack_and_retry(self):
        await self.finish();self.fail=TimeoutError()
        with self.assertRaises(TimeoutError):await self.release()
        self.assertEqual(self.s.token,'lease');self.assertTrue(self.s.uncertain)
        self.fail=None;await self.release()
        self.assertIsNone(self.s.token);self.assertFalse(self.s.uncertain)
        self.assertNotIn('release260',self.channel_calls[-1][1])
    async def test_open_transaction(self):
        await self.finish();self.open=True
        self.assertEqual((await self.release())['status'],'aborted')
        self.assertEqual(self.channel_calls[-1][0],'abort')
    async def test_ordinary_failure_preserves_session(self):
        await self.finish();self.fail=SessionError('retry')
        with self.assertRaises(SessionError):await self.release()
        self.assertIs(self.svc.sessions['test'],self.s);self.assertEqual(self.s.token,'lease')
    async def test_authoritative_unknown(self):
        await self.finish();self.fail=UnknownSessionError('gone')
        with self.assertRaises(UnknownSessionError):await self.release()
        self.assertNotIn('test',self.svc.sessions)
if __name__=='__main__':unittest.main(verbosity=2)
