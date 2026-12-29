import asyncio,unittest
from permit267 import Permit267
Gate = Permit267.Gate
decision = Permit267.decision
K = Permit267.K
class Tests(unittest.IsolatedAsyncioTestCase):
    def test_limits(self):
        self.assertEqual(decision({}),'allow')
        self.assertEqual(decision({'t':K}),'allow')
        self.assertEqual(decision({'t':K+1}),'early')
        self.assertEqual(decision({'t':0,'u':0}),'capacity')
    async def test_no_retire_on_zero(self):
        g=Gate(True);await g.enter('a',K+1)
        u=asyncio.create_task(g.enter('b',12));await asyncio.sleep(0)
        self.assertNotIn('b',g.live);g.advance('a',K,1);await u
        v=asyncio.create_task(g.enter('c',100));await asyncio.sleep(0)
        g.advance('a',0,2);await asyncio.sleep(0)
        self.assertFalse(v.done());g.done('a');await v
        self.assertEqual(g.rows['c']['cause'],'ready')
    async def test_cancel(self):
        g=Gate(True);await g.enter('a',K+1)
        b=asyncio.create_task(g.enter('b',10));c=asyncio.create_task(g.enter('c',10))
        await asyncio.sleep(0);b.cancel()
        with self.assertRaises(asyncio.CancelledError):await b
        g.done('a');await c;self.assertEqual(list(g.live),['c'])
    async def test_timeout_and_rollback(self):
        g=Gate(True,0);await g.enter('a',800);await g.enter('b',60)
        self.assertEqual(g.rows['b']['cause'],'native_timeout')
        g.advance('a',32,1);g.advance('a',90,2);await g.enter('c',20)
        self.assertEqual(g.rows['c']['cause'],'degraded')
    async def test_fifo_and_native_failure(self):
        g=Gate(True);await g.enter('a',999)
        jobs=[asyncio.create_task(g.enter(t,900)) for t in ('b','c')]
        await asyncio.sleep(0);g.done('a');await jobs[0]
        self.assertNotIn('c',g.live);g.done('b',False);await jobs[1]
        self.assertEqual(g.rows['c']['cause'],'degraded')
    async def test_reference(self):
        g=Gate(False)
        for t in ('a','b','c'):await g.enter(t,1000)
        self.assertTrue(all(u['cause']=='reference' and not u['steps'] for u in g.rows.values()))
if __name__=='__main__':unittest.main(verbosity=2)
