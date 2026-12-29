import unittest
from types import SimpleNamespace as Obj
from study258 import Study258
eligible = Study258.eligible
usable = Study258.usable
consume = Study258.consume
class Tests(unittest.TestCase):
    def setUp(self):
        self.s=Obj(instance='instance',active_internal='query',uncertain=False,cancelled_query=None,retain_kv=True)
        self.k=dict(request_id='query',outcome='completed')
        self.v=dict(kv=dict(inflight=False,resident=True))
        self.c=dict(mode='joined',state=self.s,instance='instance',ok=True,session='session',rid='query',saved=self.v)
    def test_nominal_once(self):
        self.assertTrue(eligible(self.s,self.c,'session',self.k))
        self.assertIs(consume(self.c,self.s,'session'),self.v)
        self.assertIsNone(consume(self.c,self.s,'session'))
    def test_other_session(self):
        self.assertIsNone(consume(self.c,self.s,'other'))
    def test_instance_changed(self):
        self.s.instance='different'
        self.assertIsNone(consume(self.c,self.s,'session'))
    def test_request_changed(self):
        self.s.active_internal='other'
        self.assertIsNone(consume(self.c,self.s,'session'))
    def test_failure(self):
        for key,bad in [('cancelled_query','query'),('uncertain',True),('retain_kv',False)]:
            with self.subTest(key=key):
                self.setUp();setattr(self.s,key,bad)
                self.assertIsNone(consume(self.c,self.s,'session'))
    def test_snapshot(self):
        for x in [None,{},dict(kv={}),dict(kv=dict(inflight=True,resident=False)),
                  dict(kv=dict(inflight=False,resident=False,history_lost=True)),dict(**self.v,migration_id='m'),
                  dict(**self.v,kv_recovery='reopen_required')]:
            self.assertFalse(usable(x))
    def test_aborted(self):
        self.k['outcome']='aborted'
        self.assertFalse(eligible(self.s,self.c,'session',self.k))
    def test_baseline(self):
        self.c['mode']='base'
        self.assertFalse(eligible(self.s,self.c,'session',self.k))
    def test_changed_object(self):
        self.assertIsNone(consume(self.c,Obj(**vars(self.s)),'session'))
    def test_missing(self):
        self.c.pop('saved')
        self.assertIsNone(consume(self.c,self.s,'session'))
if __name__=='__main__':unittest.main(verbosity=2)
