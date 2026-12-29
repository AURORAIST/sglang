"""CPU worker publish boundary with native session close/open and recording allocators."""
from types import SimpleNamespace as NS

import pytest
from probe_native232 import TestProbeNative232 as ProbeNative232
fixture = ProbeNative232.fixture
from sglang.srt.memory.kv.session import open_kv
from sglang.srt.memory.protocol import ReceiptStatus, SessionError
from sglang.srt.memory.runtime.control import WorkerControl
from sglang.srt.memory.runtime.state import StatePool
from sglang.srt.memory.runtime.worker_sessions import WorkerSessions
from sglang.srt.session.session_controller import SessionController


class TestProbePublish252:
    ProbeNative232 = ProbeNative232
    NS = NS
    ReceiptStatus = ReceiptStatus
    SessionController = SessionController
    SessionError = SessionError
    StatePool = StatePool
    WorkerControl = WorkerControl
    WorkerSessions = WorkerSessions
    fixture = fixture
    open_kv = open_kv
    pytest = pytest

    @staticmethod
    def setup_worker():
        s, m, k = TestProbePublish252.fixture([4])
        s.session_controller = TestProbePublish252.SessionController(s.tree_cache)
        TestProbePublish252.open_kv(s, '0')
        w = TestProbePublish252.WorkerSessions(TestProbePublish252.StatePool({0:(2,)}, max_sessions_per_rank=2,
                                     max_inflight_commits_per_rank=1, device='cpu'))
        w.create('0', instance='a')
        w.begin('0', 'tx')
        runtime = TestProbePublish252.NS(worker_sessions=w, kv_sessions={'0'})
        s.tp_worker = TestProbePublish252.NS(model_runner=TestProbePublish252.NS(model=TestProbePublish252.NS(memt_runtime=runtime)))
        c = TestProbePublish252.WorkerControl(s)
        return c, w, m, k, dict(action='publish', session='0', transaction='tx')



    @staticmethod
    @pytest.mark.parametrize('case',['pending','aborted','candidate_lease','published_lease','deferred_lease','wrong_tx'])
    def test_rejected_publish_preserves_native_session(case):
        c,w,m,k,e = TestProbePublish252.setup_worker()
        p=w.pool
        old=p.published('0')
        tx=w.transaction('0','tx')
        if case in ('pending','aborted'):
            tx.receipts['r']=TestProbePublish252.ReceiptStatus(case)
        elif case=='wrong_tx':
            e['transaction']='wrong'
        elif case=='deferred_lease':
            handle=p.allocate('0','published')
            w.deferred_slots['0']=[handle]
            p.pin(handle)
        else:
            p.pin(old if case=='published_lease' else tx.handle)
        before=p.snapshot()
        native=c.scheduler.session_controller.get('0')
        slot=c.scheduler.tree_cache.slots['0']
        with TestProbePublish252.pytest.raises(TestProbePublish252.SessionError):
            c._publish(e)
        assert c.scheduler.session_controller.get('0') is native
        assert c.scheduler.tree_cache.slots['0'] is slot
        assert not k.freed and not m.freed
        assert p.snapshot()==before and p.published('0')==old
        assert w.transaction('0','tx') is tx
        assert e['_kv_reset'] is False



    @staticmethod
    def test_successful_publish_resets_once_and_defers_old_mem():
        c,w,m,k,e=TestProbePublish252.setup_worker()
        tx=w.transaction('0','tx')
        tx.receipts['r']=TestProbePublish252.ReceiptStatus.APPLIED
        old=w.pool.published('0')
        native=c.scheduler.session_controller.get('0')
        c._publish(e)
        assert c.scheduler.session_controller.get('0') is not native
        assert k.freed==[0,1,2,3] and m.freed==[0]
        assert e['_kv_reset'] is True
        assert w.pool.published('0').slot==tx.handle.slot
        assert w.deferred_slots['0']==[old]
        w.release_deferred('0')
        assert w.pool.snapshot()['deferred_slots']==0
        with TestProbePublish252.pytest.raises(TestProbePublish252.SessionError):
            c._publish(e)
        assert e['_kv_reset'] is False
        assert k.freed==[0,1,2,3] and m.freed==[0]




    @staticmethod
    def test_native_inflight_refusal_does_not_promote():
        c,w,m,k,e=TestProbePublish252.setup_worker()
        old=w.pool.published('0')
        native=c.scheduler.session_controller.get('0')
        native._active_streaming_req=TestProbePublish252.NS(rid="busy")
        with TestProbePublish252.pytest.raises(TestProbePublish252.SessionError,match="retirement"):
            c._publish(e)
        assert e['_kv_reset'] is False
        assert c.scheduler.session_controller.get('0') is native
        assert w.pool.published('0')==old and '0' in w.transactions
        assert not m.freed and not k.freed
        native._active_streaming_req=None
        c._publish(e)
        assert e['_kv_reset'] is True
        assert k.freed==[0,1,2,3] and m.freed==[0]



    @staticmethod
    def test_publish_without_retention_does_not_reset():
        c,w,m,k,e=TestProbePublish252.setup_worker()
        c.runtime.kv_sessions.clear()
        native=c.scheduler.session_controller.get('0')
        candidate=w.transaction('0','tx').handle
        c._publish(e)
        assert e['_kv_reset'] is False
        assert w.pool.published('0').slot==candidate.slot
        assert c.scheduler.session_controller.get('0') is native
        assert not m.freed and not k.freed

