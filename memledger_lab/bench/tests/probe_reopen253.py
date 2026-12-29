"""Failure between native close and reopen. No allocation emulation beyond recorders."""
from types import SimpleNamespace as NS
import pytest
from probe_publish252 import TestProbePublish252 as ProbePublish252
setup_worker = ProbePublish252.setup_worker
from sglang.srt.memory.runtime.control import WorkerControl
from sglang.srt.memory.protocol import SessionError
from sglang.srt.memory.kv.session import open_kv


class TestProbeReopen253:
    ProbePublish252 = ProbePublish252
    NS = NS
    SessionError = SessionError
    WorkerControl = WorkerControl
    open_kv = open_kv
    pytest = pytest
    setup_worker = setup_worker

    @staticmethod
    def failed_open(action='publish', failures=1):
        c,w,m,k,e=TestProbeReopen253.setup_worker()
        e.update(action=action,instance='a')
        if action!='publish':
            e.pop('transaction')
            w.abort('0','tx')
        if action=='memory_read': e['enabled']=False
        controller=c.scheduler.session_controller
        old=controller.get('0')
        old.req_nodes['prev']=TestProbeReopen253.NS(req=TestProbeReopen253.NS(session=old,multimodal_inputs=None))
        log=[]
        def opened(sid):
            log.append('open')
            if log.count('open')<=failures:
                raise RuntimeError('injected observer failure')
        controller.on_session_opened=opened
        controller.on_session_closed=lambda sid:log.append('close')
        original=w.pool.published('0')
        with TestProbeReopen253.pytest.raises(TestProbeReopen253.SessionError):
            c.dispatch(dict(e))
        assert controller.get('0') is None
        assert w.pool.published('0')==original
        assert log==['close','open'] and m.freed==[0] and k.freed==list(range(4))
        return TestProbeReopen253.WorkerControl(c.scheduler),w,m,k,e,log



    @staticmethod
    @pytest.mark.parametrize('action',['publish','kv_reset','reset','memory_read'])
    def test_retry_resumes_only_open(action):
        c,w,m,k,e,log=TestProbeReopen253.failed_open(action)
        c.dispatch(dict(e))
        assert log==['close','open','open']
        assert not c.scheduler.session_controller.get('0').req_nodes
        assert m.freed==[0] and k.freed==list(range(4))
        assert 'kv_recovery' not in c.dispatch(dict(action='status',session='0'))
        if action=='publish':
            assert '0' not in w.transactions and len(w.deferred_slots['0'])==1
        if action=='memory_read':assert w.memory_read['0'] is False



    @staticmethod
    def test_repeated_failure_and_conflicts():
        c,w,m,k,e,log=TestProbeReopen253.failed_open(failures=2)
        status=c.dispatch(dict(action='status',session='0'))
        assert status['kv_recovery']=='reopen_required'
        assert status['transaction']=='tx'
        for change in [dict(transaction='wrong'),dict(instance='b'),dict(action='kv_reset'),
                       dict(action='begin'),dict(memory_read=False)]:
            with TestProbeReopen253.pytest.raises(TestProbeReopen253.SessionError):c.dispatch({**e,**change})
        assert log==['close','open']
        with TestProbeReopen253.pytest.raises(TestProbeReopen253.SessionError):c.dispatch(dict(e))
        assert c.scheduler.session_controller.get('0') is None
        c.dispatch(dict(e))
        assert log==['close','open','open','open'] and m.freed==[0]



    @staticmethod
    def test_close_abandons_pending_reopen():
        c,w,m,k,e,log=TestProbeReopen253.failed_open()
        c.dispatch(dict(action='close',session='0',instance='a'))
        assert not w.contains('0') and '0' not in c.runtime.kv_sessions
        assert not w.pending_kv_reopen and log==['close','open']
        assert w.pool.free_slots==3



    @staticmethod
    def test_foreign_same_name_is_not_closed():
        c,w,m,k,e,log=TestProbeReopen253.failed_open()
        TestProbeReopen253.open_kv(c.scheduler,'0')
        other=c.scheduler.session_controller.get('0')
        for action in ('publish','close'):
            with TestProbeReopen253.pytest.raises(TestProbeReopen253.SessionError):
                c.dispatch({**e,'action':action})
        assert c.scheduler.session_controller.get('0') is other
        assert log==['close','open','open'] and m.freed==[0]




    @staticmethod
    def test_service_recovery_can_abort_matching_transaction():
        import asyncio
        from sglang.srt.memory.runtime.service import SessionService, Session
        c,w,m,k,e,log=TestProbeReopen253.failed_open()
        original=w.pool.published('0')
        with TestProbeReopen253.pytest.raises(TestProbeReopen253.SessionError):
            c.dispatch(dict(action='abort',session='0',instance='a',transaction='bad'))
        class Channel:
            async def call(self,rank,action,**payload):
                return c.dispatch(dict(action=action,**payload))
        service=SessionService.__new__(SessionService)
        service.channel=Channel
        state=Session(rank=0,instance='a',uncertain=True,retain_kv=True)
        result=asyncio.run(service._recover(state,'0'))
        assert result['status']=='aborted' and not state.uncertain
        assert result['native_history_lost'] is True
        assert w.pool.published('0')==original and not w.transactions
        assert not w.pending_kv_reopen and log==['close','open','open']
        assert not c.scheduler.session_controller.get('0').req_nodes



    @staticmethod
    def test_mount_callbacks_announce_only_after_retry():
        from sglang.srt.memory.mount import SessionMemory
        c,w,m,k,e=TestProbeReopen253.setup_worker()
        s=c.scheduler
        s.server_args=TestProbeReopen253.NS(enable_streaming_session=True)
        memory=s.memory=SessionMemory(s,c.runtime)
        memory._adopt('0')
        s.session_controller.on_session_closed=memory.on_native_closed
        def fail(sid):
            raise RuntimeError("observer rejected open")
        s.session_controller.on_session_opened=fail
        def run():
            env=dict(e,instance='a')
            memory.before_control(env)
            ok=False
            try:
                c.dispatch(env)
                ok=True
            finally:
                memory.after_control(env,ok)
        with TestProbeReopen253.pytest.raises(TestProbeReopen253.SessionError):run()
        assert memory.version('0')==0 and w.contains('0')
        assert not memory.can_evict('0')
        assert '0' not in memory.invalidation_pending
        s.session_controller.on_session_opened=memory.on_native_opened
        run()
        assert memory.version('0')==1 and s.tree_cache.memory_versions['0']==1
        assert '0' in memory.invalidation_pending and not w.pending_kv_reopen
        assert k.freed==list(range(4)) and m.freed==[0]

