"""CPU probes of native streaming reclaim. Recording allocators, real slot methods."""
from types import SimpleNamespace as NS
import pytest,torch
from sglang.srt.session.streaming_session import StreamingSession,SessionSlot
from sglang.srt.memory.kv import session as kv

class TestProbeNative232:
    NS = NS
    SessionSlot = SessionSlot
    StreamingSession = StreamingSession
    kv = kv
    pytest = pytest
    torch = torch

    class Recorder:
        def __init__(self):self.freed=[]
        def free(self,x):self.freed.extend(x.tolist())


    @staticmethod
    def fixture(lengths):
        ma,ka=TestProbeNative232.Recorder(),TestProbeNative232.Recorder()
        pool=TestProbeNative232.NS(req_to_token=TestProbeNative232.torch.arange(64).view(4,16),free_slots=[],mamba_allocator=ma)
        cache=TestProbeNative232.StreamingSession(TestProbeNative232.NS(req_to_token_pool=pool,token_to_kv_pool_allocator=ka,page_size=1))
        native={}
        for i,n in enumerate(lengths):
            sid=str(i)
            cache.slots[sid]=TestProbeNative232.SessionSlot(req_pool_idx=i,kv=TestProbeNative232.NS(kv_allocated_len=n),kv_committed_len=n,mamba_pool_idx=TestProbeNative232.torch.tensor(i))
            native[sid]=TestProbeNative232.NS(_inflight=False,req_nodes={},last_active_time=i)
        controller=TestProbeNative232.NS(get=native.get,is_idle=lambda s:not native[s]._inflight)
        return TestProbeNative232.NS(tree_cache=cache,session_controller=controller),ma,ka


    @staticmethod
    def test_pair_once():
        s,m,k=TestProbeNative232.fixture([4])
        assert TestProbeNative232.kv.reclaim_kv(s,'0')['released_tokens']==4
        assert TestProbeNative232.kv.reclaim_kv(s,'0')['released_tokens']==0
        assert m.freed==[0] and k.freed==list(range(4))
        assert s.tree_cache.req_to_token_pool.free_slots==[0]


    @staticmethod
    def test_protected(monkeypatch):
        s,m,k=TestProbeNative232.fixture([4,3,2])
        s.session_controller.get('0')._inflight=True
        with TestProbeNative232.pytest.raises(TestProbeNative232.kv.SessionError):TestProbeNative232.kv.reclaim_kv(s,'0')
        monkeypatch.setattr(TestProbeNative232.kv,'_record_pressure_reclaim',lambda *x:None)
        assert TestProbeNative232.kv.reclaim_idle_for_pressure(s,exclude={'1'})
        assert m.freed==[2] and set(s.tree_cache.slots)=={'0','1'}


    @staticmethod
    def test_zero_kv_side_effect():
        s,m,k=TestProbeNative232.fixture([0])
        ok=TestProbeNative232.kv.reclaim_idle_for_pressure(s)
        assert not ok and m.freed==[0] and not k.freed


    @staticmethod
    def test_zero_then_positive(monkeypatch):
        s,m,k=TestProbeNative232.fixture([0,3])
        observed=[]
        monkeypatch.setattr(TestProbeNative232.kv,'_record_pressure_reclaim',lambda _,sid:observed.append(sid))
        assert TestProbeNative232.kv.reclaim_idle_for_pressure(s)
        assert m.freed==[0,1] and observed==['1']


    @staticmethod
    def test_no_kv_record():
        s,m,k=TestProbeNative232.fixture([0])
        s.tree_cache.slots['0'].kv=None
        assert not TestProbeNative232.kv.reclaim_idle_for_pressure(s) and not m.freed


    @staticmethod
    def test_rebuild_equivalence():
        from sglang.srt.session.session_controller import Session
        s,m,k=TestProbeNative232.fixture([4])
        previous=[11,21,999]
        req=TestProbeNative232.NS(origin_input_ids=previous,origin_input_ids_unpadded=previous,
               output_ids=[32,43],sampling_params=TestProbeNative232.NS(max_new_tokens=2),
               full_untruncated_fill_ids=None,req_pool_idx=0,kv=object(),mamba_pool_idx=0)
        state=s.session_controller.get('0')
        state.req_nodes={'prev':TestProbeNative232.NS(req=req)}
        state.committed_origin_len=2
        state.committed_unpadded_len=2
        TestProbeNative232.kv.reclaim_kv(s,'0')
        assert req.req_pool_idx is None and req.mamba_pool_idx is None and req.kv is None
        ids,unpadded,_=Session._share_token_arrays(state,req,[92,47])
        assert ids==unpadded==[11,21,32,43,92,47]


    @staticmethod
    def test_native_ownership_and_restore(monkeypatch):
        from sglang.srt.memory.runtime import audit
        from sglang.srt.memory.runtime.state import StatePool
        from sglang.srt.memory.runtime.worker_sessions import WorkerSessions
        from sglang.srt.memory.mem.residency import ResidencyManager, MigrationPending
        from sglang.srt.memory.mem.transfer import TransferError
        from sglang.srt.memory.scheduler.lru import LRUPolicy

        s, ma, ka = TestProbeNative232.fixture([4])
        pool = StatePool({0:(3,)}, max_sessions_per_rank=2,
                         max_inflight_commits_per_rank=1, device="cpu")
        w = WorkerSessions(pool)
        r = w.residency = ResidencyManager(w, 64, lambda _: LRUPolicy())
        sid = "0"
        w.create(sid)
        pool.ensure(sid)
        old = pool.published(sid)
        new = pool.promote(sid, old, pool.allocate(sid, "candidate", "t"), "t")
        w.deferred_slots[sid] = [old]
        pool.pin(new)
        monkeypatch.setattr(audit, "ENABLED", True)
        s.memory = TestProbeNative232.NS(runtime=TestProbeNative232.NS(worker_sessions=w))
        view = audit.slot_view(s, s.tree_cache, sid, s.tree_cache.slots[sid])
        assert view["current_published_slot"] == new.slot
        assert view["current_published_generation"] == new.generation
        assert view["lease_refs"] == 1 and view["deferred_lease_refs"] == 0
        assert view["deferred_slots"] == 1 and view["current_published"]
        pool.unpin(new)
        w.release_deferred(sid)
        pool.storage[0][new.slot].fill_(17)
        scheduler = TestProbeNative232.NS(ps=TestProbeNative232.NS(attn_tp_size=1))
        r.migrate(scheduler, sid, "evict", "out")
        host = r.cold[sid]
        before = pool.snapshot()
        copy = r.transfer.copy_host_to_gpu
        def fail(src, dst):
            pool.storage[0][dst.slot].fill_(99)
            raise TransferError("partial", settled=True)
        monkeypatch.setattr(r.transfer, "copy_host_to_gpu", fail)
        with TestProbeNative232.pytest.raises(TestProbeNative232.kv.SessionError):
            r.migrate(scheduler, sid, "restore", "failed")
        assert pool.snapshot() == before and not r.active and r.cold[sid] == host
        assert pool.published(sid) is None and not r.replicas
        assert pool.storage[0].count_nonzero().item() == 0
        monkeypatch.setattr(r.transfer, "copy_host_to_gpu", copy)
        result = r.migrate(scheduler, sid, "restore", "retry")
        restored = pool.published(sid)
        assert pool.storage[0][restored.slot].tolist() == [17]*3
        assert r.replicas[sid][0] == host and sid not in r.cold
        assert r.host.used_slots() == 1
        assert r.migrate(scheduler, sid, "restore", "retry") == result
        assert pool.published(sid) == restored
        assert not ma.freed and not ka.freed
        monkeypatch.setattr(TestProbeNative232.kv, "_record_pressure_reclaim", lambda *a: None)
        decision = {"decision_id":"ownership", "releases":[]}
        assert TestProbeNative232.kv.reclaim_idle_for_pressure(s, decision=decision)
        assert ma.freed == [0] and ka.freed == list(range(4))
        assert pool.published(sid) == restored and r.host.used_slots() == 1
        assert decision["releases"][0]["slot_before"]["current_published_generation"] == restored.generation



    @staticmethod
    @pytest.mark.parametrize("buffer,lazy,expected", [
        (None,False,1),([3,4],False,3),([3,-1],True,2),([-1,-1],True,1)
    ])
    def test_native_slot_audit_matches_single_release(monkeypatch,buffer,lazy,expected):
        from sglang.srt.memory.runtime import audit
        s,m,k=TestProbeNative232.fixture([4])
        cache=s.tree_cache
        cache.req_to_token_pool.enable_mamba_extra_buffer_lazy=lazy
        slot=cache.slots['0']
        if buffer is not None:
            slot.mamba_ping_pong_track_buffer=TestProbeNative232.torch.tensor(buffer)
        monkeypatch.setattr(audit,'ENABLED',True)
        view=audit.slot_view(s,cache,'0',slot)
        assert view['mamba_slots']==cache.session_held_mamba_slots()==expected
        assert not m.freed and not k.freed
        d={'decision_id':'cpu', 'releases':[]}
        monkeypatch.setattr(TestProbeNative232.kv,'_record_pressure_reclaim',lambda *a:None)
        assert TestProbeNative232.kv.reclaim_idle_for_pressure(s,decision=d)
        assert d['releases'][0]['predicted_release']['mamba_slots']==expected
        assert TestProbeNative232.kv.reclaim_kv(s,'0')['released_tokens']==0
        assert m.freed==[0]+[x for x in buffer or [] if x!=-1]
        assert k.freed==list(range(4)) and cache.session_held_mamba_slots()==0



    @staticmethod
    def test_no_mamba_backend(monkeypatch):
        from sglang.srt.memory.runtime import audit
        s,m,k=TestProbeNative232.fixture([4])
        cache=s.tree_cache
        cache.req_to_token_pool.mamba_allocator=None
        cache.slots['0'].mamba_pool_idx=None
        monkeypatch.setattr(audit,'ENABLED',True)
        assert audit.slot_view(s,cache,'0',cache.slots['0'])['mamba_slots']==0
        assert TestProbeNative232.kv.reclaim_kv(s,'0')['released_tokens']==4
        assert not m.freed and len(k.freed)==4



    @staticmethod
    def test_worker_clone_does_not_alias_published_state(monkeypatch):
        from sglang.srt.memory.runtime.state import StatePool
        from sglang.srt.memory.runtime.worker_sessions import WorkerSessions
        monkeypatch.setenv('MEMT_SLOT_POLICY','lazy')
        pool=StatePool({0:(2,)}, max_sessions_per_rank=3,
                       max_inflight_commits_per_rank=1, device='cpu')
        workers=WorkerSessions(pool)
        workers.create('parent',instance='a')
        assert pool.published('parent') is None
        pool.ensure('parent')
        a=pool.published('parent')
        pool.storage[0][a.slot].fill_(17)
        workers.create('child',source='parent',instance='b')
        b=pool.published('child')
        assert a.slot!=b.slot and (a.owner,b.owner)==('parent','child')
        assert pool.storage[0][b.slot].tolist()==[17,17]
        pool.storage[0][b.slot].fill_(99)
        assert pool.storage[0][a.slot].tolist()==[17,17]
        with TestProbeNative232.pytest.raises(TestProbeNative232.kv.SessionError):
            workers.require('parent','b')


