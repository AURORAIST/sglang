"""Isolated TP1 prefill experiment. Keep native vetoes and one logical publish per transaction."""
import json,os,time,hashlib
from collections import Counter
from functools import wraps
from study260 import Study260 as study260
from trace262 import Trace262
kind = Trace262.kind
from route257 import Route257
key = Route257.key
now=time.monotonic_ns
MODES=('guard1_target','guard2_target','guard3_target','guard4_target')
CHECK=('probe_eager','probe_graph')
study260.MODES=MODES
attach=study260.attach

class Trace263:
    Route257 = Route257
    Trace262 = Trace262
    CHECK = CHECK
    Counter = Counter
    MODES = MODES
    attach = attach
    hashlib = hashlib
    json = json
    key = key
    kind = kind
    now = now
    os = os
    study260 = study260
    time = time
    wraps = wraps

    @staticmethod
    def route(label,roles,enabled):
        if label not in ('probe_graph','guard2_target','guard3_target'):return 'reference'
        if roles and set(roles)=={'Q'}:return 'query'
        if roles=='C' and enabled:return 'commit'
        return 'fallback'


    @staticmethod
    def verify_states(a,b):
        for z in [a,b]:
            assert len(z['states'])>0 and len(z['states'])==len(z['tx'])
            assert all(t['publish'][1]>=t['publish'][0] and t['retired'] for t in z['tx'].values())
            assert not z['overflow']
        assert len(a['states'])==len(b['states'])
        return [i for i,(x,y) in enumerate(zip(a['states'],b['states'])) if x!=y]


    @staticmethod
    def digest(pool,session):
        slot=pool.published(session).slot
        h=Trace263.hashlib.sha256()
        cells=0
        for layer,tensor in sorted(pool.storage.items()):
            buf=tensor[slot].detach().contiguous().cpu().numpy()
            h.update(str((layer,buf.shape,str(buf.dtype))).encode())
            h.update(memoryview(buf).cast('B'));cells+=buf.nbytes
        assert cells>0
        return [len(pool.storage),cells,h.hexdigest()]


    @staticmethod
    def transaction_observers(begin0, publish0, current):
        """Decorate real worker calls without dropping version fences."""
        @wraps(begin0)
        def begin(self, session, transaction, *, base_version=None):
            ctx = current()
            if ctx is None:
                return begin0(self, session, transaction, base_version=base_version)
            state, _ = ctx
            a = Trace263.now()
            n = len(self.transactions)
            result = begin0(self, session, transaction, base_version=base_version)
            state['tx'].setdefault(Trace263.key(transaction), dict(
                lane=Trace263.key(session), begin=[a, Trace263.now()], busy=n, retired=False))
            return result

        @wraps(publish0)
        def publish(self, session, transaction, *, current_version=None):
            ctx = current()
            if ctx is None:
                return publish0(self, session, transaction, current_version=current_version)
            state, label = ctx
            a = Trace263.now()
            result = publish0(self, session, transaction, current_version=current_version)
            row = state['tx'].get(Trace263.key(transaction))
            if row is None:
                # Begin preceded this observation interval. Never synthesize it.
                state['overflow'] += 1
                state['counters']['publish_without_begin'] += 1
            else:
                row['publish'] = [a, Trace263.now()]
            if label in Trace263.CHECK:
                state['states'].append(Trace263.digest(self.pool, session))
            return result
        return begin, publish



    @staticmethod
    def verify_reclaim_guard(planner, startup_guard):
        """Window ablation must preserve the very same L1 policy and its behavior."""
        if (startup_guard is None or planner.reclaim_policy is not startup_guard
                or not startup_guard.pressure_only
                or planner.allow_kv_reclaim(None) or planner.allow_kv_reclaim("decode")
                or not planner.allow_kv_reclaim("no_token")
                or not planner.allow_kv_reclaim("request_rows")):
            raise RuntimeError("KV pressure guard changed during window ablation")



    class ReceiptWindow:
        """Bounded, opt-in TP1 evidence. The original traces and ledgers stay independent."""
        def __init__(self, planner, sessions, run_id, *, capacity=1024, limit=16384):
            if planner.decision_trace is not None or sessions.lifecycle_trace is not None:
                raise RuntimeError("P0 capture would replace an existing trace")
            if type(limit) is not int or limit < 1:
                raise ValueError("invalid P0 event limit")
            self.planner, self.sessions = planner, sessions
            self.decision = planner.configure_decision_trace(run_id=run_id, capacity=capacity)
            try:
                self.lifecycle = sessions.configure_lifecycle_trace(run_id=run_id, capacity=capacity)
            except BaseException:
                planner.decision_trace = None
                raise
            self.limit = limit
            self.closed = False
            self.data = dict(run_id=run_id, domain="tp1", worker=Trace263.os.getpid(),
                             clocks=dict(decision="perf_counter_ns", lifecycle="monotonic_ns"),
                             decision=[], lifecycle=[], dropped={}, capture_intact=False)

        def collect(self, *, final=False):
            if self.closed:
                return self.data
            for name, source in (("decision", self.decision), ("lifecycle", self.lifecycle)):
                rows = source.drain()
                dest = self.data[name]
                remaining = self.limit - len(dest)
                dest.extend(rows[:remaining])
                self.data["dropped"][name+"_ring"] = source.dropped
                overflow = name+"_limit"
                self.data["dropped"][overflow] = self.data["dropped"].get(overflow, 0) + max(0, len(rows)-remaining)
            if final:
                owned = (self.planner.decision_trace is self.decision
                         and self.sessions.lifecycle_trace is self.lifecycle)
                self.data["capture_intact"] = (owned and not any(self.data["dropped"].values())
                    and self.decision.current is None and not self.decision.accepted)
                if self.planner.decision_trace is self.decision:
                    self.planner.decision_trace = None
                if self.sessions.lifecycle_trace is self.lifecycle:
                    self.sessions.lifecycle_trace = None
                self.decision.resource_source = None
                self.closed = True
            return self.data



    @staticmethod
    def install(s,root,*,neutral=False):
        import torch
        from sglang.srt.model_executor.model_runner import ModelRunner
        from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import PrefillCudaGraphRunner as Runner
        from sglang.srt.memory.runtime.executor import MemoryRuntime
        from sglang.srt.memory.runtime.worker_sessions import WorkerSessions
        if not neutral:Trace263.study260.install(s,root)
        full_day=neutral and Trace263.os.getenv('MEMT_LAB_REAL_DAY')=='1'
        if full_day:assert Trace263.os.getenv('MEMT_LAB_SLOT_TEST') is None
        scale=24 if full_day else 1
        design=Trace263.json.loads((root.parent/'g2_design.json').read_text()) if neutral and (root.parent/'g2_design.json').is_file() else {}
        repair=design.get("intervention")=="execution_window"
        startup_window=s.vdq.planner.execution_window if repair else None
        capture = design.get("p0_capture", False)
        if type(capture) is not bool:
            raise ValueError("p0_capture must be boolean")
        receipts = None
        if repair:
            startup_guard = s.vdq.planner.reclaim_policy
            Trace263.verify_reclaim_guard(s.vdq.planner, startup_guard)
            from dataclasses import asdict
            assert startup_window is not None and asdict(startup_window)==design["quanta"]
            assert s.terminal_delivery.inline_retirement and s.vdq.planner.retry_slot_conflict
        label=None;active=False;check=0;enabled=False
        state={};txmap={};events=[]
        sel=None;current=None;prof=None
        if repair and design["quanta"].get("pressure_only"):
            from sglang.srt.memory.kv import session as native_kv
            reclaim=native_kv.reclaim_kv
            def witness(reason,allowed,running,rows):
                if not active:return
                seq=state.get("window274",{}).get("search",[])
                events=state["kv_pressure"]
                if len(events)>=20000:state["overflow"]+=1;return
                events.append([Trace263.now(),reason,allowed,running,rows,seq[-1][0] if seq else None])
            s._memt_pressure_probe=witness
            def prepared_step(ns,hint,chunk,limit):
                if not active:return
                rid,start=hint
                span=chunk.extend_range
                state["prepare_steps"].append([len(state["batches"]),ns,Trace263.key(rid),round(start*1e9),
                    Trace263.key(chunk.rid),span.start,span.end,limit])
            s._memt_prepare_probe=prepared_step
            if "ingress" in design:
                plan=s.vdq.planner
                prior=plan.prepared_at
                queued=s.vdq.on_queued
                def mark_prepared(rid,start,*,enqueued_ns=None):
                    prior(rid,start,enqueued_ns=enqueued_ns)
                    if active:
                        state["rpc_sent"].append([Trace263.key(rid),enqueued_ns])
                        state["preparations"].append([Trace263.key(rid),round(start*1e9),Trace263.now()])
                def mark_queued(req):
                    stamp=Trace263.now()
                    queued(req)
                    if active:
                        state["native_entries"].append([Trace263.key(req.rid),stamp])
                def received(rid,begin,budget,end,done,count,hit):
                    if active:
                        state["receives"].append([Trace263.key(rid),begin,budget,end,done,count,hit,len(state["batches"])])
                plan.prepared_at=mark_prepared
                s.vdq.on_queued=mark_queued
                s._memt_ingress_probe=received

            @wraps(reclaim)
            def observed_reclaim(scheduler,session):
                ret=reclaim(scheduler,session)
                if active and scheduler is s:
                    state["kv_release"].append([Trace263.now(),Trace263.key(session),ret["released_tokens"],len(state["kv_pressure"])])
                return ret
            native_kv.reclaim_kv=observed_reclaim
        def monitor():
            nonlocal label,active,check,state,txmap,events,enabled,receipts
            t=Trace263.now()
            if t<check:return
            check=t+100_000_000
            closing = active and (root/(label+'.snapshot')).exists()
            if receipts is not None:
                evidence = receipts.collect(final=closing)
                if closing:
                    state["p0"] = evidence
                    receipts = None
            if closing:
                active=False
                for p,a,b in events:
                    if a.query() and b.query():p['stream_ms']=a.elapsed_time(b)
                tmp=root/(label+'.batch.tmp')
                tmp.write_text(Trace263.json.dumps(state,separators=(',',':')))
                tmp.replace(root/(label+'.batch.json'));events=[]
            if not active and (root/'mode').exists():
                name=(root/'mode').read_text().strip()
                if name in Trace263.MODES+Trace263.CHECK and label!=name:
                    label=name; enabled=label=='probe_graph' or (root/'write.ok').is_file()
                    state=dict(batches=[],controls=[],choices=[],counters=Trace263.Counter(),overflow=0,tx={},states=[],profile=[],sessions={})
                    txmap={};events=[];active=True
                    if neutral and (full_day or Trace263.os.getenv("MEMT_LAB_SLOT_TEST")=="1"):
                        assert not s.waiting_queue and s.chunked_req is None
                        if full_day:assert label==Trace263.MODES[0]
                        control = label in ("guard2_target","guard3_target")
                        if repair:
                            assert not s.terminal_delivery.pending and not s.terminal_delivery.previous
                            if design["quanta"].get("pressure_only"):
                                state.update(kv_pressure=[],kv_release=[],prepare_steps=[])
                            if "ingress" in design:
                                repeat="receive_retry" in design
                                assert design["ingress"]==([True]*4 if repeat else [False,True,True,False])
                                if repeat:
                                    assert design["receive_retry"]==[False,True,True,False]
                                    state["receive_retry"]=control
                                s.vdq.planner.receive_retry=repeat and control
                                s.vdq.planner.prepared_ingress=repeat or control
                                s.vdq.planner.receive_pending=False
                                state.update(ingress=repeat or control,preparations=[],native_entries=[],receives=[],rpc_sent=[])
                                control=True
                            quanta=design["quanta"] if control else None
                            s.vdq.planner.execution_window=startup_window if control else None
                            assert design["resource_guard"]==[True]*4
                            Trace263.verify_reclaim_guard(s.vdq.planner, startup_guard)
                            state["kv_pressure_only"]=s.vdq.planner.runtime_policy()["kv_pressure_only"]
                            s.terminal_delivery.inline_retirement=control
                            s.terminal_delivery.enabled=control
                            state["execution_window"]=dict(quanta=quanta,inline_retirement=control,guard=control)
                            control=True
                        s.vdq.planner.retry_slot_conflict = control
                        state["retry_slot"]=dict(enabled=control,conflicts=[])
                    if capture and label in Trace263.MODES:
                        receipts = Trace263.ReceiptWindow(s.vdq.planner, s.memory.runtime.worker_sessions,
                                                 f"{root.parent.name}/{root.name}/{label}/{Trace263.os.getpid()}")
                        receipts.decision.resource_source = s
                    (root/(label+'.started')).touch()
        inn=s.process_input_requests
        def inputs(items):
            monitor()
            if not active:return inn(items)
            a=Trace263.now();res=inn(items);b=Trace263.now()
            if items or b-a>=1_000_000:
                if len(state['controls'])<10000*scale:state['controls'].append([a,b,len(items)])
                else:state['overflow']+=1
            return res
        s.process_input_requests=inputs

        WorkerSessions.begin, WorkerSessions.publish = Trace263.transaction_observers(
            WorkerSessions.begin, WorkerSessions.publish,
            lambda: (state, label) if active else None)
        mount=s.memory
        enqueue0=mount._enqueue_merged_commit
        settle0=mount._settle_merged_commit
        def enqueue(rid,payload):
            if not active:return enqueue0(rid,payload)
            session=rid.split('|')[1]
            t=Trace263.key(mount.runtime.worker_sessions.transactions[session].id)
            txmap[rid]=t
            a=Trace263.now();v=enqueue0(rid,payload)
            state['tx'][t].update(enqueue=[a,Trace263.now()],tokens=len(payload))
            return v
        def settle(rid,succeeded):
            t=txmap.get(rid) if active else None
            a=Trace263.now();v=settle0(rid,succeeded)
            if t:
                state['tx'][t].update(settle=[a,Trace263.now()],retired=bool(succeeded))
                txmap.pop(rid)
            return v
        mount._enqueue_merged_commit=enqueue;mount._settle_merged_commit=settle

        can0=Runner.can_run_graph;exe0=Runner.execute
        @wraps(can0)
        def can(self,batch):
            if not active or prof is None:return False
            how=Trace263.route('guard2_target',prof['roles'],True) if neutral else Trace263.route(label,prof['roles'],enabled)
            prof['gate']=how
            # can0 still validates live spans, memory semantics, native limits and padding.
            ok=how in ('query','commit') and can0(self,batch)
            prof['admit']=bool(ok)
            return ok
        @wraps(exe0)
        def exe(self,batch,*args,**kwargs):
            if prof is None:return exe0(self,batch,*args,**kwargs)
            a=Trace263.now();v=exe0(self,batch,*args,**kwargs)
            prof.update(graph_ns=Trace263.now()-a,gear=next(k for k in self.capture_num_tokens if k>=len(batch.input_ids)))
            return v
        Runner.can_run_graph=can;Runner.execute=exe
        forward0=ModelRunner.forward
        layer0=MemoryRuntime.run_layer
        @wraps(forward0)
        def fwd(self,*args,**kwargs):
            if prof is None:return forward0(self,*args,**kwargs)
            a=Trace263.now();c=Trace263.time.thread_time_ns()
            v=forward0(self,*args,**kwargs)
            prof['fwd_ns']+=Trace263.now()-a;prof['cpu_ns']+=Trace263.time.thread_time_ns()-c
            return v
        @wraps(layer0)
        def layer(self,*args,**kwargs):
            if prof is None:return layer0(self,*args,**kwargs)
            a=Trace263.now();v=layer0(self,*args,**kwargs)
            prof['mem_ns']+=Trace263.now()-a;prof['layers']+=1
            return v
        ModelRunner.forward=fwd;MemoryRuntime.run_layer=layer
        select0=s.get_next_batch_to_run;run0=s.run_batch;done0=s.process_batch_result
        observer=None
        if Trace263.os.environ.get('MEMT_LAB_RECEIPTS_274')=='1':
            from native274 import Native274
            Observer = Native274.Observer
            observer=Observer(s,lambda:state if active and label in MODES else None)
        def select(*args,**kwargs):
            nonlocal sel
            if observer is not None:observer.attempt()
            a=Trace263.now();v=select0(*args,**kwargs);sel=a,Trace263.now()
            return v
        def run(batch,*args,**kwargs):
            nonlocal current,prof
            if not active:return run0(batch,*args,**kwargs)
            mode=batch.forward_mode.name;ext='EXTEND' in mode or 'MIXED' in mode
            roles=''.join(Trace263.kind(r.rid,mount._merged_commit) for r in batch.reqs) if ext else ''
            size=batch.extend_num_tokens if ext and type(batch.extend_num_tokens)==int else None
            if ext:
                prof=dict(i=len(state['batches']),roles=roles,owners=[txmap.get(r.rid) for r in batch.reqs],
                     lanes=[Trace263.key(r.rid.split('|')[1]) if '|' in r.rid else None for r in batch.reqs],
                     fwd_ns=0,cpu_ns=0,mem_ns=0,layers=0,stream_ms=None,gear=0,graph_ns=0,gate='unseen',admit=False)
                if len(state['profile'])<2500*scale:
                    a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
                    events.append((prof,a,b));state['profile'].append(prof);a.record()
                else:state['overflow']+=1
            if observer is not None and label in Trace263.MODES:observer.start(batch,roles,len(state['batches']))
            current=[*sel,Trace263.now(),None,None,None,mode,len(batch.reqs),roles,size]
            v=run0(batch,*args,**kwargs);current[3]=Trace263.now()
            if ext and events and events[-1][0] is prof:events[-1][2].record()
            prof=None
            return v
        def done(batch,result,*args,**kwargs):
            nonlocal current
            if current is None:return done0(batch,result,*args,**kwargs)
            current[4]=Trace263.now();v=done0(batch,result,*args,**kwargs);current[5]=Trace263.now()
            if observer is not None and label in Trace263.MODES:observer.finish(current[4],current[5])
            if len(state['batches'])<12000*scale:state['batches'].append(current)
            else:state['overflow']+=1
            current=None
            return v
        s.get_next_batch_to_run=select;s.run_batch=run;s.process_batch_result=done
        (root/'batch.ready').write_text(str(Trace263.os.getpid()))
        if neutral:return lambda:state if active and label in MODES else None

