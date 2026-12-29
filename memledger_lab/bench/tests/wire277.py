"""Lab-only public-to-native receipt bridge. No changes to service return values."""
import json,os,time,hashlib,inspect
from functools import wraps
from pathlib import Path
from route257 import Route257
key = Route257.key

now=time.monotonic_ns
class Wire277:
    Route257 = Route257
    Path = Path
    hashlib = hashlib
    inspect = inspect
    json = json
    key = key
    now = now
    os = os
    time = time
    wraps = wraps

    @staticmethod
    def attach(module,root):
        if Wire277.os.getenv('MEMT_LAB_281')=='arrival':
            from arrival281 import Arrival281
            arrival = Arrival281.attach
            arrival(module)
        cls=module.MemoryRequestMiddleware
        original=cls._finish
        @wraps(original)
        async def finish(self,request,internal,state,*,success,result):
            if request.operation!='query' or not (root/'mode').is_file():
                return await original(self,request,internal,state,success=success,result=result)
            mode=(root/'mode').read_text().strip()
            if mode not in ('guard1_target','guard2_target','guard3_target','guard4_target'):
                return await original(self,request,internal,state,success=success,result=result)
            detail=Wire277.os.getenv('MEMT_LAB_278')=='receipt'
            if detail:
                from detail278 import Detail278
                begin = Detail278.begin
                calls = Detail278.calls
                controls,token=begin(self.service)
            service_clock=None
            service_window = [getattr(state, field, None) for field in
                              ("arrival_ns", "started_ns", "admitted_ns")] if detail else None
            if Wire277.os.getenv('MEMT_LAB_281')=='arrival':
                service_clock=[state.arrival_ns,state.started_ns,state.admitted_ns]
            entry=Wire277.now();ok=False
            try:
                v=await original(self,request,internal,state,success=success,result=result)
                ok=True
                return v
            finally:
                end=Wire277.now()
                item=dict(public=Wire277.key(request.rid),native=Wire277.key(internal.rid),lane=Wire277.key(request.session),
                          instance=Wire277.key(str(state.instance)),start=entry,end=end,success=bool(success and ok))
                if detail:
                    calls.reset(token)
                    item['controls']=controls
                    item['service_window'] = service_window
                    if service_clock is not None:item['clock281']=service_clock
                with (root/(mode+'.finish.jsonl')).open('a') as f:
                    print(Wire277.json.dumps(item,separators=(',',':')),file=f)
        cls._finish=finish



    @staticmethod
    def activate(s,root):
        from trace263 import Trace263 as trace263
        from sglang.srt.memory.scheduler import vdq,service_plan
        from sglang.srt.memory import params,mount,system
        from sglang.srt.managers import schedule_batch,schedule_policy,scheduler
        from sglang.srt.memory.runtime import service,worker_sessions,executor,features,admission,control,http
        from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import PrefillCudaGraphRunner as Runner
        from sglang.srt.memory.runtime.prefill_graph import live_prefill_tokens
        assert s.ps.attn_tp_size==1 and not s.enable_overlap and s.vdq is not None and s.vdq.guard is s.fair_guard
        assert s.vdq.params.objective=='tail' and s.vdq.params.slo_profile=='off'
        assert (s.vdq.params.ttft_ms,s.vdq.params.gap_ms)==(None,None)
        assert s.terminal_delivery is not None
        assert s.server_args.chunked_prefill_size==-1 or s.server_args.chunked_prefill_size is None
        mods=[scheduler,schedule_batch,schedule_policy,params,mount,system,vdq,service_plan,service,worker_sessions,executor,features,admission,control,http]
        from sglang.srt.memory.scheduler import fair_guard
        mods.append(fair_guard)
        expected=Wire277.Path(__file__).resolve().parents[4]/'sglang-0.5.16/python'
        assert all(Wire277.Path(m.__file__).resolve().is_relative_to(expected.resolve()) for m in mods)
        info={m.__name__:Wire277.hashlib.sha256(Wire277.Path(m.__file__).read_bytes()).hexdigest() for m in mods}
        (root/'loaded.json').write_text(Wire277.json.dumps(dict(pid=Wire277.os.getpid(),modules=info,page=s.page_size,import_root=str(expected),objective='tail',thresholds=None,
           startup_policy=s.vdq.planner.runtime_policy(),alignment=s.truncation_align_size,
           backend=s.server_args.attention_backend,deterministic=bool(s.server_args.enable_deterministic_inference),
           chunk=s.server_args.chunked_prefill_size,weighted=bool(s.vdq.params.tenant_weights),tp=s.ps.attn_tp_size)))
        # Only this new interpreter uses the neutral tracing path. No historical retirement,
        # notification, polling, shape-arm toggles or transaction rewrites are installed.
        current=trace263.install(s,root,neutral=True)
        if Wire277.os.getenv('MEMT_LAB_278')=='receipt':
            from detail278 import Detail278
            install = Detail278.install
            install(s,current)
            if Wire277.os.getenv('MEMT_LAB_280')=='terminal':
                from terminal280 import Terminal280
                handoff = Terminal280.install
                earlier=Wire277.os.getenv('MEMT_LAB_281')=='arrival'
                handoff(s,root,current,always=earlier or Wire277.os.getenv("MEMT_LAB_SLOT_TEST")=="1")
                if earlier:
                    from arrival281 import Arrival281
                    observe_arrival = Arrival281.install
                    observe_arrival(s,root,current)
                    if (root.parent/'preview286.json').is_file():
                        from preview286 import Preview286
                        install_preview = Preview286.install
                        install_preview(s,current)
        native=Runner.can_run_graph
        from shape266 import Shape266
        allowed = Shape266.allowed
        @wraps(native)
        def exact(self,batch):
            if len(batch.rids or [])!=1:return False
            r=batch.rids[0]
            role='C' if r in s.memory._merged_commit else 'Q' if '|query|' in r else '?'
            try:n=live_prefill_tokens(batch)
            except ValueError:return False
            if not allowed(role,n,len(batch.input_ids),self.capture_num_tokens,True,True):return False
            return native(self,batch)
        Runner.can_run_graph=exact
        (root/'rank.ready').write_text(str(Wire277.os.getpid()))

