"""Opt-in TP1 study: two RPCs, post-fence observation, or observation with a bounded poll."""
from contextvars import ContextVar
from collections import deque,Counter
from functools import wraps
from time import monotonic_ns as now
import os,json
from route257 import Route257
key = Route257.key
routing = Route257.routing
from target259 import Target259
drain = Target259.drain

MODES=('fixed_poll','fixed_target','natural_target','natural_poll')
class Study259:
    Route257 = Route257
    Target259 = Target259
    ContextVar = ContextVar
    Counter = Counter
    MODES = MODES
    deque = deque
    drain = drain
    json = json
    key = key
    now = now
    os = os
    routing = routing
    wraps = wraps

    @staticmethod
    def phase(root):
        try:
            label=(root/'mode').read_text().strip()
            return label if label in Study259.MODES else None
        except FileNotFoundError:return None


    @staticmethod
    def usable(x):
        if not isinstance(x,dict) or 'kv_recovery' in x or 'migration_id' in x:return False
        kv=x.get('kv')
        return isinstance(kv,dict) and kv.get('inflight') is False and not kv.get('history_lost',False) and type(kv.get('resident'))==bool


    @staticmethod
    def eligible(state,ctx,session,kw):
        return (ctx is not None and ctx['mode'] in Study259.MODES and ctx['ok']
            and ctx['state'] is state and ctx['session']==session and ctx['instance'] is not None
            and ctx['instance']==state.instance and state.active_internal==ctx['rid']
            and not state.uncertain and not state.cancelled_query and state.retain_kv
            and kw.get('outcome')=='completed' and kw.get('request_id')==ctx['rid'])


    @staticmethod
    def consume(ctx,state,session):
        saved=ctx.pop('saved',None)
        if saved is None:return None
        if not Study259.eligible(state,ctx,session,{'outcome':'completed','request_id':ctx['rid']}):return None
        if not Study259.usable(saved):return None
        return saved


    @staticmethod
    def attach(module,root):
        cls=module.MemoryRequestMiddleware
        old=cls._finish
        active=Study259.ContextVar('txn258',default=None)
        records={};installed=set()
        def register(service):
            t=type(service)
            if t in installed:return
            original=t._call
            @wraps(original)
            async def call(self,state,action,session,**kw):
                ctx=active.get()
                if ctx is None:return await original(self,state,action,session,**kw)
                if action=='status':
                    val=Study259.consume(ctx,state,session)
                    if val is not None:
                        ctx['used']=True
                        return val
                if action=='fence':
                    kw['probe259']=ctx['mode']
                    kw['join259']=Study259.eligible(state,ctx,session,kw)
                a=Study259.now()
                val=await original(self,state,action,session,**kw)
                b=Study259.now()
                if action=='fence' and isinstance(val,dict):
                    ctx['trace']=val.pop('_probe259',None)
                    cand=val.pop('_kv259',None)
                    if kw.get('join259') and Study259.usable(cand):ctx['saved']=cand
                ctx['calls'].append([action,a,b])
                return val
            t._call=call;installed.add(t)
        @wraps(old)
        async def timed(self,request,internal,state,*,success,result):
            mode=Study259.phase(root) if request.operation=='query' else None
            if mode is None:return await old(self,request,internal,state,success=success,result=result)
            register(self.service)
            ctx=dict(mode=mode,ok=success,state=state,session=request.session,instance=state.instance,rid=internal.rid,calls=[])
            token=active.set(ctx)
            try:
                a=Study259.now()
                value=await old(self,request,internal,state,success=success,result=result)
                b=Study259.now()
            finally:active.reset(token)
            group=records.setdefault(mode,{})
            k=Study259.key(request.rid)
            if len(group)<164:
                group[k]=dict(a=a,b=b,calls=ctx['calls'],trace=ctx.get('trace'),used=ctx.get('used',False))
                if Study259.os.environ.get('MEMT_LAB_RECEIPTS_274')=='1':
                    group[k]['native_id']=Study259.key(internal.rid)
            dest=root/(mode+'.fences.json')
            if len(group)==164 and not dest.exists():
                with dest.open('x') as f:Study259.json.dump(group,f,separators=(',',':'))
            return value
        cls._finish=timed


    @staticmethod
    def install(s,root):
        from sglang.srt.memory import control
        import zmq
        assert s.ps.attn_tp_size==1 and not s.enable_overlap
        window={}
        recent=Study259.deque(maxlen=64); batches=Study259.deque(maxlen=12)
        outputs={};last={}
        oldstream=type(s.output_streamer)._stream_output_generation
        stream=s.output_streamer
        def output(self,reqs,*args,**kwargs):
            if self is not stream:return oldstream(self,reqs,*args,**kwargs)
            keep=Study259.routing(reqs,s.memory,True)
            q=[(r.rid,len(r.output_ids),r.finished()) for r in keep if '|query|' in r.rid and not r.finished_output and r.output_ids]
            ans=oldstream(self,keep,*args,**kwargs)
            end=Study259.now()
            for rid,n,final in q:
                prev=last.get(rid)
                if final:
                    outputs[rid]=[prev[1] if prev else None,end,n]
                    last.pop(rid,None)
                    recent.append(rid)
                elif not prev or n!=prev[0]:last[rid]=(n,end)
            return ans
        type(stream)._stream_output_generation=output
        before=s.run_batch;after=s.process_batch_result
        def run(batch,*a,**kw):
            batches.append([Study259.now(),None,str(batch.forward_mode.name),len(batch.reqs)])
            return before(batch,*a,**kw)
        def process(batch,result,*a,**kw):
            recent.clear()
            value=after(batch,result,*a,**kw)
            end=Study259.now()
            if batches:batches[-1][1]=end
            if recent:
                mode=Study259.phase(root);a0=Study259.now()
                if mode and mode.endswith('_poll'):
                    sock=s.request_receiver.recv_from_tokenizer
                    if sock is not None:sock.poll(timeout=2,flags=zmq.POLLIN)
                b0=Study259.now()
                for rid in recent:
                    if rid in outputs:outputs[rid].extend([a0,b0])
                if mode and mode.endswith('_target'):
                    window.update(ids=set(recent),start=a0)
            return value
        receiver=s.request_receiver
        rt=type(receiver); receive=rt.recv_requests
        @wraps(receive)
        def receive_more(self,*args,**kwargs):
            items=receive(self,*args,**kwargs)
            if self is not receiver or not window:return items
            ids=window.pop('ids'); start=window.pop('start')
            items,left,n=Study259.drain(lambda:receive(self,*args,**kwargs),self.recv_from_tokenizer,
                               items,ids,control.control_prefix(),start+2000000)
            end=Study259.now()
            for rid in ids:
                if rid in outputs:outputs[rid][-1]=end
            return items
        rt.recv_requests=receive_more
        s.run_batch=run;s.process_batch_result=process
        original=control._run_control
        @wraps(original)
        def handle(scheduler,envelope,result,recv_req=None):
            if scheduler is not s or envelope.get('action')!='fence' or not envelope.get('probe259'):
                return original(scheduler,envelope,result,recv_req)
            t=Study259.now();enq=envelope['enqueued_ns'];rid=envelope.get('request_id')
            spans=[v[:] for v in batches if v[1] and v[1]>enq and v[0]<t]
            deferred=original(scheduler,envelope,result,recv_req)
            finish=Study259.now()
            if result.get('ok') and isinstance(result.get('result'),dict):
                value=result['result']
                if envelope.get('join259'):
                    status=dict(action='status',session=envelope['session'],instance=envelope['instance'])
                    try:
                        v=control.execute_control(s,status)
                        if Study259.usable(v):value['_kv259']=v
                    except (RuntimeError,ValueError,OSError):pass
                value['_probe259']=[enq,t,finish,Study259.now(),spans,outputs.pop(rid,None)]
            return deferred
        control._run_control=handle
        (root/'rank.ready').write_text(str(Study259.os.getpid()))

