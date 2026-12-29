"""Lease-fence instrumentation. The experiment never grants, drops or fakes a receipt."""
from contextvars import ContextVar
from collections import deque
from time import monotonic_ns as now
from functools import wraps
import json
from study259 import Study259 as prior
from route257 import Route257
key = Route257.key

MODES=('base1_target','guard1_target','guard2_target','base2_target')

class Study260:
    Route257 = Route257
    ContextVar = ContextVar
    MODES = MODES
    deque = deque
    json = json
    key = key
    now = now
    prior = prior
    wraps = wraps

    @staticmethod
    def pump(wanted, socket, receive, dispatch, deadline, clock=now, cap=4):
        """One absolute budget, no message bypass. A received batch must always be dispatched."""
        n=0
        while wanted and n<cap and clock()<deadline:
            if not socket.poll(1,1):
                if clock()>=deadline:break
                n+=1
                continue
            if clock()>=deadline:break
            more=receive()
            n+=1
            if not more:break
            dispatch(more)
        return n


    @staticmethod
    def attach(module,root):
        Study260.prior.MODES=Study260.MODES
        Study260.prior.attach(module,root)
        middleware=module.MemoryRequestMiddleware
        previous=middleware._finish
        release_context=Study260.ContextVar('query_release',default=None)
        installed=set()
        collected={}
        pending={}
        def instrument(t):
            if t in installed:return
            release0,call0=t._release,t._call
            @wraps(call0)
            async def call(self,state,action,session,**kw):
                info=release_context.get()
                if not (info and info['state'] is state and info['session']==session and
                        action=='fence' and kw.get('request_id') is None):
                    return await call0(self,state,action,session,**kw)
                a=Study260.now()
                reply=await call0(self,state,action,session,release260=info['internal'],**kw)
                b=Study260.now()
                info['rpcs'].append([a,b,reply.pop('_release260',None)])
                return reply
            @wraps(release0)
            async def release(self,session,state):
                item=pending.pop((session,state.instance),None)
                if item is None or state.last_query!=item[1] or state.token!=item[3]:
                    return await release0(self,session,state)
                mode,public,internal,_=item
                info=dict(state=state,session=session,internal=internal,rpcs=[])
                token=release_context.set(info)
                a=Study260.now()
                try:
                    value=await release0(self,session,state)
                    b=Study260.now()
                finally:
                    release_context.reset(token)
                group=collected.setdefault(mode,{})
                group[Study260.key(public)]=[a,b,info['rpcs'],state.token is None]
                if len(group)==164:
                    with (root/(mode+'.retire.json')).open('x') as f:
                        Study260.json.dump(group,f,separators=(',',':'))
                return value
            t._call=call
            t._release=release
            installed.add(t)
        @wraps(previous)
        async def finish(self,request,internal,state,*,success,result):
            instrument(type(self.service))
            ident=(request.session,state.instance)
            pending.pop(ident,None)
            mode=Study260.prior.phase(root) if request.operation=='query' and success else None
            lease=state.token
            value=await previous(self,request,internal,state,success=success,result=result)
            if mode and lease and state.token==lease and state.last_query==request.rid:
                pending[ident]=(mode,request.rid,Study260.key(internal.rid),lease)
            return value
        middleware._finish=finish


    @staticmethod
    def install(s,root):
        from sglang.srt.memory import control
        assert s.ps.attn_tp_size==1 and not s.enable_overlap
        Study260.prior.MODES=Study260.MODES
        Study260.prior.install(s,root)
        start=s.run_batch
        finish=s.process_batch_result
        spans=Study260.deque(maxlen=48)
        def run(batch,*a,**kw):
            spans.append([Study260.now(),None,str(batch.forward_mode.name),len(batch.reqs)])
            return start(batch,*a,**kw)
        def end(batch,result,*a,**kw):
            v=finish(batch,result,*a,**kw)
            if spans:spans[-1][1]=Study260.now()
            return v
        s.run_batch=run
        s.process_batch_result=end
        old=control._run_control
        wanted=set()
        seen={}
        receiving=False
        @wraps(old)
        def handle(scheduler,envelope,result,recv_req=None):
            if scheduler is not s or envelope.get('action')!='fence':
                return old(scheduler,envelope,result,recv_req)
            rel=envelope.get('release260')
            ident=(envelope.get('session'),envelope.get('instance'))
            a=Study260.now()
            deferred=old(scheduler,envelope,result,recv_req)
            b=Study260.now()
            val=result.get('result')
            if not result.get('ok') or not isinstance(val,dict) or deferred:return deferred
            if rel and not envelope.get('request_id'):
                enq=envelope['enqueued_ns']
                window=seen.pop((*ident,rel),None)
                wanted.discard((*ident,rel))
                val['_release260']=[enq,a,b,[row[:] for row in spans if row[1] and row[1]>enq and row[0]<a],
                                    receiving,window]
            elif (not receiving and envelope.get('join259') and envelope.get('probe259','').startswith('guard')
                  and Study260.prior.usable(val.get('_kv259')) and envelope.get('outcome')=='completed'):
                wanted.add((*ident,Study260.key(envelope['request_id'])))
            return deferred
        control._run_control=handle
        dispatch=s.process_input_requests
        def inputs(items):
            nonlocal receiving
            wanted.clear()
            val=dispatch(items)
            if not wanted or s.gracefully_exit or s._engine_paused:return val
            channel=s.request_receiver.recv_from_tokenizer
            if channel is None:return val
            begin=Study260.now()
            targets=set(wanted)
            for target in targets:seen[target]=[begin,None]
            receiving=True
            try:
                Study260.pump(wanted,channel,s.request_receiver.recv_requests,dispatch,begin+2_000_000)
            finally:
                receiving=False
                stop=Study260.now()
                for target in wanted:seen[target][1]=stop
                if len(seen)>256:seen.clear()
                wanted.clear()
            return val
        s.process_input_requests=inputs

