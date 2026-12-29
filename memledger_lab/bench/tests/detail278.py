"""Lab-only pass-through instrumentation for the real TP1 query completion path."""
from contextvars import ContextVar
from functools import wraps
from time import monotonic_ns as now
from math import isfinite
from route257 import Route257
routing = Route257.routing
key = Route257.key
from native274 import Native274
rid = Native274.rid

calls=ContextVar('completion_calls',default=None)


class Detail278:
    Native274 = Native274
    Route257 = Route257
    ContextVar = ContextVar
    calls = calls
    isfinite = isfinite
    key = key
    now = now
    rid = rid
    routing = routing
    wraps = wraps

    @staticmethod
    def begin(service):
        cls=type(service)
        if not getattr(cls._call,'_observed278',False):
            orig=cls._call
            @wraps(orig)
            async def call(self,state,action,session,**payload):
                dst=Detail278.calls.get()
                if dst is None:return await orig(self,state,action,session,**payload)
                a=Detail278.now();ok=False;value=None
                try:
                    value=await orig(self,state,action,session,**payload)
                    ok=True
                    return value
                finally:
                    b=Detail278.now()
                    inflight=value.get('kv',{}).get('inflight') if ok and action=='status' and isinstance(value,dict) else None
                    if ok and action=='fence' and isinstance(value,dict) and 'native_retirement' in value:
                        proof=value['native_retirement']
                        assert (proof['session'],proof['instance'],proof['request_id'])==(session,state.instance,payload['request_id'])
                        assert proof['kv']['inflight'] is False and not proof['kv'].get('history_lost')
                        inflight=False
                    dst.append([action,a,b,ok,None if inflight is None else bool(inflight),Detail278.key(session)])
            call._observed278=True
            cls._call=call
        buf=[]
        return buf,Detail278.calls.set(buf)



    @staticmethod
    def install(s,current):
        from sglang.srt.managers.schedule_policy import PrefillAdder
        planner=s.vdq.planner
        selector=planner._select
        p=s.vdq
        def ns(x):return round(x*1e9) if x is not None and Detail278.isfinite(x) else None
        import os
        record_limit=100000 if os.getenv("MEMT_LAB_REAL_DAY")=="1" else 20000
        def record(state,k,row):
            if len(state.setdefault(k,[]))>=record_limit:
                state['overflow']+=1
            else:state[k].append(row)
        @wraps(selector)
        def select(heads,live,selected,t,allow_decode):
            result=selector(heads,live,selected,t,allow_decode)
            state=current()
            if state is not None:
                seq=state['window274']['search'][-1][0]
                active=[[Detail278.rid(r),ns(p.last_token.get(r.rid)),ns(p.arrival.get(r.rid)),r.rid in planner.failed] for r in live]
                extra=[[Detail278.rid(x.req),x.protected,x.behind,ns(x.forecast),x.dependent is not None] for x in heads]
                record(state,'decisions278',[seq,dict(planner.last_score),active,extra,ns(planner.decode(len(live)))])
            return result
        planner._select=select
        original=PrefillAdder.add_one_req
        @wraps(original)
        def add(self,req,has_chunked_req,truncation_align_size):
            state=current()
            if state is None:return original(self,req,has_chunked_req,truncation_align_size)
            w=state['window274']
            seq=w['search'][-1][0] if w['search'] else None
            meta=[seq,Detail278.rid(req),bool(has_chunked_req),Detail278.rid(self.new_chunked_req),len(req.prefix_indices),
                  len(req.full_untruncated_fill_ids),getattr(req,'chunk_tokens_limit',None),len(self.can_run_list)]
            result=original(self,req,has_chunked_req,truncation_align_size)
            accepted=bool(self.can_run_list and self.can_run_list[-1] is req)
            record(state,'adder278',meta+[result.name,accepted,Detail278.rid(self.new_chunked_req)])
            if 'retry_slot' in state and getattr(self,'memt_continuation_conflict',False):
                assert not accepted and result.name=='OTHER' and (has_chunked_req or self.new_chunked_req is not None)
                state['retry_slot']['conflicts'].append([seq,Detail278.rid(req),len(self.can_run_list)])
            return result
        PrefillAdder.add_one_req=add
        stream=s.output_streamer
        old=type(stream)._stream_output_generation
        @wraps(old)
        def output(self,reqs,*a,**kw):
            if self is not stream:return old(self,reqs,*a,**kw)
            keep=Detail278.routing(reqs,s.memory,True)
            state=current()
            if len(keep)!=len(reqs) and state is not None:
                kept={r.rid for r in keep}
                for r in reqs:
                    if r.rid not in kept:
                        assert r.rid in s.memory._merged_commit and r.rid in s.memory._deferred_publish
                        record(state,'internal278',[Detail278.rid(r),Detail278.now(),bool(r.finished())])
            return old(self,keep,*a,**kw)
        type(stream)._stream_output_generation=output
        retire=s.memory.retire
        @wraps(retire)
        def retired(rid,*,succeeded=False):
            a=Detail278.now()
            res=retire(rid,succeeded=succeeded)
            state=current()
            if state is not None:record(state,'retired278',[Detail278.key(rid),a,Detail278.now(),bool(succeeded)])
            return res
        s.memory.retire=retired

