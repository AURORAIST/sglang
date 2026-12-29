"""Read-only observation before the existing planner chooses an action.
No match_prefix, ownership transfer, allocation, slot release, or future prefix lookup.
"""
from time import monotonic_ns
from functools import wraps
from native274 import Native274
rid = Native274.rid
from route257 import Route257
key = Route257.key


class Preview286:
    Native274 = Native274
    Route257 = Route257
    key = key
    monotonic_ns = monotonic_ns
    rid = rid
    wraps = wraps

    @staticmethod
    def preview(req,commit,sid,cache,*,version,radix_off,raw_supported,forced_miss,merged,alignment):
        full=len(req.origin_input_ids)
        limit=getattr(req,'chunk_tokens_limit',None)
        def output(reason,prefix=None,seen_version=None):
            rem=None if prefix is None else full-prefix
            step=None if rem is None else min(rem,limit) if type(limit) is int and limit>0 else rem
            if rem is not None and limit is not None and rem>limit and alignment>1:
                step=None
            return [full,limit,reason,prefix,step,version,seen_version]
        if (not sid or full<=0 or len(req.output_ids) or getattr(req,'to_finish',None) is not None or
                getattr(req,'positional_embed_overrides',None) is not None or req.is_dllm() or
                getattr(req,'multimodal_inputs',None) is not None):
            return output('unsupported_input')
        if not radix_off or not raw_supported or forced_miss or cache is None:return output('unsupported_cache')
        if commit:
            if not merged or limit!=128:return output('unknown_commit')
            carried=cache.commit_slots.get(sid)
            if carried is not None and carried.kv is not None:return output('carried_commit')
            return output('merged_commit',0)
        session=req.session
        if session is None or not session.streaming or sid!=session.session_id or not session.owns_streaming_request(req):
            return output('session_unknown')
        if req.return_logprob or limit is not None:return output('request_override')
        slot=cache.slots.get(sid)
        if slot is None or slot.kv is None:return output('no_resident_prefix',0)
        current=cache.memory_versions.get(sid,slot.memory_version)
        if slot.memory_version!=current or version!=current:return output('version_mismatch',None,slot.memory_version)
        if slot.prefix_token_ids is not None:return output('shadow_unconfirmed',None,slot.memory_version)
        if slot.req_pool_idx is None or not 0<=slot.kv_committed_len<=full:return output('invalid_row')
        prefix=min(slot.kv_committed_len,req._compute_max_prefix_len(full))
        if not 0<=slot.cache_protected_len<=prefix:return output('protected_tail')
        return output('resident_prefix',prefix,slot.memory_version)



    @staticmethod
    def install(s,current):
        from sglang.srt.session.streaming_session import StreamingSession
        from sglang.srt.environ import envs
        from sglang.srt.memory.runtime import worker_sessions
        from sglang.srt.managers import schedule_batch
        from sglang.srt.session import streaming_session,session_controller
        from sglang.srt.memory.scheduler import service_plan,vdq
        from pathlib import Path
        import hashlib
        planner=s.vdq.planner
        old=planner._select
        tree=s.tree_cache
        cache=tree if isinstance(tree,StreamingSession) else getattr(tree,'session',None)
        if not isinstance(cache,StreamingSession):cache=None
        no_radix=bool(s.server_args.disable_radix_cache)
        raw_supported=bool(no_radix and s.server_args.enable_streaming_session and
                           not s.enable_hicache_storage and tree.swa_reprefill_tail_tokens()==0 and s.page_size==1)
        forced=bool(envs.SGLANG_RADIX_FORCE_MISS.get())
        fingerprint={module.__name__:hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
                     for module in (worker_sessions,schedule_batch,streaming_session,session_controller,service_plan,vdq)}
        info=dict(tree=type(tree).__name__,session=type(cache).__name__,radix_off=no_radix,
                supported=raw_supported,forced_miss=forced,page_size=s.page_size,hashes=fingerprint)
        @wraps(old)
        def select(heads,live,selected,t,allow_decode):
            state=current()
            if state is None:return old(heads,live,selected,t,allow_decode)
            start=Preview286.monotonic_ns();rows=[]
            try:
                for x in heads:
                    req=x.req;sid=x.session
                    version=s.memory.published.get(sid,0)
                    item=Preview286.preview(req,x.commit,sid,cache,version=version,radix_off=no_radix,
                            raw_supported=raw_supported,forced_miss=forced,merged=req.rid in s.memory._merged_commit,
                            alignment=s.page_size)
                    k=planner._shape([req])
                    other=planner._shape([req],[item[4]]) if item[4] is not None else None
                    count,cost=planner.batches.get(k,(0,None))
                    n,price=planner.batches.get(other,(0,None)) if other else (None,None)
                    inst=s.memory.runtime.worker_sessions.instances.get(sid)
                    rows.append([Preview286.rid(req),Preview286.key(sid) if sid else None,*item,count,cost,n,price,
                                 Preview286.key(str(inst)) if inst is not None else None])
                slot=Preview286.rid(getattr(s,'chunked_req',None))
            except Exception as exc:
                state['overflow']+=1
                state.setdefault('preview_failure286',type(exc).__name__)
                return old(heads,live,selected,t,allow_decode)
            end=Preview286.monotonic_ns()
            result=old(heads,live,selected,t,allow_decode)
            seq=state['window274']['search'][-1][0]
            state.setdefault('preview_info286',info)
            buf=state.setdefault('preview286',[])
            if len(buf)>=20000:state['overflow']+=1
            else:buf.append([seq,start,end,slot,rows])
            return result
        planner._select=select

