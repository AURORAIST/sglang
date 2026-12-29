"""Opt-in TP1 lab observer. Never controls dispatch or grants progress or capacity.
Installed by trace263 only inside an explicitly instrumented benchmark process.
"""
import math
from functools import wraps
from time import monotonic_ns
from route257 import Route257
key = Route257.key


class Native274:
    Route257 = Route257
    key = key
    math = math
    monotonic_ns = monotonic_ns
    wraps = wraps

    @staticmethod
    def rid(req):
        return Native274.key(str(req.rid)) if req is not None else None



    @staticmethod
    def strict_limit(req, *, role, candidate, alignment, active_decode, slot_busy, global_limit):
        """Prepare a per-request limit only for an explicitly selected experimental query.
        This is a proposal interface, not a risk model. No production caller. No global budget edits.
        """
        from sglang.srt.managers.schedule_policy import effective_chunk_limit
        if role!='Q' or active_decode is not True or slot_busy is not False or global_limit is not None:
            return None
        if type(candidate) is not int or type(alignment) is not int or alignment<=0 or candidate<alignment or candidate%alignment:
            return None
        if getattr(req,'chunk_tokens_limit',None) is not None or len(req.output_ids) or req.needs_host_load_back():
            return None
        remaining=len(req.full_untruncated_fill_ids)-len(req.prefix_indices)
        if remaining<=candidate:return None
        req.chunk_tokens_limit=candidate
        if effective_chunk_limit(None,req)!=candidate:
            req.chunk_tokens_limit=None
            raise RuntimeError('native effective request limit mismatch')
        return candidate



    @staticmethod
    def snapshot(req,role):
        ext=getattr(req,'extend_range',None) if role in ('Q','C') else None
        return [Native274.rid(req),role,len(req.prefix_indices) if ext is not None else None,
                ext.start if ext is not None else None,ext.end if ext is not None else None,
                len(req.full_untruncated_fill_ids) if ext is not None else None,
                getattr(req,'chunk_tokens_limit',None),len(req.output_ids)]



    class Observer:
        def __init__(self, scheduler, current):
            import os
            self.max_items=1200000 if os.getenv("MEMT_LAB_REAL_DAY")=="1" else 240000
            self.cur=current
            self.scheduler=scheduler
            self.pending=None
            self.search=0
            if getattr(scheduler,'vdq',None) is not None:
                self.observe_planner(scheduler.vdq.planner)

        def record(self,name,payload,cost):
            state=self.cur()
            if state is None:return
            a=state.setdefault('window274',dict(schema=1,items=0,overflow=0,errors=0,search=[],batch=[],attempt=[]))
            if a['items']+cost>self.max_items:
                a['overflow']+=1
                return
            a[name].append(payload)
            a['items']+=cost

        def invalid(self):
            state=self.cur()
            if state is not None:state['overflow']+=1
            self.pending=None

        def observe_planner(self,planner):
            original=planner._select
            @wraps(original)
            def select(heads,live,selected,now,allow_decode):
                chosen=original(heads,live,selected,now,allow_decode)
                if self.cur() is not None:
                    try:
                        def ns(x):return round(x*1e9) if Native274.math.isfinite(x) else None
                        # These are eligible heads, not all pending requests. None means close/decode.
                        hs=[[Native274.rid(h.req),int(h.commit),ns(h.arrival),ns(h.deadline),ns(h.charge)] for h in heads]
                        self.search+=1
                        self.record('search',[self.search,ns(now),bool(allow_decode),[Native274.rid(r) for r in live],
                                  [Native274.rid(r) for r in selected],hs,Native274.rid(chosen.req) if chosen else None],
                                  1+len(hs)+len(live)+len(selected))
                    except Exception:self.invalid()
                return chosen
            planner._select=select

        def attempt(self):
            if self.cur() is None:return
            try:
                s=self.scheduler
                if not s.waiting_queue and getattr(s,'chunked_req',None) is None:return
                q=[Native274.rid(r) for r in s.waiting_queue]
                self.record('attempt',[Native274.monotonic_ns(),len(self.cur()['batches']),self.search,
                        Native274.rid(getattr(s,'chunked_req',None)),q],1+len(q))
            except Exception:self.invalid()

        def start(self,batch,roles,index):
            try:
                if self.pending is not None:self.invalid()
                reqs=list(batch.reqs)
                labels=roles or 'D'*len(reqs)
                before=[Native274.snapshot(r,k) for r,k in zip(reqs,labels,strict=True)]
                self.pending=(index,reqs,before,Native274.rid(getattr(batch,'chunked_req',None)),self.search)
            except Exception:self.invalid()

        def finish(self,entry,exit):
            try:
                index,reqs,before,chunk,seq=self.pending
                self.pending=None
                rows=[values+[len(r.output_ids),bool(r.finished())] for r,values in zip(reqs,before,strict=True)]
                self.record('batch',[index,entry,exit,seq,chunk,rows],1+len(rows))
            except Exception:self.invalid()



    @staticmethod
    def verify_native(z, *, require_query=False):
        """Refuse incomplete coverage, duplicate results, holes and unproven progress."""
        a=z.get('window274')
        if not a or a['schema']!=1 or z['overflow'] or a['overflow'] or a['errors']:
            raise ValueError('native window evidence missing or incomplete')
        if not a['batch'] or not a['attempt'] or not a['search']:
            raise ValueError('missing batch, selection attempt or planner search')
        searches={}
        for seq,clock,decode,live,selected,heads,chosen in a['search']:
            eligible={h[0] for h in heads}
            if (not eligible or len(eligible)!=len(heads) or seq in searches or
                    chosen is not None and chosen not in eligible or eligible.intersection(live+selected)):
                raise ValueError('candidate search identity or availability')
            if any(x[2] is None or x[2]>clock or x[4] is None or x[4]<0 for x in heads):
                raise ValueError('candidate has no prior arrival or price')
            searches[seq]=chosen
        if list(searches)!=list(range(min(searches),max(searches)+1)):
            raise ValueError('unrecorded planner search')
        if not all(0<=n<=len(z['batches']) for _,n,*rest in a['attempt']):raise ValueError('attempt batch index')
        last={};tails=set();steps=0;paused=None;progress={};completed=set();qsteps=0
        first={};previous_seq=min(searches)-1
        for i,(batch,rec) in enumerate(zip(z['batches'],a['batch'],strict=True)):
            idx,entry,exit,seq,slot,rows=rec
            if (idx,entry,exit)!=(i,batch[4],batch[5]) or len(rows)!=batch[7]:
                raise ValueError('result receipt identity')
            if len({r[0] for r in rows})!=len(rows):raise ValueError('duplicate batch request')
            if seq<previous_seq or seq>max(searches):raise ValueError('search order')
            chosen={searches[n] for n in range(previous_seq+1,seq+1)}
            previous_seq=seq
            total=0
            if ''.join(r[1] for r in rows)!=(batch[8] or 'D'*batch[7]):raise ValueError('role mismatch')
            for h,role,prefix,start,end,full,limit,out0,out1,finished in rows:
                if role=='D':
                    if h not in progress or h in completed or out0!=progress[h] or out1!=out0+1:
                        raise ValueError('unmatched decode or output jump')
                    progress[h]=out1
                    if finished:completed.add(h)
                    continue
                if role not in ('Q','C') or h in tails or not (prefix==start and 0<=start<end<=full):
                    raise ValueError('invalid native extension range')
                if h in last and last[h]!=(start,full):raise ValueError('continuation hole or epoch change')
                if h not in last:
                    if h not in chosen:raise ValueError('dispatched extension lacks chosen head')
                    first[h]=role
                if limit is not None and end-start>limit:raise ValueError('request limit exceeded')
                total+=end-start
                if end<full:
                    if slot!=h or paused not in (None,h) or out1!=out0 or finished:
                        raise ValueError('slot collision or premature output')
                    paused=h;last[h]=(end,full);steps+=1;qsteps+=role=='Q'
                else:
                    if paused==h:paused=None
                    last.pop(h,None);tails.add(h)
                    if role=='Q':
                        if out0!=0 or out1!=1:raise ValueError('terminal prefill result has no unique first token')
                        progress[h]=out1
                        if finished:completed.add(h)
            if batch[8] and total!=batch[9]:raise ValueError('batch token conservation')
        if last or paused is not None:raise ValueError('unresolved native continuation')
        if not progress or set(progress)!=completed:raise ValueError('unfinished native query')
        if require_query and not qsteps:raise ValueError('no native query continuation')
        if not steps:raise ValueError('no real continuation')
        return dict(batches=len(a['batch']),continuation_steps=steps,query_steps=qsteps,query_outputs=progress,
                    first_heads=len(first),
                    planner_searches=len(a['search']),capacity_credit=False,correctness_proven=False)

