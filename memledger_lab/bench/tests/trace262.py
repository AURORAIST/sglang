"""Bounded per-batch TP1 clock. No prompts, tokens, lease values or raw request IDs."""
import json,os,time
from functools import wraps
from study260 import Study260
attach = Study260.attach
setup = Study260.install
from route257 import Route257
key = Route257.key
from collections import Counter
now=time.monotonic_ns
class Trace262:
    Route257 = Route257
    Study260 = Study260
    Counter = Counter
    attach = attach
    json = json
    key = key
    now = now
    os = os
    setup = setup
    time = time
    wraps = wraps

    @staticmethod
    def decision(previous, live, waiting, continuation, prefill_only, unsafe):
        if not previous:return 'no_prior'
        if not previous.intersection(live):return 'no_survivor'
        if continuation:return 'continue'
        if not waiting:return 'empty'
        if prefill_only or unsafe:return 'native'
        return 'opportunity'



    @staticmethod
    def kind(rid,merged):
        if rid in merged or '|commit:' in rid:return 'C'
        if '|query|' in rid:return 'Q'
        if '|shadow|' in rid:return 'S'
        return 'U'


    @staticmethod
    def install(s,root):
        Trace262.setup(s,root)
        records=[]
        extra=[]
        active=False
        label=None
        from sglang.srt.managers.scheduler import NextBatchPlan
        summary=Trace262.Counter()
        choices=[]
        prior_live=set()
        last_live=set()
        decided=False
        prefill0=s.get_new_batch_prefill
        def prefill(running_batch):
            nonlocal prior_live,decided,last_live
            if not active:return prefill0(running_batch)
            live={r.rid for r in running_batch.reqs if '|query|' in r.rid and not r.finished()}
            prior_live=live
            pending=s.waiting_queue
            reason=Trace262.decision(last_live,live,bool(pending),s.chunked_req is not None,running_batch.is_prefill_only,
                  s.enable_hisparse or s.enable_priority_preemption or s.require_mlp_sync or s.dllm_config is not None)
            if reason=='opportunity':
                merged=getattr(s.memory,'_merged_commit',set())
                if any(Trace262.kind(r.rid,merged) not in ('Q','C') for r in pending):reason='other_work'
            decided=reason=='opportunity' and label=='guard2_target'
            if last_live or s.chunked_req is not None:
                summary[reason]+=1
                if len(choices)<6000:
                    choices.append([len(records),reason,len(last_live&live),len(pending),bool(s.chunked_req is not None),decided])
            last_live=set()
            if decided:
                summary['yield']+=1
                return NextBatchPlan(batch_to_run=None,running_batch=running_batch)
            return prefill0(running_batch)
        s.get_new_batch_prefill=prefill
        dropped=0
        check=0
        def monitor():
            nonlocal active,label,check,dropped,records,extra,summary,choices,prior_live,last_live,decided
            t=Trace262.now()
            if t<check:return
            check=t+100_000_000
            if active and (root/(label+'.snapshot')).exists():
                active=False
                temp=root/(label+'.batch.tmp')
                temp.write_text(Trace262.json.dumps(dict(batches=records,controls=extra,overflow=dropped,counters=summary,choices=choices),separators=(',',':')))
                temp.replace(root/(label+'.batch.json'))
            if not active and (root/'mode').exists():
                value=(root/'mode').read_text().strip()
                if value in ('guard1_target','guard2_target') and label!=value:
                    label=value
                    records=[];extra=[];choices=[];summary=Trace262.Counter()
                    dropped=0;prior_live=set();last_live=set();decided=False
                    active=True
                    (root/(label+'.started')).touch()
        inp=s.process_input_requests
        def inputs(items):
            nonlocal dropped
            monitor()
            if not active:return inp(items)
            a=Trace262.now()
            res=inp(items)
            b=Trace262.now()
            if items or b-a>=1_000_000:
                if len(extra)<10000:extra.append([a,b,len(items)])
                else:dropped+=1
            return res
        s.process_input_requests=inputs
        run0=s.run_batch
        done0=s.process_batch_result
        select0=s.get_next_batch_to_run
        selected=None
        current=None
        def select(*a,**kw):
            nonlocal selected
            t=Trace262.now()
            v=select0(*a,**kw)
            selected=(t,Trace262.now())
            return v
        def run(batch,*args,**kw):
            nonlocal current,last_live
            if not active:return run0(batch,*args,**kw)
            mode=batch.forward_mode.name
            ext=('EXTEND' in mode or 'MIXED' in mode)
            merged=getattr(s.memory,'_merged_commit',set())
            labels=''.join(Trace262.kind(r.rid,merged) for r in batch.reqs) if ext else ''
            size=int(batch.extend_num_tokens) if ext and type(batch.extend_num_tokens)==int else None
            last_live=set(prior_live) if ext else set()
            if decided:summary['after_yield_'+mode]+=1
            current=[*selected,Trace262.now(),None,None,None,mode,len(batch.reqs),labels,size]
            v=run0(batch,*args,**kw)
            current[3]=Trace262.now()
            return v
        def done(batch,result,*args,**kw):
            nonlocal current,dropped
            if current is None:return done0(batch,result,*args,**kw)
            current[4]=Trace262.now()
            v=done0(batch,result,*args,**kw)
            current[5]=Trace262.now()
            if len(records)<12000:records.append(current)
            else:dropped+=1
            current=None
            return v
        s.get_next_batch_to_run=select
        s.run_batch=run
        s.process_batch_result=done
        (root/'batch.ready').write_text(str(Trace262.os.getpid()))

