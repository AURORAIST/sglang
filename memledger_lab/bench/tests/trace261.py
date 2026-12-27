"""Bounded per-batch TP1 clock. No prompts, tokens, lease values or raw request IDs."""
import json,os,time
from functools import wraps
from study260 import attach,install as setup
now=time.monotonic_ns

def kind(rid,merged):
    if rid in merged or '|commit:' in rid:return 'C'
    if '|query|' in rid:return 'Q'
    if '|shadow|' in rid:return 'S'
    return 'U'

def install(s,root):
    setup(s,root)
    records=[]
    extra=[]
    active=False
    saved=False
    dropped=0
    check=0
    def monitor():
        nonlocal active,saved,check
        t=now()
        if saved or t<check:return
        check=t+100_000_000
        if not active and (root/'mode').exists():active=True
        if active and (root/'snapshot').exists():
            active=False
            saved=True
            temp=root/'batch.tmp'
            temp.write_text(json.dumps(dict(batches=records,controls=extra,overflow=dropped),separators=(',',':')))
            temp.replace(root/'batch.json')
    inp=s.process_input_requests
    def inputs(items):
        nonlocal dropped
        monitor()
        if not active:return inp(items)
        a=now()
        res=inp(items)
        b=now()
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
        t=now()
        v=select0(*a,**kw)
        selected=(t,now())
        return v
    def run(batch,*args,**kw):
        nonlocal current
        if not active:return run0(batch,*args,**kw)
        mode=batch.forward_mode.name
        ext=('EXTEND' in mode or 'MIXED' in mode)
        merged=getattr(s.memory,'_merged_commit',set())
        labels=''.join(kind(r.rid,merged) for r in batch.reqs) if ext else ''
        size=batch.extend_num_tokens if ext and type(getattr(batch,'extend_num_tokens',None))==int else None
        current=[*selected,now(),None,None,None,mode,len(batch.reqs),labels,size]
        v=run0(batch,*args,**kw)
        current[3]=now()
        return v
    def done(batch,result,*args,**kw):
        nonlocal current,dropped
        if current is None:return done0(batch,result,*args,**kw)
        current[4]=now()
        v=done0(batch,result,*args,**kw)
        current[5]=now()
        if len(records)<12000:records.append(current)
        else:dropped+=1
        current=None
        return v
    s.get_next_batch_to_run=select
    s.run_batch=run
    s.process_batch_result=done
    (root/'batch.ready').write_text(str(os.getpid()))
