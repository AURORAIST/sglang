"""Isolated TP1 prefill experiment. Keep native vetoes and one logical publish per transaction."""
import json,os,time,hashlib
from collections import Counter
from functools import wraps
import study260
from trace262 import kind
from route257 import key
now=time.monotonic_ns
MODES=('guard1_target','guard2_target','guard3_target','guard4_target')
CHECK=('probe_eager','probe_graph')
study260.MODES=MODES
attach=study260.attach

def route(label,roles,enabled):
    if label not in ('probe_graph','guard2_target','guard3_target'):return 'reference'
    if roles and set(roles)=={'Q'}:return 'query'
    if roles=='C' and enabled:return 'commit'
    return 'fallback'

def verify_states(a,b):
    for z in [a,b]:
        assert len(z['states'])>0 and len(z['states'])==len(z['tx'])
        assert all(t['publish'][1]>=t['publish'][0] and t['retired'] for t in z['tx'].values())
        assert not z['overflow']
    assert len(a['states'])==len(b['states'])
    return [i for i,(x,y) in enumerate(zip(a['states'],b['states'])) if x!=y]

def digest(pool,session):
    slot=pool.published(session).slot
    h=hashlib.sha256()
    cells=0
    for layer,tensor in sorted(pool.storage.items()):
        buf=tensor[slot].detach().contiguous().cpu().numpy()
        h.update(str((layer,buf.shape,str(buf.dtype))).encode())
        h.update(memoryview(buf).cast('B'));cells+=buf.nbytes
    assert cells>0
    return [len(pool.storage),cells,h.hexdigest()]

def install(s,root):
    import torch
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import PrefillCudaGraphRunner as Runner
    from sglang.srt.memory.runtime.executor import MemoryRuntime
    from sglang.srt.memory.runtime.worker_sessions import WorkerSessions
    study260.install(s,root)
    label=None;active=False;check=0;enabled=False
    state={};txmap={};events=[]
    sel=None;current=None;prof=None
    def monitor():
        nonlocal label,active,check,state,txmap,events,enabled
        t=now()
        if t<check:return
        check=t+100_000_000
        if active and (root/(label+'.snapshot')).exists():
            active=False
            for p,a,b in events:
                if a.query() and b.query():p['stream_ms']=a.elapsed_time(b)
            tmp=root/(label+'.batch.tmp')
            tmp.write_text(json.dumps(state,separators=(',',':')))
            tmp.replace(root/(label+'.batch.json'));events=[]
        if not active and (root/'mode').exists():
            name=(root/'mode').read_text().strip()
            if name in MODES+CHECK and label!=name:
                label=name; enabled=label=='probe_graph' or (root/'write.ok').is_file()
                state=dict(batches=[],controls=[],choices=[],counters=Counter(),overflow=0,tx={},states=[],profile=[],sessions={})
                txmap={};events=[];active=True
                (root/(label+'.started')).touch()
    inn=s.process_input_requests
    def inputs(items):
        monitor()
        if not active:return inn(items)
        a=now();res=inn(items);b=now()
        if items or b-a>=1_000_000:
            if len(state['controls'])<10000:state['controls'].append([a,b,len(items)])
            else:state['overflow']+=1
        return res
    s.process_input_requests=inputs

    begin0=WorkerSessions.begin;publish0=WorkerSessions.publish
    @wraps(begin0)
    def begin(self,session,transaction):
        if not active:return begin0(self,session,transaction)
        a=now();n=len(self.transactions)
        v=begin0(self,session,transaction)
        t=key(transaction)
        state['tx'].setdefault(t,dict(lane=key(session),begin=[a,now()],busy=n,retired=False))
        return v
    @wraps(publish0)
    def publish(self,session,transaction):
        if not active:return publish0(self,session,transaction)
        a=now();v=publish0(self,session,transaction)
        state['tx'][key(transaction)]['publish']=[a,now()]
        if label in CHECK:state['states'].append(digest(self.pool,session))
        return v
    WorkerSessions.begin=begin;WorkerSessions.publish=publish
    mount=s.memory
    enqueue0=mount._enqueue_merged_commit
    settle0=mount._settle_merged_commit
    def enqueue(rid,payload):
        if not active:return enqueue0(rid,payload)
        session=rid.split('|')[1]
        t=key(mount.runtime.worker_sessions.transactions[session].id)
        txmap[rid]=t
        a=now();v=enqueue0(rid,payload)
        state['tx'][t].update(enqueue=[a,now()],tokens=len(payload))
        return v
    def settle(rid,succeeded):
        t=txmap.get(rid) if active else None
        a=now();v=settle0(rid,succeeded)
        if t:
            state['tx'][t].update(settle=[a,now()],retired=bool(succeeded))
            txmap.pop(rid)
        return v
    mount._enqueue_merged_commit=enqueue;mount._settle_merged_commit=settle

    can0=Runner.can_run_graph;exe0=Runner.execute
    @wraps(can0)
    def can(self,batch):
        if not active or prof is None:return False
        how=route(label,prof['roles'],enabled)
        prof['gate']=how
        # can0 still validates live spans, memory semantics, native limits and padding.
        ok=how in ('query','commit') and can0(self,batch)
        prof['admit']=bool(ok)
        return ok
    @wraps(exe0)
    def exe(self,batch,*args,**kwargs):
        if prof is None:return exe0(self,batch,*args,**kwargs)
        a=now();v=exe0(self,batch,*args,**kwargs)
        prof.update(graph_ns=now()-a,gear=next(k for k in self.capture_num_tokens if k>=len(batch.input_ids)))
        return v
    Runner.can_run_graph=can;Runner.execute=exe
    forward0=ModelRunner.forward
    layer0=MemoryRuntime.run_layer
    @wraps(forward0)
    def fwd(self,*args,**kwargs):
        if prof is None:return forward0(self,*args,**kwargs)
        a=now();c=time.thread_time_ns()
        v=forward0(self,*args,**kwargs)
        prof['fwd_ns']+=now()-a;prof['cpu_ns']+=time.thread_time_ns()-c
        return v
    @wraps(layer0)
    def layer(self,*args,**kwargs):
        if prof is None:return layer0(self,*args,**kwargs)
        a=now();v=layer0(self,*args,**kwargs)
        prof['mem_ns']+=now()-a;prof['layers']+=1
        return v
    ModelRunner.forward=fwd;MemoryRuntime.run_layer=layer
    select0=s.get_next_batch_to_run;run0=s.run_batch;done0=s.process_batch_result
    def select(*args,**kwargs):
        nonlocal sel
        a=now();v=select0(*args,**kwargs);sel=a,now()
        return v
    def run(batch,*args,**kwargs):
        nonlocal current,prof
        if not active:return run0(batch,*args,**kwargs)
        mode=batch.forward_mode.name;ext='EXTEND' in mode or 'MIXED' in mode
        roles=''.join(kind(r.rid,mount._merged_commit) for r in batch.reqs) if ext else ''
        size=batch.extend_num_tokens if ext and type(batch.extend_num_tokens)==int else None
        if ext:
            prof=dict(i=len(state['batches']),roles=roles,owners=[txmap.get(r.rid) for r in batch.reqs],
                 lanes=[key(r.rid.split('|')[1]) if '|' in r.rid else None for r in batch.reqs],
                 fwd_ns=0,cpu_ns=0,mem_ns=0,layers=0,stream_ms=None,gear=0,graph_ns=0,gate='unseen',admit=False)
            if len(state['profile'])<2500:
                a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
                events.append((prof,a,b));state['profile'].append(prof);a.record()
            else:state['overflow']+=1
        current=[*sel,now(),None,None,None,mode,len(batch.reqs),roles,size]
        v=run0(batch,*args,**kwargs);current[3]=now()
        if ext and events and events[-1][0] is prof:events[-1][2].record()
        prof=None
        return v
    def done(batch,result,*args,**kwargs):
        nonlocal current
        if current is None:return done0(batch,result,*args,**kwargs)
        current[4]=now();v=done0(batch,result,*args,**kwargs);current[5]=now()
        if len(state['batches'])<12000:state['batches'].append(current)
        else:state['overflow']+=1
        current=None
        return v
    s.get_next_batch_to_run=select;s.run_batch=run;s.process_batch_result=done
    (root/'batch.ready').write_text(str(os.getpid()))
