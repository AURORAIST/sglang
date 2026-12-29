"""Client-only timestamps for final token frames, kept in one trial directory."""
import sys,time,os,runpy,json
from pathlib import Path
from collections import Counter
from route257 import Route257
key = Route257.key
lab=Path(__file__).resolve().parents[2]
d=Path(sys.argv[1]);label=sys.argv[2]
assert label in ('fixed_poll','fixed_target','natural_target','natural_poll')
sys.path.insert(0,str(lab/'bench/python'))
sys.path.insert(0,str(lab))
from client import Client as client
original=client.check_result
previous={};frames={};counts=Counter()
limits=defaultdict(deque)
src=lab/'results/fence258/trial/base/events.jsonl'
release={};pending={};done_times={}
release={};pending={};done_times={}
release={};pending={};done_times={}
query0=client.Session.query;ctl0=client.Session.control;payload0=client.Session.payload
query0=client.Session.query;ctl0=client.Session.control;payload0=client.Session.payload
query0=client.Session.query;ctl0=client.Session.control;payload0=client.Session.payload
fixed=label.startswith('fixed')
sys.argv=[str(lab/'pipeline.py'),'run','--url','http://127.0.0.1:31603','--trace',str(lab.parent.parent/'dataset/mixed_trace_15k'),
    '--plan',str(lab/'results/pause256/plan'),'--out',str(d/label),'--label','short']
class Client259:
    Route257 = Route257
    client = client
    Counter = Counter
    Path = Path
    counts = counts
    ctl0 = ctl0
    d = d
    done_times = done_times
    fixed = fixed
    frames = frames
    json = json
    key = key
    lab = lab
    label = label
    limits = limits
    original = original
    os = os
    payload0 = payload0
    pending = pending
    previous = previous
    query0 = query0
    release = release
    runpy = runpy
    src = src
    sys = sys
    time = time

    @staticmethod
    def timed(result,rid,terminal=True):
        now=Client259.time.monotonic_ns()
        meta=Client259.original(result,rid,terminal)
        if not terminal and '|query|' in rid:
            n=len(result['output_ids'])
            old=Client259.previous.get(rid)
            if meta.get('finish_reason') is not None:
                Client259.counts['final']+=1
                if old and n==old[0]+1:
                    Client259.frames[Client259.key(rid)]=[old[1],now,n]
                Client259.previous.pop(rid,None)
            elif len(Client259.previous)<300:Client259.previous[rid]=(n,now)
        if terminal and '|commit:' in rid:Client259.counts['segments']+=1
        return meta

    # Constrain lengths and continuations in the load-only arms. No quality claims.
    @staticmethod
    async def query(self,ids,limit,**kwargs):
        expected=Client259.limits[self.tenant].popleft()
        out,meas=await Client259.query0(self,ids,expected if Client259.fixed else limit,**kwargs)
        k=Client259.key(out['meta_info']['id'])
        Client259.pending[self.id]=(k,Client259.time.monotonic_ns())
        if Client259.fixed and len(out['output_ids'])!=expected:Client259.counts['length_mismatch']+=1
        return out,meas

    @staticmethod
    def shape(self,ids,*,limit=0,transaction=None):
        p=Client259.payload0(self,ids,limit=limit,transaction=transaction)
        if Client259.fixed and transaction is None:
            # Keep the true prefill path and query count; force one non-special token per query.
            v=1024+int(hashlib.sha256((self.tenant+str(len(Client259.limits[self.tenant]))).encode()).hexdigest()[:6],16)%8000
            p['sampling_params']['logit_bias']={str(v):100}
        return p

    @staticmethod
    async def ctl(self,action,**kw):
        a=Client259.time.monotonic_ns()
        ret=await Client259.ctl0(self,action,**kw)
        b=Client259.time.monotonic_ns()
        if action=='release' and self.id in Client259.pending:
            k,t=Client259.pending.pop(self.id);Client259.release[k]=[t,a,b]
        return ret

client.check_result=Client259.timed
import hashlib
from collections import defaultdict,deque
for r in sorted(map(json.loads,src.read_text().splitlines()),key=lambda x:x['start_ms']):
    if r['op']=='query':limits[r['tenant']].append(r['output_tokens'])
assert len(limits)==40 and sum(map(len,limits.values()))==164
client.Session.query=Client259.query;client.Session.control=Client259.ctl;client.Session.payload=Client259.shape
try:
    runpy.run_path(sys.argv[0],run_name='__main__')
except SystemExit as exc:
    if exc.code not in (None,0):raise
finally:
    client.check_result=original
with (d/(label+'.client.json')).open('x') as f:json.dump(dict(records=frames,counts=counts,release=release),f)
Client259.client = client
Client259.client = client
Client259.client = client
Client259.client = client
