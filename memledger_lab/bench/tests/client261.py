"""Client-only timestamps for final token frames, kept in one trial directory."""
import sys,time,os,runpy,json
from pathlib import Path
from collections import Counter
from route257 import Route257
key = Route257.key
lab=Path(__file__).resolve().parents[2]
d=Path(sys.argv[1]);label=sys.argv[2]
assert label in ('base1_target','guard1_target','guard2_target','base2_target')
sys.path.insert(0,str(lab/'bench/python'))
sys.path.insert(0,str(lab))
from client import Client as client
original=client.check_result
previous={};frames={};counts=Counter();timeline={}
release={};pending={};lanes={}
release={};pending={};lanes={}
release={};pending={};lanes={}
query0=client.Session.query;ctl0=client.Session.control
query0=client.Session.query;ctl0=client.Session.control
sys.argv=[str(lab/'pipeline.py'),'run','--url','http://127.0.0.1:31605','--trace',str(lab.parent.parent/'dataset/mixed_trace_15k'),
    '--plan',str(lab/'results/pause256/plan'),'--out',str(d/label),'--label','short']
class Client261:
    Route257 = Route257
    client = client
    Counter = Counter
    Path = Path
    counts = counts
    ctl0 = ctl0
    d = d
    frames = frames
    json = json
    key = key
    lab = lab
    label = label
    lanes = lanes
    original = original
    os = os
    pending = pending
    previous = previous
    query0 = query0
    release = release
    runpy = runpy
    sys = sys
    time = time
    timeline = timeline

    @staticmethod
    def timed(result,rid,terminal=True):
        now=Client261.time.monotonic_ns()
        meta=Client261.original(result,rid,terminal)
        if not terminal and '|query|' in rid:
            n=len(result['output_ids'])
            if n>0:
                steps=Client261.timeline.setdefault(rid,[])
                if n==len(steps)+1:steps.append(now)
                elif n!=len(steps):raise RuntimeError("non-unit output step")
            old=Client261.previous.get(rid)
            if meta.get('finish_reason') is not None:
                Client261.counts['final']+=1
                if old and n==old[0]+1:
                    Client261.frames[Client261.key(rid)]=[old[1],now,n]
                Client261.previous.pop(rid,None)
            elif len(Client261.previous)<300:Client261.previous[rid]=(n,now)
        if terminal and '|commit:' in rid:Client261.counts['segments']+=1
        return meta

    @staticmethod
    async def query(self,ids,limit,**kwargs):
        out,meas=await Client261.query0(self,ids,limit,**kwargs)
        k=Client261.key(out['meta_info']['id'])
        Client261.pending[self.id]=(k,Client261.time.monotonic_ns())
        Client261.lanes.setdefault(Client261.key(self.id),[]).append(k)
        return out,meas

    @staticmethod
    async def ctl(self,action,**kw):
        a=Client261.time.monotonic_ns()
        ret=await Client261.ctl0(self,action,**kw)
        b=Client261.time.monotonic_ns()
        if action=='release' and self.id in Client261.pending:
            k,t=Client261.pending.pop(self.id);Client261.release[k]=[t,a,b]
        return ret

client.check_result=Client261.timed
client.Session.query=Client261.query;client.Session.control=Client261.ctl
try:
    runpy.run_path(sys.argv[0],run_name='__main__')
except SystemExit as exc:
    if exc.code not in (None,0):raise
finally:
    client.check_result=original
with (d/(label+'.client.json')).open('x') as f:json.dump(dict(records=frames,counts=counts,release=release,lanes=lanes,times={key(r):t for r,t in timeline.items()}),f)
Client261.client = client
Client261.client = client
Client261.client = client
