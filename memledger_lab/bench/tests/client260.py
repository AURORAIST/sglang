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
previous={};frames={};counts=Counter()
release={};pending={};lanes={}
release={};pending={};lanes={}
release={};pending={};lanes={}
query0=client.Session.query;ctl0=client.Session.control
query0=client.Session.query;ctl0=client.Session.control
sys.argv=[str(lab/'pipeline.py'),'run','--url','http://127.0.0.1:31604','--trace',str(lab.parent.parent/'dataset/mixed_trace_15k'),
    '--plan',str(lab/'results/pause256/plan'),'--out',str(d/label),'--label','short']
class Client260:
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

    @staticmethod
    def timed(result,rid,terminal=True):
        now=Client260.time.monotonic_ns()
        meta=Client260.original(result,rid,terminal)
        if not terminal and '|query|' in rid:
            n=len(result['output_ids'])
            old=Client260.previous.get(rid)
            if meta.get('finish_reason') is not None:
                Client260.counts['final']+=1
                if old and n==old[0]+1:
                    Client260.frames[Client260.key(rid)]=[old[1],now,n]
                Client260.previous.pop(rid,None)
            elif len(Client260.previous)<300:Client260.previous[rid]=(n,now)
        if terminal and '|commit:' in rid:Client260.counts['segments']+=1
        return meta

    @staticmethod
    async def query(self,ids,limit,**kwargs):
        out,meas=await Client260.query0(self,ids,limit,**kwargs)
        k=Client260.key(out['meta_info']['id'])
        Client260.pending[self.id]=(k,Client260.time.monotonic_ns())
        Client260.lanes.setdefault(Client260.key(self.id),[]).append(k)
        return out,meas

    @staticmethod
    async def ctl(self,action,**kw):
        a=Client260.time.monotonic_ns()
        ret=await Client260.ctl0(self,action,**kw)
        b=Client260.time.monotonic_ns()
        if action=='release' and self.id in Client260.pending:
            k,t=Client260.pending.pop(self.id);Client260.release[k]=[t,a,b]
        return ret

client.check_result=Client260.timed
client.Session.query=Client260.query;client.Session.control=Client260.ctl
try:
    runpy.run_path(sys.argv[0],run_name='__main__')
except SystemExit as exc:
    if exc.code not in (None,0):raise
finally:
    client.check_result=original
with (d/(label+'.client.json')).open('x') as f:json.dump(dict(records=frames,counts=counts,release=release,lanes=lanes),f)
Client260.client = client
Client260.client = client
Client260.client = client
