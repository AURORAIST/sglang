"""Client-only timestamps for final token frames, kept in one trial directory."""
import sys,time,os,runpy,json
from pathlib import Path
from collections import Counter
from route257 import Route257
key = Route257.key
lab=Path(__file__).resolve().parents[2]
d=Path(sys.argv[1]);label=sys.argv[2]
assert label in ('guard1_target','guard2_target','guard3_target','guard4_target')
sys.path.insert(0,str(lab/'bench/python'))
sys.path.insert(0,str(lab))
from client import Client as client
original=client.check_result
previous={};frames={};counts=Counter();timeline={}
release={};pending={};lanes={};transactions={};attempts=[]
release={};pending={};lanes={};transactions={};attempts=[]
release={};pending={};lanes={};transactions={};attempts=[]
release={};pending={};lanes={};transactions={};attempts=[]
release={};pending={};lanes={};transactions={};attempts=[]
query0=client.Session.query;ctl0=client.Session.control
query0=client.Session.query;ctl0=client.Session.control
http0=aiohttp.ClientSession._request
sys.argv=[str(lab/'pipeline.py'),'run','--url','http://127.0.0.1:31610','--trace',str(lab.parent.parent/'dataset/mixed_trace_15k'),
    '--plan',str(lab/'results/pause256/plan'),'--out',str(d/label),'--label','short']
class Client266:
    Route257 = Route257
    client = client
    Counter = Counter
    Path = Path
    attempts = attempts
    counts = counts
    ctl0 = ctl0
    d = d
    frames = frames
    http0 = http0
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
    transactions = transactions

    @staticmethod
    def timed(result,rid,terminal=True):
        now=Client266.time.monotonic_ns()
        meta=Client266.original(result,rid,terminal)
        if not terminal and '|query|' in rid:
            n=len(result['output_ids'])
            if n>0:
                steps=Client266.timeline.setdefault(rid,[])
                if n==len(steps)+1:steps.append(now)
                elif n!=len(steps):raise RuntimeError("non-unit output step")
            old=Client266.previous.get(rid)
            if meta.get('finish_reason') is not None:
                Client266.counts['final']+=1
                if old and n==old[0]+1:
                    Client266.frames[Client266.key(rid)]=[old[1],now,n]
                Client266.previous.pop(rid,None)
            elif len(Client266.previous)<300:Client266.previous[rid]=(n,now)
        if terminal and '|commit:' in rid:Client266.counts['segments']+=1
        return meta

    @staticmethod
    async def query(self,ids,limit,**kwargs):
        out,meas=await Client266.query0(self,ids,limit,**kwargs)
        k=Client266.key(out['meta_info']['id'])
        Client266.pending[self.id]=(k,Client266.time.monotonic_ns())
        Client266.lanes.setdefault(Client266.key(self.id),[]).append(k)
        return out,meas

    @staticmethod
    async def ctl(self,action,**kw):
        a=Client266.time.monotonic_ns()
        ret=await Client266.ctl0(self,action,**kw)
        b=Client266.time.monotonic_ns()
        if action in ('begin','publish'):
            tx=Client266.key(kw['transaction'])
            Client266.transactions.setdefault(tx,dict(lane=Client266.key(self.id)))[action]=[a,b]
        if action=='release' and self.id in Client266.pending:
            k,t=Client266.pending.pop(self.id);Client266.release[k]=[t,a,b]
        return ret

    @staticmethod
    async def timed_http(self,method,url,*a,**kw):
        body=kw.get('json')
        act=body.get('action') if type(body)==dict else None
        if act not in ('begin','publish'):return await Client266.http0(self,method,url,*a,**kw)
        start=Client266.time.monotonic_ns()
        r=await Client266.http0(self,method,url,*a,**kw)
        Client266.attempts.append([Client266.key(body['transaction']),act,start,Client266.time.monotonic_ns(),r.status])
        return r

client.check_result=Client266.timed
client.Session.query=Client266.query;client.Session.control=Client266.ctl
client.Session.query=Client266.query;client.Session.control=Client266.ctl
import aiohttp
aiohttp.ClientSession._request=Client266.timed_http
try:
    runpy.run_path(sys.argv[0],run_name='__main__')
except SystemExit as exc:
    if exc.code not in (None,0):raise
finally:
    client.check_result=original
with (d/(label+'.client.json')).open('x') as f:json.dump(dict(tx=transactions,attempts=attempts,records=frames,counts=counts,release=release,lanes=lanes,times={key(r):t for r,t in timeline.items()}),f)
Client266.client = client
Client266.client = client
Client266.client = client
Client266.aiohttp = aiohttp
