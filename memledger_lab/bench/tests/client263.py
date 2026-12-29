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
sys.argv=[str(lab/'pipeline.py'),'run','--url','http://127.0.0.1:31606','--trace',str(lab.parent.parent/'dataset/mixed_trace_15k'),
    '--plan',str(lab/'results/pause256/plan'),'--out',str(d/label),'--label','short']
class Client263:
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
        now=Client263.time.monotonic_ns()
        meta=Client263.original(result,rid,terminal)
        if not terminal and '|query|' in rid:
            n=len(result['output_ids'])
            if n>0:
                steps=Client263.timeline.setdefault(rid,[])
                if n==len(steps)+1:steps.append(now)
                elif n!=len(steps):raise RuntimeError("non-unit output step")
            old=Client263.previous.get(rid)
            if meta.get('finish_reason') is not None:
                Client263.counts['final']+=1
                if old and n==old[0]+1:
                    Client263.frames[Client263.key(rid)]=[old[1],now,n]
                Client263.previous.pop(rid,None)
            elif len(Client263.previous)<300:Client263.previous[rid]=(n,now)
        if terminal and '|commit:' in rid:Client263.counts['segments']+=1
        return meta

    @staticmethod
    async def query(self,ids,limit,**kwargs):
        out,meas=await Client263.query0(self,ids,limit,**kwargs)
        k=Client263.key(out['meta_info']['id'])
        Client263.pending[self.id]=(k,Client263.time.monotonic_ns())
        Client263.lanes.setdefault(Client263.key(self.id),[]).append(k)
        return out,meas

    @staticmethod
    async def ctl(self,action,**kw):
        a=Client263.time.monotonic_ns()
        ret=await Client263.ctl0(self,action,**kw)
        b=Client263.time.monotonic_ns()
        if action in ('begin','publish'):
            tx=Client263.key(kw['transaction'])
            Client263.transactions.setdefault(tx,dict(lane=Client263.key(self.id)))[action]=[a,b]
        if action=='release' and self.id in Client263.pending:
            k,t=Client263.pending.pop(self.id);Client263.release[k]=[t,a,b]
        return ret

    @staticmethod
    async def timed_http(self,method,url,*a,**kw):
        body=kw.get('json')
        act=body.get('action') if type(body)==dict else None
        if act not in ('begin','publish'):return await Client263.http0(self,method,url,*a,**kw)
        start=Client263.time.monotonic_ns()
        r=await Client263.http0(self,method,url,*a,**kw)
        Client263.attempts.append([Client263.key(body['transaction']),act,start,Client263.time.monotonic_ns(),r.status])
        return r

client.check_result=Client263.timed
client.Session.query=Client263.query;client.Session.control=Client263.ctl
client.Session.query=Client263.query;client.Session.control=Client263.ctl
import aiohttp
aiohttp.ClientSession._request=Client263.timed_http
try:
    runpy.run_path(sys.argv[0],run_name='__main__')
except SystemExit as exc:
    if exc.code not in (None,0):raise
finally:
    client.check_result=original
with (d/(label+'.client.json')).open('x') as f:json.dump(dict(tx=transactions,attempts=attempts,records=frames,counts=counts,release=release,lanes=lanes,times={key(r):t for r,t in timeline.items()}),f)
Client263.client = client
Client263.client = client
Client263.client = client
Client263.aiohttp = aiohttp
