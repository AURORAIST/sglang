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
gate=Queue(label in ('guard2_target','guard3_target'))
on_reply=mount(client,gate,d,key,'AB' if label in ('guard1_target','guard2_target') else 'BA')
query0=client.Session.query;ctl0=client.Session.control
query0=client.Session.query;ctl0=client.Session.control
http0=aiohttp.ClientSession._request
sys.argv=[str(lab/'pipeline.py'),'run','--url','http://127.0.0.1:31612','--trace',str(lab.parent.parent/'dataset/mixed_trace_15k'),
    '--plan',str(lab/'results/pause256/plan'),'--out',str(d/label),'--label','short']
class Client268:
    Route257 = Route257
    client = client
    Counter = Counter
    Path = Path
    attempts = attempts
    counts = counts
    ctl0 = ctl0
    d = d
    frames = frames
    gate = gate
    http0 = http0
    json = json
    key = key
    lab = lab
    label = label
    lanes = lanes
    on_reply = on_reply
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
        now=Client268.time.monotonic_ns()
        meta=Client268.original(result,rid,terminal)
        if not terminal and '|query|' in rid:
            n=len(result['output_ids'])
            if n>0:
                steps=Client268.timeline.setdefault(rid,[])
                if n==len(steps)+1:steps.append(now)
                elif n!=len(steps):raise RuntimeError("non-unit output step")
            old=Client268.previous.get(rid)
            if meta.get('finish_reason') is not None:
                Client268.counts['final']+=1
                if old and n==old[0]+1:
                    Client268.frames[Client268.key(rid)]=[old[1],now,n]
                Client268.previous.pop(rid,None)
            elif len(Client268.previous)<300:Client268.previous[rid]=(n,now)
        if terminal and '|commit:' in rid:Client268.counts['segments']+=1
        return meta

    @staticmethod
    async def query(self,ids,limit,**kwargs):
        out,meas=await Client268.query0(self,ids,limit,**kwargs)
        k=Client268.key(out['meta_info']['id'])
        Client268.pending[self.id]=(k,Client268.time.monotonic_ns())
        Client268.lanes.setdefault(Client268.key(self.id),[]).append(k)
        return out,meas

    @staticmethod
    async def ctl(self,action,**kw):
        a=Client268.time.monotonic_ns()
        ret=await Client268.ctl0(self,action,**kw)
        b=Client268.time.monotonic_ns()
        if action in ('begin','publish'):
            tx=Client268.key(kw['transaction'])
            Client268.transactions.setdefault(tx,dict(lane=Client268.key(self.id)))[action]=[a,b]
        if action=='release' and self.id in Client268.pending:
            k,t=Client268.pending.pop(self.id);Client268.release[k]=[t,a,b]
        return ret

    @staticmethod
    async def timed_http(self,method,url,*a,**kw):
        body=kw.get('json')
        act=body.get('action') if type(body)==dict else None
        if act not in ('begin','publish'):return await Client268.http0(self,method,url,*a,**kw)
        start=Client268.time.monotonic_ns()
        r=await Client268.http0(self,method,url,*a,**kw)
        Client268.attempts.append([Client268.key(body['transaction']),act,start,Client268.time.monotonic_ns(),r.status])
        if act=='begin' and r.status==429:
            Client268.on_reply(Client268.key(body['transaction']),r.status,await r.text())
        return r

client.check_result=Client268.timed
from notify268 import Notify268
Queue = Notify268.Queue
mount = Notify268.mount
client.Session.query=Client268.query;client.Session.control=Client268.ctl
client.Session.query=Client268.query;client.Session.control=Client268.ctl
import aiohttp
aiohttp.ClientSession._request=Client268.timed_http
if os.environ.get('MEMT_LAB_RECEIPTS_274')=='1':
    sys.argv.extend(['--require-joint-planner','--slo-profile','fixed','--slo-ttft-ms','120','--slo-gap-ms','55'])
try:
    runpy.run_path(sys.argv[0],run_name='__main__')
except SystemExit as exc:
    if exc.code not in (None,0):raise
finally:
    client.check_result=original
    gate.close()
assert not gate.live and not gate.bad
with (d/(label+'.notice.json')).open('x') as f:json.dump(dict(enabled=gate.enabled,waits=gate.waits,notes=gate.notes),f)
with (d/(label+'.client.json')).open('x') as f:json.dump(dict(tx=transactions,attempts=attempts,records=frames,counts=counts,release=release,lanes=lanes,times={key(r):t for r,t in timeline.items()}),f)
Client268.client = client
Client268.client = client
Client268.client = client
Client268.aiohttp = aiohttp
