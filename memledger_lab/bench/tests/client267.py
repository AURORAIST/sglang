"""Client-only timestamps for final token frames, kept in one trial directory."""
import sys,time,os,runpy,json
from pathlib import Path
from collections import Counter
from route257 import key
lab=Path(__file__).resolve().parents[2]
d=Path(sys.argv[1]);label=sys.argv[2]
assert label in ('guard1_target','guard2_target','guard3_target','guard4_target')
sys.path.insert(0,str(lab/'bench/python'))
sys.path.insert(0,str(lab))
import client
original=client.check_result
previous={};frames={};counts=Counter();timeline={}
def timed(result,rid,terminal=True):
    now=time.monotonic_ns()
    meta=original(result,rid,terminal)
    if not terminal and '|query|' in rid:
        n=len(result['output_ids'])
        if n>0:
            steps=timeline.setdefault(rid,[])
            if n==len(steps)+1:steps.append(now)
            elif n!=len(steps):raise RuntimeError("non-unit output step")
        old=previous.get(rid)
        if meta.get('finish_reason') is not None:
            counts['final']+=1
            if old and n==old[0]+1:
                frames[key(rid)]=[old[1],now,n]
            previous.pop(rid,None)
        elif len(previous)<300:previous[rid]=(n,now)
    if terminal and '|commit:' in rid:counts['segments']+=1
    return meta
client.check_result=timed
release={};pending={};lanes={};transactions={};attempts=[]
from permit267 import Gate,mount
gate=Gate(label in ('guard2_target','guard3_target'),client.ADMISSION_RETRY_MAX_SECONDS)
close_notice=mount(client,gate,d,key)
query0=client.Session.query;ctl0=client.Session.control
async def query(self,ids,limit,**kwargs):
    out,meas=await query0(self,ids,limit,**kwargs)
    k=key(out['meta_info']['id'])
    pending[self.id]=(k,time.monotonic_ns())
    lanes.setdefault(key(self.id),[]).append(k)
    return out,meas
async def ctl(self,action,**kw):
    a=time.monotonic_ns()
    ret=await ctl0(self,action,**kw)
    b=time.monotonic_ns()
    if action in ('begin','publish'):
        tx=key(kw['transaction'])
        transactions.setdefault(tx,dict(lane=key(self.id)))[action]=[a,b]
    if action=='release' and self.id in pending:
        k,t=pending.pop(self.id);release[k]=[t,a,b]
    return ret
client.Session.query=query;client.Session.control=ctl
import aiohttp
http0=aiohttp.ClientSession._request
async def timed_http(self,method,url,*a,**kw):
    body=kw.get('json')
    act=body.get('action') if type(body)==dict else None
    if act not in ('begin','publish'):return await http0(self,method,url,*a,**kw)
    start=time.monotonic_ns()
    r=await http0(self,method,url,*a,**kw)
    attempts.append([key(body['transaction']),act,start,time.monotonic_ns(),r.status])
    return r
aiohttp.ClientSession._request=timed_http
sys.argv=[str(lab/'pipeline.py'),'run','--url','http://127.0.0.1:31611','--trace',str(lab.parent.parent/'dataset/mixed_trace_15k'),
    '--plan',str(lab/'results/pause256/plan'),'--out',str(d/label),'--label','short']
try:
    runpy.run_path(sys.argv[0],run_name='__main__')
except SystemExit as exc:
    if exc.code not in (None,0):raise
finally:
    client.check_result=original
    close_notice()
assert not gate.order and not gate.live and not gate.failed and not gate.bad
assert len(gate.rows)==64 and set(gate.rows)==set(transactions)
with (d/(label+'.notice.json')).open('x') as f:json.dump(dict(records=gate.rows,hints=gate.hints),f)
with (d/(label+'.client.json')).open('x') as f:json.dump(dict(tx=transactions,attempts=attempts,records=frames,counts=counts,release=release,lanes=lanes,times={key(r):t for r,t in timeline.items()}),f)
