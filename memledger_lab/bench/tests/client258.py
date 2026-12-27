"""Client-only timestamps for final token frames, kept in one trial directory."""
import sys,time,os,runpy,json
from pathlib import Path
from collections import Counter
from route257 import key
lab=Path(__file__).resolve().parents[2]
d=Path(sys.argv[1]);label=sys.argv[2]
assert label in ('base','joined','poll')
sys.path.insert(0,str(lab/'bench/python'))
sys.path.insert(0,str(lab))
import client
original=client.check_result
previous={};frames={};counts=Counter()
def timed(result,rid,terminal=True):
    now=time.monotonic_ns()
    meta=original(result,rid,terminal)
    if not terminal and '|query|' in rid:
        n=len(result['output_ids'])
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
sys.argv=[str(lab/'pipeline.py'),'run','--url','http://127.0.0.1:31602','--trace',str(lab.parent.parent/'dataset/mixed_trace_15k'),
    '--plan',str(lab/'results/pause256/plan'),'--out',str(d/label),'--label','short']
try:
    runpy.run_path(sys.argv[0],run_name='__main__')
except SystemExit as exc:
    if exc.code not in (None,0):raise
finally:
    client.check_result=original
with (d/(label+'.client.json')).open('x') as f:json.dump(dict(records=frames,counts=counts),f)
